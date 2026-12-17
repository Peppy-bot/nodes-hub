//! The node's wiring.
//!
//! A blocking pipeline thread owns the frame path: grab side-by-side YUYV
//! through the library's capture layer, rectify through the per-serial factory
//! calibration fetched at startup, publish the rectified left eye as video_stream and
//! stereo-matched depth (millimeters, z16) as depth_stream. Depth lives in
//! the rectified-left frame, so the pair is permanently color-aligned. The
//! pipeline loop and the control services share one capture handle behind a
//! mutex, so a control call waits at most one frame. camera_geometry answers
//! from the same rectification, computed once when the pipeline opens.

use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use camera_core::controls::{
    AutoManualControl, AutoManualSetting, ControlDevice, VALUE_UNAVAILABLE, set_level,
};
use camera_core::encoding::{ColorEncoding, DEPTH_ENCODING};
use camera_core::geometry::Z_DEPTH_MODEL;
use camera_core::pinhole::Intrinsics;
use camera_core::sensor_mounts::{CAMERA, DESCRIBE_SENSORS_TIMEOUT, DescribedSensors, read_sensor};
use camera_core::v4l2::{
    CID_AUTO_WHITE_BALANCE, CID_BRIGHTNESS, CID_CONTRAST, CID_GAIN, CID_WHITE_BALANCE_TEMPERATURE,
};
use control_core::latched_log::LatchedLog;
use control_core::serving;
use control_core::sync::lock_ignoring_poison;

use peppygen::consumed_services::sensor_mounts::describe_sensors;
use peppygen::emitted_topics::camera::{depth_stream, video_stream};
use peppygen::exposed_services::camera::{
    depth_stream_info, set_color_brightness, set_color_contrast, set_color_exposure,
    set_color_gain, set_color_white_balance, video_stream_info,
};
use peppygen::exposed_services::geometry::{
    get_color_intrinsics, get_depth_intrinsics, get_depth_to_color_extrinsics,
};
use peppygen::{NodeRunner, Parameters, Result};
use peppylib::runtime::CancellationToken;
use tokio::sync::{mpsc, oneshot};
use tracing::{error, info, warn};
use zed_camera::calibration::fetch_conf;
use zed_camera::capture::{self, Capture, Grab, device_index, zed_serial};
use zed_camera::capture_time::captured_at;
use zed_camera::cv_depth::CvDepth;
use zed_camera::geometry::Geometry;
use zed_camera::{DepthSettings, LegalFrameRate, Resolution, Size};

const GRAB_TIMEOUT: Duration = Duration::from_millis(500);
const EMIT_CHANNEL_CAPACITY: usize = 2;
const DEPTH_UNIT_M_PER_LSB: f32 = 0.001;
/// The colour stream is the rectified left eye as RGB.
const COLOR_ENCODING: ColorEncoding = ColorEncoding::Rgb8;
/// Depth is computed in the rectified-left (= published color) frame.
const ALIGN_MODE: &str = "depth_to_color";

/// The capture device shared between the pipeline loop and the control
/// services; every access is a short lock.
type Camera = Arc<Mutex<Capture>>;

struct PipelineConfig {
    dev_id: usize,
    resolution: Resolution,
    fps: LegalFrameRate,
    depth: DepthSettings,
}

/// What the pipeline thread reports back once the camera and matcher are up.
struct Opened {
    camera: Camera,
    /// The size of the colour stream: one eye.
    color: Size,
    depth: Size,
    geometry: SessionGeometry,
}

/// The geometry of the published streams, or why there is none to answer.
/// The streams do not depend on it, so a rectification that yields numbers
/// the contract cannot carry costs the geometry services their answer, not
/// the node its frames.
type SessionGeometry = std::result::Result<Geometry, String>;

/// One processed capture: rectified left RGB plus depth, sharing a capture index.
struct FrameSet {
    capture_index: u32,
    timestamp: SystemTime,
    left_rgb: Vec<u8>,
    depth_z16: Vec<u8>,
}

/// Validates the parameters, opens the pipeline on its own thread, and serves
/// the streams and every service until the node stops.
pub async fn setup(params: Parameters, node_runner: Arc<NodeRunner>) -> Result<()> {
    let resolution = Resolution::parse(&params.resolution)
        .map_err(|e| std::io::Error::other(format!("resolution: {e}")))?;
    let fps = resolution
        .frame_rate(params.frame_rate)
        .map_err(|e| std::io::Error::other(format!("frame_rate: {e}")))?;
    let dev_id = device_index(&params.device_path).map_err(std::io::Error::other)?;
    let depth = DepthSettings::new(
        params.depth.min_depth_m,
        params.depth.block_size,
        params.depth.downscale,
    )
    .map_err(|e| std::io::Error::other(format!("depth: {e}")))?;
    let config = PipelineConfig {
        dev_id,
        resolution,
        fps,
        depth,
    };

    // The synchronized clock stamping every emission.
    peppygen::clock::init(&node_runner).await?;

    // The frame every picture names, read once before the camera opens: with
    // the sensor_mounts link bound, the one the robot's sensor_mounts gives
    // the camera's name, and a name it does not list fails the node here;
    // with the link vacant, the camera's name.
    let asker = Arc::clone(&node_runner);
    let describe = describe_sensors::bound_producer(&node_runner)
        .cloned()
        .map(|mounts| {
            async move || {
                describe_sensors::poll(&asker, &mounts, DESCRIBE_SENSORS_TIMEOUT)
                    .await
                    .map(|answer| DescribedSensors {
                        sensor_names: answer.data.sensor_names,
                        sensor_kinds: answer.data.sensor_kinds,
                        sensor_frames: answer.data.sensor_frames,
                        carried_by: answer.data.carried_by,
                    })
            }
        });
    let Some(camera) = read_sensor(
        CAMERA,
        node_runner.copy(),
        node_runner.processor().bound_instance_id(),
        describe,
        node_runner.cancellation_token().cancelled(),
    )
    .await
    .map_err(std::io::Error::other)?
    else {
        return Ok(());
    };
    let camera_frame = camera.frame.to_string();
    info!("each picture names frame {camera_frame}");

    let (frame_tx, frame_rx) = mpsc::channel::<FrameSet>(EMIT_CHANNEL_CAPACITY);
    let (ready_tx, ready_rx) = oneshot::channel();
    let cancel = node_runner.cancellation_token().clone();

    // The pipeline thread owns open, calibration, the matcher, and the
    // frame loop; it reports the negotiated geometry through ready_tx.
    let pipeline_cancel = cancel.clone();
    let pipeline = tokio::task::spawn_blocking(move || {
        run_pipeline(config, ready_tx, frame_tx, pipeline_cancel);
    });
    // A dead pipeline must take the node down rather than leaving the
    // services answering for a stream that no longer exists.
    let watchdog_cancel = cancel.clone();
    tokio::spawn(async move {
        if let Err(e) = pipeline.await {
            error!("pipeline task failed: {e}");
        }
        watchdog_cancel.cancel();
    });

    let Opened {
        camera,
        color,
        depth,
        geometry,
    } = ready_rx
        .await
        .map_err(|_| std::io::Error::other("pipeline exited before opening the camera"))?
        .map_err(|e| std::io::Error::other(format!("open zed pipeline: {e}")))?;
    info!(
        "zed_camera {resolution} ({}x{}) @ {fps} fps, depth {}x{}",
        color.width, color.height, depth.width, depth.height
    );

    spawn_emit_task(
        node_runner.clone(),
        frame_rx,
        color,
        depth,
        camera_frame.clone(),
    );
    spawn_stream_infos(node_runner.clone(), color, depth, fps.per_second());
    let geometry = Arc::new(geometry);
    spawn_get_color_intrinsics(node_runner.clone(), geometry.clone());
    spawn_get_depth_intrinsics(node_runner.clone(), geometry.clone());
    spawn_get_depth_to_color_extrinsics(node_runner.clone(), geometry, camera_frame);
    spawn_set_color_exposure(node_runner.clone());
    spawn_set_color_white_balance(node_runner.clone(), camera.clone());
    spawn_set_color_gain(node_runner.clone(), camera.clone());
    spawn_set_color_brightness(node_runner.clone(), camera.clone());
    spawn_set_color_contrast(node_runner, camera);

    Ok(())
}

/// Opens the camera and matcher, reports through `ready`, then runs the frame
/// loop. The CvDepth matcher never leaves this thread.
fn run_pipeline(
    config: PipelineConfig,
    ready: oneshot::Sender<std::result::Result<Opened, String>>,
    frame_tx: mpsc::Sender<FrameSet>,
    cancel: CancellationToken,
) {
    let (mut matcher, opened) = match open_pipeline(&config) {
        Ok(opened) => opened,
        Err(e) => {
            let _ = ready.send(Err(e));
            return;
        }
    };
    let camera = opened.camera.clone();
    let (color, depth) = (opened.color, opened.depth);
    let _ = ready.send(Ok(opened));

    let mut yuyv = vec![0u8; (2 * color.width * color.height * 2) as usize];
    let mut left_rgb = vec![0u8; (color.width * color.height * 3) as usize];
    let mut depth_mm = vec![0u16; (depth.width * depth.height) as usize];
    let mut capture_index: u32 = 0;
    let processing_failures = LatchedLog::warn("depth processing");
    let capture_failures = LatchedLog::warn("stereo capture");

    while !cancel.is_cancelled() {
        let grabbed = lock_ignoring_poison(&camera).grab(&mut yuyv, GRAB_TIMEOUT);
        let captured = match grabbed {
            Grab::Timeout => continue,
            Grab::Dead => {
                error!("capture stream died");
                return;
            }
            Grab::Frame { captured } => captured,
        };
        let monotonic_now = capture::monotonic_now();
        let Ok(now) = peppygen::clock::now() else {
            continue; // clock not ready yet: skip rather than mis-stamp
        };
        let Some(timestamp) = frame_timestamp(captured, monotonic_now, now, &capture_failures)
        else {
            continue;
        };
        if let Err(e) = matcher.process(&yuyv, &mut left_rgb, &mut depth_mm) {
            processing_failures.failure(e);
            continue;
        }
        processing_failures.success();

        let frame = FrameSet {
            capture_index,
            timestamp,
            left_rgb: left_rgb.clone(),
            depth_z16: depth_mm.iter().flat_map(|d| d.to_le_bytes()).collect(),
        };
        capture_index = capture_index.wrapping_add(1);
        // Latest-value semantics: drop the frame if the emitter is behind.
        let _ = frame_tx.try_send(frame);
    }
}

fn frame_timestamp(
    captured: std::result::Result<Duration, String>,
    monotonic_now: std::result::Result<Duration, String>,
    now: SystemTime,
    failures: &LatchedLog,
) -> Option<SystemTime> {
    match captured.and_then(|captured| captured_at(now, monotonic_now?, captured)) {
        Ok(at) => {
            failures.success();
            Some(at)
        }
        Err(reason) => {
            failures.failure(format!("skipping frame pair: {reason}"));
            None
        }
    }
}

fn open_pipeline(config: &PipelineConfig) -> std::result::Result<(CvDepth, Opened), String> {
    // The serial keys the factory calibration, fetched fresh per startup.
    let serial = zed_serial()?;
    info!("zed unit serial {serial}");
    let conf_text = fetch_conf(serial)?;

    let capture = Capture::open(config.dev_id, config.resolution, config.fps)?;
    let color = config.resolution.eye_size();

    let matcher = CvDepth::create(&conf_text, config.resolution, config.depth)?;
    let depth = matcher.out_size();
    let geometry = Geometry::new(
        color,
        matcher.rectified_left(),
        depth,
        matcher.min_depth_floor_mm(),
        matcher.max_depth_mm(),
    );
    match &geometry {
        Ok(g) => {
            let (color, depth) = (g.color.intrinsics(), g.depth.intrinsics());
            info!(
                "geometry: colour fx {:.3} fy {:.3} cx {:.3} cy {:.3}, depth fx {:.3} fy {:.3} cx {:.3} cy {:.3}, {:.3} m to {:.3} m",
                color.fx,
                color.fy,
                color.cx,
                color.cy,
                depth.fx,
                depth.fy,
                depth.cx,
                depth.cy,
                g.min_depth_m,
                g.max_depth_m,
            )
        }
        Err(e) => warn!("no geometry to answer, the geometry services refuse: {e}"),
    }

    Ok((
        matcher,
        Opened {
            camera: Arc::new(Mutex::new(capture)),
            color,
            depth,
            geometry,
        },
    ))
}

/// Publishes each frameset's two pictures, each naming `camera_frame`.
fn spawn_emit_task(
    runner: Arc<NodeRunner>,
    mut frame_rx: mpsc::Receiver<FrameSet>,
    color: Size,
    depth: Size,
    camera_frame: String,
) {
    tokio::spawn(async move {
        let color_pub = match video_stream::declare_publisher(&runner).await {
            Ok(publisher) => publisher,
            Err(e) => return error!("video_stream declare_publisher: {e}"),
        };
        let depth_pub = match depth_stream::declare_publisher(&runner).await {
            Ok(publisher) => publisher,
            Err(e) => return error!("depth_stream declare_publisher: {e}"),
        };
        while let Some(frame) = frame_rx.recv().await {
            let FrameSet {
                capture_index,
                timestamp,
                left_rgb,
                depth_z16,
            } = frame;
            let (color_header, depth_header) =
                picture_headers(&camera_frame, capture_index, timestamp);
            match video_stream::build_message(
                color_header,
                COLOR_ENCODING.name().to_string(),
                color.width,
                color.height,
                left_rgb,
            ) {
                Ok(payload) => {
                    if let Err(e) = color_pub.publish(payload).await {
                        error!("video_stream publish: {e}");
                    }
                }
                Err(e) => error!("video_stream build_message: {e}"),
            }

            match depth_stream::build_message(
                depth_header,
                DEPTH_ENCODING.to_string(),
                depth.width,
                depth.height,
                depth_z16,
            ) {
                Ok(payload) => {
                    if let Err(e) = depth_pub.publish(payload).await {
                        error!("depth_stream publish: {e}");
                    }
                }
                Err(e) => error!("depth_stream build_message: {e}"),
            }
        }
        info!("emit task stopped");
    });
}

/// The headers of a frameset's colour and depth pictures: the camera's frame, the capture
/// time, the capture index and the alignment, the same in both.
fn picture_headers(
    camera_frame: &str,
    capture_index: u32,
    timestamp: SystemTime,
) -> (video_stream::MessageHeader, depth_stream::MessageHeader) {
    (
        video_stream::MessageHeader {
            timestamp,
            frame: camera_frame.to_owned(),
            capture_index,
            align_mode: ALIGN_MODE.to_owned(),
        },
        depth_stream::MessageHeader {
            timestamp,
            frame: camera_frame.to_owned(),
            capture_index,
            align_mode: ALIGN_MODE.to_owned(),
        },
    )
}

fn spawn_stream_infos(runner: Arc<NodeRunner>, color: Size, depth: Size, fps: u8) {
    let video_runner = runner.clone();
    tokio::spawn(async move {
        serving::serve(
            "video_stream_info",
            video_runner.cancellation_token().cancelled(),
            || {
                video_stream_info::handle_requests(&video_runner, |_req| {
                    Ok(video_stream_info::Response::new(
                        color.width,
                        color.height,
                        fps,
                        COLOR_ENCODING.name().to_string(),
                    ))
                })
            },
        )
        .await;
    });
    tokio::spawn(async move {
        serving::serve(
            "depth_stream_info",
            runner.cancellation_token().cancelled(),
            || {
                depth_stream_info::handle_requests(&runner, |_req| {
                    Ok(depth_stream_info::Response::new(
                        depth.width,
                        depth.height,
                        fps,
                        DEPTH_ENCODING.to_string(),
                        DEPTH_UNIT_M_PER_LSB,
                    ))
                })
            },
        )
        .await;
    });
}

/// get_color_intrinsics: the rectified left projection at the eye size. A
/// session without a geometry gives an error reply with `rejected`, as do
/// the other two geometry services.
fn color_intrinsics(
    geometry: &SessionGeometry,
) -> std::result::Result<get_color_intrinsics::Response, get_color_intrinsics::Failure> {
    let g = geometry.as_ref().map_err(|reason| {
        get_color_intrinsics::Failure::new(
            get_color_intrinsics::FailureKind::Rejected,
            reason.clone(),
        )
    })?;
    let Intrinsics {
        width,
        height,
        fx,
        fy,
        cx,
        cy,
        distortion_model,
        distortion,
    } = g.color.intrinsics();
    Ok(get_color_intrinsics::Response::new(
        width,
        height,
        fx,
        fy,
        cx,
        cy,
        distortion_model.to_string(),
        distortion.to_vec(),
    ))
}

/// get_depth_intrinsics: the same camera through the depth grid, and what a
/// sample measures.
fn depth_intrinsics(
    geometry: &SessionGeometry,
) -> std::result::Result<get_depth_intrinsics::Response, get_depth_intrinsics::Failure> {
    let g = geometry.as_ref().map_err(|reason| {
        get_depth_intrinsics::Failure::new(
            get_depth_intrinsics::FailureKind::Rejected,
            reason.clone(),
        )
    })?;
    let Intrinsics {
        width,
        height,
        fx,
        fy,
        cx,
        cy,
        distortion_model,
        distortion,
    } = g.depth.intrinsics();
    Ok(get_depth_intrinsics::Response::new(
        width,
        height,
        fx,
        fy,
        cx,
        cy,
        distortion_model.to_string(),
        distortion.to_vec(),
        Z_DEPTH_MODEL.to_string(),
        g.min_depth_m,
        g.max_depth_m,
        ALIGN_MODE.to_string(),
    ))
}

/// get_depth_to_color_extrinsics: depth is matched in the colour stream's own
/// view, so the two optical frames are one and the transform is the identity,
/// in `camera_frame`, holding at every time.
fn depth_to_color_extrinsics(
    geometry: &SessionGeometry,
    camera_frame: &str,
) -> std::result::Result<
    get_depth_to_color_extrinsics::Response,
    get_depth_to_color_extrinsics::Failure,
> {
    geometry.as_ref().map_err(|reason| {
        get_depth_to_color_extrinsics::Failure::new(
            get_depth_to_color_extrinsics::FailureKind::Rejected,
            reason.clone(),
        )
    })?;
    Ok(get_depth_to_color_extrinsics::Response::new(
        ALIGN_MODE.to_string(),
        get_depth_to_color_extrinsics::ResponseDepthToColor {
            frame: camera_frame.to_owned(),
            position: [0.0, 0.0, 0.0],
            orientation: [0.0, 0.0, 0.0, 1.0],
        },
    ))
}

/// One camera_geometry service answering from the session's geometry. A
/// service whose answer names the camera's frame takes it as `$frame`.
macro_rules! spawn_geometry_service {
    ($fn_name:ident, $service:ident, $respond:ident $(, $frame:ident)?) => {
        fn $fn_name(runner: Arc<NodeRunner>, geometry: Arc<SessionGeometry> $(, $frame: String)?) {
            tokio::spawn(async move {
                serving::serve(
                    stringify!($service),
                    runner.cancellation_token().cancelled(),
                    || $service::handle_requests(&runner, |_req| $respond(&geometry $(, &$frame)?)),
                )
                .await;
            });
        }
    };
}

spawn_geometry_service!(
    spawn_get_color_intrinsics,
    get_color_intrinsics,
    color_intrinsics
);
spawn_geometry_service!(
    spawn_get_depth_intrinsics,
    get_depth_intrinsics,
    depth_intrinsics
);
spawn_geometry_service!(
    spawn_get_depth_to_color_extrinsics,
    get_depth_to_color_extrinsics,
    depth_to_color_extrinsics,
    camera_frame
);

/// The ZED runs auto exposure and exposes no exposure control over UVC: the
/// service answers "auto" with -1, the camera having no exposure to report,
/// and gives an error reply with `rejected` for manual mode.
fn color_exposure(
    req: set_color_exposure::Request,
) -> std::result::Result<set_color_exposure::Response, set_color_exposure::Failure> {
    let setting = AutoManualSetting::of_request(&req.data.mode, req.data.value, "value")
        .map_err(|failure| camera_core::control_failure!(set_color_exposure, failure))?;
    match setting {
        AutoManualSetting::Auto => Ok(set_color_exposure::Response::new(VALUE_UNAVAILABLE)),
        AutoManualSetting::Manual(_) => Err(set_color_exposure::Failure::new(
            set_color_exposure::FailureKind::Rejected,
            "manual exposure is not available on the zed over uvc",
        )),
    }
}

fn spawn_set_color_exposure(runner: Arc<NodeRunner>) {
    tokio::spawn(async move {
        serving::serve(
            "set_color_exposure",
            runner.cancellation_token().cancelled(),
            || set_color_exposure::handle_requests(&runner, color_exposure),
        )
        .await;
    });
}

/// White balance, whose mode control is a boolean. Auto mode answers the
/// temperature it runs at.
const WHITE_BALANCE: AutoManualControl<u32> = AutoManualControl {
    switch: CID_AUTO_WHITE_BALANCE,
    auto: 1,
    manual: 0,
    setpoint: CID_WHITE_BALANCE_TEMPERATURE,
    setpoint_follows_auto: true,
};

/// Writes the white balance a request asks for to `device` and answers the
/// temperature the device holds after the write, or -1 when it gives none.
fn color_white_balance(
    device: &mut impl ControlDevice<Control = u32>,
    req: set_color_white_balance::Request,
) -> std::result::Result<set_color_white_balance::Response, set_color_white_balance::Failure> {
    AutoManualSetting::of_request(&req.data.mode, req.data.temperature, "temperature")
        .and_then(|setting| WHITE_BALANCE.set(device, setting))
        .map(set_color_white_balance::Response::new)
        .map_err(|failure| camera_core::control_failure!(set_color_white_balance, failure))
}

fn spawn_set_color_white_balance(runner: Arc<NodeRunner>, camera: Camera) {
    tokio::spawn(async move {
        serving::serve(
            "set_color_white_balance",
            runner.cancellation_token().cancelled(),
            || {
                set_color_white_balance::handle_requests(&runner, |req| {
                    color_white_balance(&mut *lock_ignoring_poison(&camera), req)
                })
            },
        )
        .await;
    });
}

/// One service driving a single V4L2 control by CID.
macro_rules! spawn_cid_control_service {
    ($fn_name:ident, $service:ident, $cid:expr) => {
        fn $fn_name(runner: Arc<NodeRunner>, camera: Camera) {
            tokio::spawn(async move {
                serving::serve(
                    stringify!($service),
                    runner.cancellation_token().cancelled(),
                    || {
                        $service::handle_requests(&runner, |req| {
                            set_level(&mut *lock_ignoring_poison(&camera), $cid, req.data.value)
                                .map($service::Response::new)
                                .map_err(|failure| camera_core::control_failure!($service, failure))
                        })
                    },
                )
                .await;
            });
        }
    };
}

// The ZED takes a UVC gain of 0..8.
spawn_cid_control_service!(spawn_set_color_gain, set_color_gain, CID_GAIN);
spawn_cid_control_service!(
    spawn_set_color_brightness,
    set_color_brightness,
    CID_BRIGHTNESS
);
spawn_cid_control_service!(spawn_set_color_contrast, set_color_contrast, CID_CONTRAST);

#[cfg(test)]
mod tests {
    use super::*;
    use camera_core_testing::FakeDevice;
    use zed_camera::geometry::RectifiedLeft;

    /// The frame sensor_mounts gives the camera.
    const CAMERA_FRAME: &str = "chest_color_optical_frame";

    #[test]
    fn only_a_valid_capture_stamp_reaches_the_publisher() {
        let failures = LatchedLog::warn("stereo capture");
        let clock = Duration::from_secs(500);
        let now = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000);
        let stamp = |captured| frame_timestamp(captured, Ok(clock), now, &failures);
        assert_eq!(stamp(Err("unknown clock".into())), None);
        assert_eq!(stamp(Ok(clock + Duration::from_secs(1))), None);
        let delay = Duration::from_millis(40);
        assert_eq!(stamp(Ok(clock - delay)), Some(now - delay));
    }

    fn session() -> SessionGeometry {
        Geometry::new(
            Size {
                width: 1280,
                height: 720,
            },
            RectifiedLeft {
                fx: 700.25,
                fy: 700.75,
                cx: 652.125,
                cy: 351.5,
            },
            Size {
                width: 640,
                height: 360,
            },
            98.5,
            65534.0,
        )
    }

    #[test]
    fn each_answer_reads_its_own_stream_and_names_the_frames_alignment() {
        let color = color_intrinsics(&session()).unwrap();
        assert_eq!((color.width, color.height), (1280, 720));
        assert_eq!(
            (color.fx, color.fy, color.cx, color.cy),
            (700.25, 700.75, 652.125, 351.5)
        );
        assert_eq!(color.distortion_model, "none");
        assert!(color.distortion.is_empty());

        let depth = depth_intrinsics(&session()).unwrap();
        assert_eq!((depth.width, depth.height), (640, 360));
        assert_eq!((depth.fx, depth.cx), (350.125, 325.8125));
        assert_eq!(depth.depth_model, "z");
        assert_eq!((depth.min_depth_m, depth.max_depth_m), (0.0985, 65.534));
        // The value every frame header carries.
        assert_eq!(depth.align_mode, ALIGN_MODE);

        let pose = depth_to_color_extrinsics(&session(), CAMERA_FRAME).unwrap();
        assert_eq!(pose.align_mode, depth.align_mode);
        assert_eq!(pose.depth_to_color.position, [0.0, 0.0, 0.0]);
        assert_eq!(pose.depth_to_color.orientation, [0.0, 0.0, 0.0, 1.0]);
        // The pose of the depth optical frame in the camera's frame, holding at every time.
        assert_eq!(pose.depth_to_color.frame, CAMERA_FRAME);
    }

    #[test]
    fn both_pictures_of_a_frameset_name_the_camera_frame_and_one_capture_index() {
        let timestamp = SystemTime::UNIX_EPOCH + Duration::from_secs(1_780_000_000);
        let (color, depth) = picture_headers(CAMERA_FRAME, 7, timestamp);
        for (frame, capture_index, at, align_mode) in [
            (
                color.frame,
                color.capture_index,
                color.timestamp,
                color.align_mode,
            ),
            (
                depth.frame,
                depth.capture_index,
                depth.timestamp,
                depth.align_mode,
            ),
        ] {
            assert_eq!(frame, CAMERA_FRAME);
            assert_eq!(capture_index, 7);
            assert_eq!(at, timestamp);
            assert_eq!(align_mode, ALIGN_MODE);
        }
    }

    #[test]
    fn without_a_geometry_every_answer_refuses_with_the_reason() {
        let none: SessionGeometry =
            Err("the rectified focal lengths are not positive numbers".into());
        let color = color_intrinsics(&none).unwrap_err();
        assert_eq!(color.kind, get_color_intrinsics::FailureKind::Rejected);
        assert!(color.message.contains("focal lengths"));

        let depth = depth_intrinsics(&none).unwrap_err();
        assert_eq!(depth.kind, get_depth_intrinsics::FailureKind::Rejected);
        assert!(depth.message.contains("focal lengths"));

        let pose = depth_to_color_extrinsics(&none, CAMERA_FRAME).unwrap_err();
        assert_eq!(
            pose.kind,
            get_depth_to_color_extrinsics::FailureKind::Rejected
        );
        assert!(pose.message.contains("focal lengths"));
    }

    fn exposure_request(mode: &str, value: Option<i32>) -> set_color_exposure::Request {
        set_color_exposure::Request {
            instance_id: "caller".to_string(),
            core_node: "core".to_string(),
            data: set_color_exposure::RequestData {
                mode: mode.to_string(),
                value,
            },
        }
    }

    #[test]
    fn auto_exposure_without_a_value_answers_that_the_camera_reports_none() {
        let response = color_exposure(exposure_request("auto", None)).unwrap();
        assert_eq!(response.current_value, VALUE_UNAVAILABLE);
    }

    #[test]
    fn auto_exposure_with_a_value_is_rejected_naming_the_field() {
        let refused = color_exposure(exposure_request("auto", Some(120))).unwrap_err();
        assert_eq!(refused.kind, set_color_exposure::FailureKind::Rejected);
        assert_eq!(refused.message, "auto mode takes no `value`: leave it out");
    }

    #[test]
    fn manual_exposure_and_an_unknown_mode_are_rejected() {
        let manual = color_exposure(exposure_request("manual", Some(120))).unwrap_err();
        assert_eq!(manual.kind, set_color_exposure::FailureKind::Rejected);
        assert!(
            manual.message.contains("not available"),
            "{}",
            manual.message
        );
        let without_value = color_exposure(exposure_request("manual", None)).unwrap_err();
        assert_eq!(
            without_value.kind,
            set_color_exposure::FailureKind::Rejected
        );
        assert_eq!(without_value.message, "manual mode requires `value`");
        let unknown = color_exposure(exposure_request("dim", Some(120))).unwrap_err();
        assert_eq!(unknown.kind, set_color_exposure::FailureKind::Rejected);
        assert!(unknown.message.contains("\"dim\""), "{}", unknown.message);
    }

    fn white_balance_request(
        mode: &str,
        temperature: Option<i32>,
    ) -> set_color_white_balance::Request {
        set_color_white_balance::Request {
            instance_id: "caller".to_string(),
            core_node: "core".to_string(),
            data: set_color_white_balance::RequestData {
                mode: mode.to_string(),
                temperature,
            },
        }
    }

    #[test]
    fn auto_white_balance_answers_the_temperature_it_runs_at() {
        let mut device = FakeDevice::rounding_to(10).holding(CID_WHITE_BALANCE_TEMPERATURE, 5200);
        let answer = color_white_balance(&mut device, white_balance_request("auto", None)).unwrap();
        assert_eq!(answer.current_temperature, 5200);
        assert_eq!(device.writes(), [(CID_AUTO_WHITE_BALANCE, 1)]);
    }

    #[test]
    fn manual_white_balance_answers_the_temperature_the_driver_kept() {
        let mut device = FakeDevice::rounding_to(100);
        let answer =
            color_white_balance(&mut device, white_balance_request("manual", Some(4630))).unwrap();
        assert_eq!(answer.current_temperature, 4600);
        assert_eq!(
            device.writes(),
            [
                (CID_AUTO_WHITE_BALANCE, 0),
                (CID_WHITE_BALANCE_TEMPERATURE, 4630)
            ]
        );
    }

    #[test]
    fn a_white_balance_mode_with_the_wrong_temperature_is_rejected_before_any_write() {
        for (mode, temperature, message) in [
            (
                "auto",
                Some(0),
                "auto mode takes no `temperature`: leave it out",
            ),
            ("manual", None, "manual mode requires `temperature`"),
        ] {
            let mut device = FakeDevice::rounding_to(1);
            let refused =
                color_white_balance(&mut device, white_balance_request(mode, temperature))
                    .unwrap_err();
            assert_eq!(refused.kind, set_color_white_balance::FailureKind::Rejected);
            assert_eq!(refused.message, message);
            assert!(device.writes().is_empty());
        }
    }

    #[test]
    fn a_white_balance_the_driver_gives_no_reading_of_answers_minus_one() {
        for setting in [AutoManualSetting::Auto, AutoManualSetting::Manual(4600)] {
            let mut device = FakeDevice::rounding_to(1).without_readings();
            assert_eq!(
                WHITE_BALANCE.set(&mut device, setting),
                Ok(VALUE_UNAVAILABLE),
                "{setting:?}"
            );
        }
    }
}

/// The node's start over the generated harness, with a device path that holds no device and
/// its sensor_mounts link bound to the generated mock or vacant: the node reads the frame every
/// picture names before it opens the camera, so each start ends at the camera's open, or before
/// it when a bound sensor_mounts places no camera of the node's name.
#[cfg(test)]
mod start {
    use std::time::Duration;

    use peppygen::Parameters;
    use peppygen::fixtures::harness::{Config, Harness};
    use peppygen::mock::deps::sensor_mounts::describe_sensors::ResponseData;
    use peppygen::parameters::depth::Depth;

    /// Bounds every wait for a request or the end of the start. Generous: the assertions are
    /// about what happens, never about how fast.
    const TIMEOUT: Duration = Duration::from_secs(20);

    /// The name the camera runs under. The harness runs the node outside any copy, so the
    /// instance id is the name as it is.
    const CAMERA: &str = "chest";

    fn config(instance_id: &str) -> Config {
        Config {
            parameters: Some(Parameters {
                // A device path that holds no device, so the camera's open fails.
                device_path: "/dev/video97".to_owned(),
                resolution: "vga".to_owned(),
                frame_rate: 30,
                depth: Depth {
                    min_depth_m: 0.3,
                    downscale: 1,
                    block_size: 5,
                },
            }),
            instance_id: Some(instance_id.to_owned()),
            ..Config::default()
        }
    }

    fn strings(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    /// A robot with this chest camera and a wrist camera on its left arm.
    fn sensors() -> ResponseData {
        ResponseData {
            robot_frame: "base_link".to_owned(),
            sensor_names: strings(&[CAMERA, "wrist_left"]),
            sensor_kinds: strings(&["rgbd_camera", "rgb_camera"]),
            sensor_frames: strings(&[
                "chest_color_optical_frame",
                "wrist_left_color_optical_frame",
            ]),
            carried_by: strings(&["", "left_arm"]),
        }
    }

    /// The error the node's start failed with, once its setup returned.
    async fn start_error(harness: Harness) -> String {
        let deadline = tokio::time::Instant::now() + TIMEOUT;
        while !harness.setup_finished() {
            assert!(
                tokio::time::Instant::now() < deadline,
                "the setup never returned"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        harness
            .shutdown()
            .await
            .expect_err("the start fails")
            .to_string()
    }

    /// The node running as `instance_id` with its sensor_mounts link bound to the robot
    /// `sensors` describes, its ask of describe_sensors answered: how many asks reached
    /// sensor_mounts, and the error its start failed with.
    async fn failed_start(instance_id: &str) -> peppygen::Result<(usize, String)> {
        let (harness, mocks) = Harness::start_with(config(instance_id), super::setup).await?;
        let mounts = mocks
            .deps
            .sensor_mounts
            .expect("a bound sensor_mounts link starts its mock");
        mounts
            .describe_sensors
            .next_request(TIMEOUT)
            .await?
            .respond(sensors())
            .await?;
        let refusal = start_error(harness).await;
        Ok((mounts.describe_sensors.captured_count(), refusal))
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_camera_sensor_mounts_lists_reads_its_frame_and_then_opens_its_device()
    -> peppygen::Result<()> {
        let (asks, refusal) = failed_start(CAMERA).await?;
        assert_eq!(asks, 1);
        assert!(refusal.contains("open zed pipeline"), "{refusal}");
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_camera_with_its_sensor_mounts_link_vacant_opens_its_device_asking_nothing()
    -> peppygen::Result<()> {
        let config = Config {
            sensor_mounts_vacant: true,
            ..config(CAMERA)
        };
        let (harness, mocks) = Harness::start_with(config, super::setup).await?;
        assert!(
            mocks.deps.sensor_mounts.is_none(),
            "a vacant boot starts no sensor_mounts mock"
        );
        let refusal = start_error(harness).await;
        assert!(refusal.contains("open zed pipeline"), "{refusal}");
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_camera_sensor_mounts_does_not_list_fails_its_start_before_it_opens_its_device()
    -> peppygen::Result<()> {
        let (asks, refusal) = failed_start("head").await?;
        assert_eq!(asks, 1);
        assert!(
            refusal.contains(
                "sensor_mounts' describe_sensors names no sensor \"head\" (its sensor_names: \
                 chest, wrist_left): run the camera under one of those names, or bind its \
                 sensor_mounts link to the robot that carries it"
            ),
            "{refusal}"
        );
        Ok(())
    }
}
