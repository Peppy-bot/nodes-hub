//! The node's wiring: parses the parameters, opens the pipeline, hands its
//! framesets from the capture loop to the emit task, and serves the
//! rgbd_camera and camera_geometry services from the pipeline handle.

use std::num::NonZeroU8;
use std::sync::Arc;
use std::time::SystemTime;

use peppygen::consumed_services::sensor_mounts::describe_sensors;
use peppygen::emitted_topics::camera::{depth_stream, video_stream};
use peppygen::exposed_services::camera::{
    depth_stream_info, set_color_brightness, set_color_contrast, set_color_exposure,
    set_color_gain, set_color_white_balance, video_stream_info,
};
use peppygen::exposed_services::geometry::{
    get_color_intrinsics, get_depth_intrinsics, get_depth_to_color_extrinsics,
};
use peppygen::exposed_services::{set_align_mode, set_depth_gain, set_depth_laser_power_mw};
use peppygen::{NodeRunner, Parameters, Result};
use peppylib::runtime::CancellationToken;
use tokio::sync::{mpsc, oneshot};
use tracing::{error, info};

use camera_core::controls::{AutoManualSetting, ControlFailure};
use camera_core::encoding::DEPTH_ENCODING;
use camera_core::geometry::Z_DEPTH_MODEL;
use camera_core::pinhole::Intrinsics;
use camera_core::sensor_mounts::{CAMERA, DESCRIBE_SENSORS_TIMEOUT, DescribedSensors, read_sensor};
use control_core::serving;

use crate::frame::FrameSet;
use crate::modes::{AlignMode, parse_color_format};
use crate::pipeline::{
    Capture, EMIT_CHANNEL_CAPACITY, PipelineConfig, PipelineHandle, PublishedGeometry,
    StreamSettings, open,
};
use crate::stream::StreamPair;

/// Opens the pipeline, starts the capture loop and the emit task, and serves
/// every service until the node stops.
pub async fn setup(params: Parameters, node_runner: Arc<NodeRunner>) -> Result<()> {
    let Parameters {
        serial,
        color_width,
        color_height,
        color_fps,
        color_format,
        depth_width,
        depth_height,
        depth_fps,
        align_mode,
    } = params;

    let color_format = parse_color_format(&color_format).map_err(std::io::Error::other)?;
    let align_mode = AlignMode::try_from(align_mode.as_str())
        .map_err(|e| std::io::Error::other(format!("align_mode: {e}")))?;
    let color_fps = parse_fps("color_fps", color_fps)?;
    let depth_fps = parse_fps("depth_fps", depth_fps)?;

    let cfg = PipelineConfig {
        serial: if serial.is_empty() {
            None
        } else {
            Some(serial.clone())
        },
        streams: StreamPair {
            color: StreamSettings {
                width: color_width,
                height: color_height,
                fps: color_fps,
            },
            depth: StreamSettings {
                width: depth_width,
                height: depth_height,
                fps: depth_fps,
            },
        },
        color_format,
        align_mode,
    };
    let color_encoding = color_format.name().to_string();
    let depth_encoding = DEPTH_ENCODING.to_string();
    info!(
        "realsense_d4xx opening serial={} color={}x{}@{} {} depth={}x{}@{}",
        if serial.is_empty() {
            "<first device>"
        } else {
            serial.as_str()
        },
        color_width,
        color_height,
        color_fps,
        color_format,
        depth_width,
        depth_height,
        depth_fps,
    );

    // The clock stamping every emission: the OS clock under wall time,
    // the domain's instant under a clock domain.
    peppygen::clock::init(&node_runner).await?;

    // The frame every picture names, read once before the device opens: with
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

    let capture =
        open(cfg).map_err(|e| std::io::Error::other(format!("open realsense pipeline: {e}")))?;
    let handle = capture.handle();

    let (frame_tx, frame_rx) = mpsc::channel::<FrameSet>(EMIT_CHANNEL_CAPACITY);
    let cancel = node_runner.cancellation_token().clone();

    // Long-running video topics
    let capture_done = spawn_capture(capture, frame_tx, cancel);
    // The capture loop owns the pipeline and stops it (`rs2_pipeline_stop`)
    // as it exits; await that from a hook so the hardware teardown
    // completes inside the bounded hook phase rather than blocking the
    // runtime teardown afterwards, unbounded.
    node_runner.on_shutdown(async move {
        let _ = capture_done.await;
    });
    spawn_emit_task(
        node_runner.clone(),
        frame_rx,
        color_encoding.clone(),
        depth_encoding.clone(),
        camera_frame.clone(),
    );

    // Services
    let configured = StreamPair {
        color: (color_width, color_height),
        depth: (depth_width, depth_height),
    };
    spawn_video_stream_info(
        node_runner.clone(),
        handle.clone(),
        configured,
        color_fps.get(),
        color_encoding,
    );
    spawn_depth_stream_info(
        node_runner.clone(),
        handle.clone(),
        configured,
        depth_fps.get(),
        depth_encoding,
        handle.depth_unit(),
    );
    spawn_get_color_intrinsics(node_runner.clone(), handle.clone());
    spawn_get_depth_intrinsics(node_runner.clone(), handle.clone());
    spawn_get_depth_to_color_extrinsics(node_runner.clone(), handle.clone(), camera_frame);
    spawn_set_color_exposure(node_runner.clone(), handle.clone());
    spawn_set_color_white_balance(node_runner.clone(), handle.clone());
    spawn_set_color_gain(node_runner.clone(), handle.clone());
    spawn_set_color_brightness(node_runner.clone(), handle.clone());
    spawn_set_color_contrast(node_runner.clone(), handle.clone());
    spawn_set_depth_gain(node_runner.clone(), handle.clone());
    spawn_set_depth_laser_power_mw(node_runner.clone(), handle.clone());
    spawn_set_align_mode(node_runner.clone(), handle);

    // Log when the shutdown/cancel signal is received so it is visible in
    // the node's stdout (tracing's fmt subscriber writes to stdout).
    node_runner.on_shutdown(async move {
        info!("[realsense_d4xx] Shutdown signal received");
    });

    Ok(())
}

/// Narrow a peppy `u32` fps parameter to `NonZeroU8`. Topic schema's
/// `frames_per_second` is `u8`, and `0` is meaningless.
fn parse_fps(name: &str, value: u32) -> Result<NonZeroU8> {
    u8::try_from(value)
        .ok()
        .and_then(NonZeroU8::new)
        .ok_or_else(|| {
            std::io::Error::other(format!("{name} must be in 1..=255 (got {value})")).into()
        })
}

/// Start the capture loop on a blocking thread. Returns a receiver that
/// resolves once the loop has exited and the pipeline is stopped, for the
/// shutdown hook to await.
fn spawn_capture(
    capture: Capture,
    frame_tx: mpsc::Sender<FrameSet>,
    cancel: CancellationToken,
) -> oneshot::Receiver<()> {
    let cancel_on_panic = cancel.clone();
    let join = tokio::task::spawn_blocking(move || {
        capture.run(frame_tx, cancel);
    });
    let (done_tx, done_rx) = oneshot::channel();
    // A silent capture panic would leave service handlers answering with
    // stale state; propagate it.
    tokio::spawn(async move {
        if let Err(e) = join.await {
            error!("capture task failed: {e}; shutting down");
            cancel_on_panic.cancel();
        }
        let _ = done_tx.send(());
    });
    done_rx
}

// Read from capture and emit to topic, each picture naming `camera_frame`
fn spawn_emit_task(
    runner: Arc<NodeRunner>,
    mut frame_rx: mpsc::Receiver<FrameSet>,
    color_encoding: String,
    depth_encoding: String,
    camera_frame: String,
) {
    tokio::spawn(async move {
        let color_publisher = match video_stream::declare_publisher(&runner).await {
            Ok(publisher) => publisher,
            Err(e) => {
                error!("video_stream declare_publisher: {e}");
                return;
            }
        };
        let depth_publisher = match depth_stream::declare_publisher(&runner).await {
            Ok(publisher) => publisher,
            Err(e) => {
                error!("depth_stream declare_publisher: {e}");
                return;
            }
        };
        while let Some(frameset) = frame_rx.recv().await {
            let FrameSet {
                capture_index,
                timestamp,
                align_mode,
                images: StreamPair { color, depth },
            } = frameset;
            let (color_header, depth_header) =
                picture_headers(&camera_frame, capture_index, timestamp, align_mode);
            match video_stream::build_message(
                color_header,
                color_encoding.clone(),
                color.width,
                color.height,
                color.data,
            ) {
                Ok(payload) => {
                    if let Err(e) = color_publisher.publish(payload).await {
                        error!("video_stream publish: {e}");
                    }
                }
                Err(e) => error!("video_stream build_message: {e}"),
            }

            match depth_stream::build_message(
                depth_header,
                depth_encoding.clone(),
                depth.width,
                depth.height,
                depth.data,
            ) {
                Ok(payload) => {
                    if let Err(e) = depth_publisher.publish(payload).await {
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
    align_mode: AlignMode,
) -> (video_stream::MessageHeader, depth_stream::MessageHeader) {
    (
        video_stream::MessageHeader {
            timestamp,
            frame: camera_frame.to_owned(),
            capture_index,
            align_mode: align_mode.as_str().to_owned(),
        },
        depth_stream::MessageHeader {
            timestamp,
            frame: camera_frame.to_owned(),
            capture_index,
            align_mode: align_mode.as_str().to_owned(),
        },
    )
}

/// video_stream_info answers the size the colour frames have under the
/// current align mode, worked out per request because set_align_mode
/// changes it while the node runs.
fn spawn_video_stream_info(
    runner: Arc<NodeRunner>,
    handle: Arc<PipelineHandle>,
    configured: StreamPair<(u32, u32)>,
    fps: u8,
    encoding: String,
) {
    tokio::spawn(async move {
        serving::serve(
            "video_stream_info",
            runner.cancellation_token().cancelled(),
            || {
                video_stream_info::handle_requests(&runner, |_req| {
                    let (width, height) = handle.align_mode().published(configured).color;
                    Ok(video_stream_info::Response::new(
                        width,
                        height,
                        fps,
                        encoding.clone(),
                    ))
                })
            },
        )
        .await;
    });
}

/// depth_stream_info answers the size the depth frames have under the
/// current align mode, as video_stream_info does for colour.
fn spawn_depth_stream_info(
    runner: Arc<NodeRunner>,
    handle: Arc<PipelineHandle>,
    configured: StreamPair<(u32, u32)>,
    fps: u8,
    encoding: String,
    depth_unit: f32,
) {
    tokio::spawn(async move {
        serving::serve(
            "depth_stream_info",
            runner.cancellation_token().cancelled(),
            || {
                depth_stream_info::handle_requests(&runner, |_req| {
                    let (width, height) = handle.align_mode().published(configured).depth;
                    Ok(depth_stream_info::Response::new(
                        width,
                        height,
                        fps,
                        encoding.clone(),
                        depth_unit,
                    ))
                })
            },
        )
        .await;
    });
}

/// get_color_intrinsics: the colour stream's model under the current mode.
/// A calibration that could not be read, or that the contract cannot
/// express, gives an error reply with `rejected`.
fn color_intrinsics(
    published: &PublishedGeometry,
) -> std::result::Result<get_color_intrinsics::Response, get_color_intrinsics::Failure> {
    let refuse = |reason: &String| {
        get_color_intrinsics::Failure::new(
            get_color_intrinsics::FailureKind::Rejected,
            reason.clone(),
        )
    };
    match published.as_ref().map(|p| &p.pinholes.color) {
        Ok(Ok(color)) => {
            let Intrinsics {
                width,
                height,
                fx,
                fy,
                cx,
                cy,
                distortion_model,
                distortion,
            } = color.intrinsics();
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
        Ok(Err(reason)) | Err(reason) => Err(refuse(reason)),
    }
}

/// get_depth_intrinsics: the depth stream's model under the current mode,
/// what a sample measures, and the mode the answer describes. Refused as
/// get_color_intrinsics is.
fn depth_intrinsics(
    published: &PublishedGeometry,
) -> std::result::Result<get_depth_intrinsics::Response, get_depth_intrinsics::Failure> {
    let refuse = |reason: &String| {
        get_depth_intrinsics::Failure::new(
            get_depth_intrinsics::FailureKind::Rejected,
            reason.clone(),
        )
    };
    let published = published.as_ref().map_err(refuse)?;
    match (&published.pinholes.depth, &published.depth_range_m) {
        (Ok(depth), Ok((min_depth_m, max_depth_m))) => {
            let Intrinsics {
                width,
                height,
                fx,
                fy,
                cx,
                cy,
                distortion_model,
                distortion,
            } = depth.intrinsics();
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
                *min_depth_m,
                *max_depth_m,
                published.align_mode.as_str().to_string(),
            ))
        }
        (Err(reason), _) | (_, Err(reason)) => Err(refuse(reason)),
    }
}

/// get_depth_to_color_extrinsics: the device's transform while the streams
/// are unaligned, the identity while one is warped into the other, in
/// `camera_frame`, holding at every time. Refused as get_color_intrinsics is.
fn depth_to_color_extrinsics(
    published: &PublishedGeometry,
    camera_frame: &str,
) -> std::result::Result<
    get_depth_to_color_extrinsics::Response,
    get_depth_to_color_extrinsics::Failure,
> {
    let refuse = |reason: &String| {
        get_depth_to_color_extrinsics::Failure::new(
            get_depth_to_color_extrinsics::FailureKind::Rejected,
            reason.clone(),
        )
    };
    let published = published.as_ref().map_err(refuse)?;
    let pose = published.depth_to_color.as_ref().map_err(refuse)?;
    Ok(get_depth_to_color_extrinsics::Response::new(
        published.align_mode.as_str().to_string(),
        get_depth_to_color_extrinsics::ResponseDepthToColor {
            frame: camera_frame.to_owned(),
            position: pose.position().position(),
            orientation: pose.orientation().to_xyzw(),
        },
    ))
}

/// One camera_geometry service. The geometry is worked out per request,
/// because set_align_mode changes what the node publishes while it runs. A
/// service whose answer names the camera's frame takes it as `$frame`.
macro_rules! spawn_geometry_service {
    ($fn_name:ident, $service:ident, $respond:ident $(, $frame:ident)?) => {
        fn $fn_name(runner: Arc<NodeRunner>, handle: Arc<PipelineHandle> $(, $frame: String)?) {
            tokio::spawn(async move {
                serving::serve(
                    stringify!($service),
                    runner.cancellation_token().cancelled(),
                    || {
                        $service::handle_requests(&runner, |_req| {
                            $respond(&handle.published_geometry() $(, &$frame)?)
                        })
                    },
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

/// One service that writes a device option in an auto or a manual mode,
/// with `$set` of the pipeline handle, and answers the value the device
/// holds after the write, or -1 when it gives none. A request that
/// `$setting` refuses gets an error reply with `rejected`.
macro_rules! spawn_mode_control_service {
    ($fn_name:ident, $service:ident, $set:ident, $setting:expr) => {
        fn $fn_name(runner: Arc<NodeRunner>, handle: Arc<PipelineHandle>) {
            tokio::spawn(async move {
                serving::serve(
                    stringify!($service),
                    runner.cancellation_token().cancelled(),
                    || {
                        $service::handle_requests(&runner, |req| {
                            $setting(&req.data)
                                .and_then(|setting| handle.$set(setting))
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

fn exposure_setting(
    data: &set_color_exposure::RequestData,
) -> std::result::Result<AutoManualSetting, ControlFailure> {
    AutoManualSetting::of_request(&data.mode, data.value, "value")
}

fn white_balance_setting(
    data: &set_color_white_balance::RequestData,
) -> std::result::Result<AutoManualSetting, ControlFailure> {
    AutoManualSetting::of_request(&data.mode, data.temperature, "temperature")
}

spawn_mode_control_service!(
    spawn_set_color_exposure,
    set_color_exposure,
    set_color_exposure,
    exposure_setting
);
spawn_mode_control_service!(
    spawn_set_color_white_balance,
    set_color_white_balance,
    set_color_white_balance,
    white_balance_setting
);

/// One service that writes a single device option, with `$set` of the
/// pipeline handle, and answers the value the device holds after the write,
/// or -1 when it gives none.
macro_rules! spawn_value_control_service {
    ($fn_name:ident, $service:ident, $set:ident) => {
        fn $fn_name(runner: Arc<NodeRunner>, handle: Arc<PipelineHandle>) {
            tokio::spawn(async move {
                serving::serve(
                    stringify!($service),
                    runner.cancellation_token().cancelled(),
                    || {
                        $service::handle_requests(&runner, |req| {
                            handle
                                .$set(req.data.value)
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

spawn_value_control_service!(spawn_set_color_gain, set_color_gain, set_color_gain);
spawn_value_control_service!(
    spawn_set_color_brightness,
    set_color_brightness,
    set_color_brightness
);
spawn_value_control_service!(
    spawn_set_color_contrast,
    set_color_contrast,
    set_color_contrast
);
spawn_value_control_service!(spawn_set_depth_gain, set_depth_gain, set_depth_gain);
spawn_value_control_service!(
    spawn_set_depth_laser_power_mw,
    set_depth_laser_power_mw,
    set_depth_laser_power_mw
);

/// set_align_mode switches the alignment the capture loop applies from the
/// next frame on. An unknown mode gives an error reply with `rejected`.
fn spawn_set_align_mode(runner: Arc<NodeRunner>, handle: Arc<PipelineHandle>) {
    tokio::spawn(async move {
        serving::serve(
            "set_align_mode",
            runner.cancellation_token().cancelled(),
            || {
                set_align_mode::handle_requests(&runner, |req| {
                    let mode = AlignMode::try_from(req.data.mode.as_str()).map_err(|reason| {
                        set_align_mode::Failure::new(set_align_mode::FailureKind::Rejected, reason)
                    })?;
                    handle.set_align_mode(mode);
                    Ok(set_align_mode::Response::new(mode.as_str().to_string()))
                })
            },
        )
        .await;
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_fps_accepts_valid_range() {
        assert_eq!(parse_fps("fps", 1).unwrap().get(), 1);
        assert_eq!(parse_fps("fps", 30).unwrap().get(), 30);
        assert_eq!(parse_fps("fps", 255).unwrap().get(), 255);
    }

    #[test]
    fn parse_fps_rejects_zero() {
        let err = parse_fps("color_fps", 0).unwrap_err();
        assert!(
            err.to_string()
                .contains("color_fps must be in 1..=255 (got 0)")
        );
    }

    #[test]
    fn parse_fps_rejects_over_u8() {
        let err = parse_fps("depth_fps", 256).unwrap_err();
        assert!(
            err.to_string()
                .contains("depth_fps must be in 1..=255 (got 256)")
        );
    }

    #[test]
    fn manual_mode_requires_the_setpoint_and_auto_mode_takes_none() {
        let exposure = |mode: &str, value| {
            exposure_setting(&set_color_exposure::RequestData {
                mode: mode.to_owned(),
                value,
            })
        };
        let white_balance = |mode: &str, temperature| {
            white_balance_setting(&set_color_white_balance::RequestData {
                mode: mode.to_owned(),
                temperature,
            })
        };
        let refused = |message: &str| Err(ControlFailure::rejected(message));

        assert_eq!(exposure("auto", None), Ok(AutoManualSetting::Auto));
        assert_eq!(
            exposure("manual", Some(120)),
            Ok(AutoManualSetting::Manual(120))
        );
        assert_eq!(
            exposure("auto", Some(0)),
            refused("auto mode takes no `value`: leave it out")
        );
        assert_eq!(
            exposure("manual", None),
            refused("manual mode requires `value`")
        );

        assert_eq!(white_balance("auto", None), Ok(AutoManualSetting::Auto));
        assert_eq!(
            white_balance("manual", Some(4600)),
            Ok(AutoManualSetting::Manual(4600))
        );
        assert_eq!(
            white_balance("auto", Some(0)),
            refused("auto mode takes no `temperature`: leave it out")
        );
        assert_eq!(
            white_balance("manual", None),
            refused("manual mode requires `temperature`")
        );
    }

    use crate::geometry::tests::d435;
    use crate::geometry::{Calibration, Distortion, StreamExtrinsics};

    /// The frame sensor_mounts gives the camera.
    const CAMERA_FRAME: &str = "chest_color_optical_frame";

    #[test]
    fn both_pictures_of_a_frameset_name_the_camera_frame_and_one_capture_index() {
        let timestamp = SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_780_000_000);
        let (color, depth) = picture_headers(CAMERA_FRAME, 7, timestamp, AlignMode::DepthToColor);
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
            assert_eq!(align_mode, "depth_to_color");
        }
    }

    /// The D435 of the geometry tests, its depth imager straight beside the
    /// colour one.
    fn calibration() -> Calibration {
        Calibration {
            depth_to_color: StreamExtrinsics {
                rotation: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                translation: [0.015, 0.0, 0.0],
            },
            ..d435()
        }
    }

    #[test]
    fn both_depth_answers_name_the_mode_the_frames_carry() {
        for mode in [
            AlignMode::None,
            AlignMode::DepthToColor,
            AlignMode::ColorToDepth,
        ] {
            let published = Ok(calibration().published(mode));
            let depth = depth_intrinsics(&published).unwrap();
            let pose = depth_to_color_extrinsics(&published, CAMERA_FRAME).unwrap();
            // The spelling the frame headers use.
            assert_eq!(depth.align_mode, mode.as_str());
            assert_eq!(pose.align_mode, mode.as_str());
        }
    }

    #[test]
    fn the_answers_follow_the_align_mode() {
        let unaligned = Ok(calibration().published(AlignMode::None));
        let depth = depth_intrinsics(&unaligned).unwrap();
        assert_eq!((depth.width, depth.height, depth.fx), (848, 480, 423.5));
        assert_eq!(depth.depth_model, "z");
        assert_eq!(depth.distortion_model, "none");
        let pose = depth_to_color_extrinsics(&unaligned, CAMERA_FRAME).unwrap();
        assert_eq!(
            pose.depth_to_color.position,
            [f64::from(0.015_f32), 0.0, 0.0]
        );
        assert_eq!(pose.depth_to_color.orientation, [0.0, 0.0, 0.0, 1.0]);
        // The pose of the depth optical frame in the camera's frame, holding at every time.
        assert_eq!(pose.depth_to_color.frame, CAMERA_FRAME);

        // Aligned to colour, the depth frames are colour-shaped and there is
        // nothing left between the two frames.
        let aligned = Ok(calibration().published(AlignMode::DepthToColor));
        let depth = depth_intrinsics(&aligned).unwrap();
        assert_eq!((depth.width, depth.height, depth.fx), (1280, 720, 915.25));
        let pose = depth_to_color_extrinsics(&aligned, CAMERA_FRAME).unwrap();
        assert_eq!(pose.depth_to_color.position, [0.0, 0.0, 0.0]);

        // Aligned to depth, it is the colour frames that change shape.
        let color =
            color_intrinsics(&Ok(calibration().published(AlignMode::ColorToDepth))).unwrap();
        assert_eq!((color.width, color.height, color.fx), (848, 480, 423.5));
    }

    #[test]
    fn a_calibration_that_could_not_be_read_refuses_everything_with_the_reason() {
        let unread: PublishedGeometry =
            Err("read the Color intrinsics: device disconnected".to_string());
        let color = color_intrinsics(&unread).unwrap_err();
        assert_eq!(color.kind, get_color_intrinsics::FailureKind::Rejected);
        let depth = depth_intrinsics(&unread).unwrap_err();
        assert_eq!(depth.kind, get_depth_intrinsics::FailureKind::Rejected);
        let pose = depth_to_color_extrinsics(&unread, CAMERA_FRAME).unwrap_err();
        assert_eq!(
            pose.kind,
            get_depth_to_color_extrinsics::FailureKind::Rejected
        );
        for message in [&color.message, &depth.message, &pose.message] {
            assert!(message.contains("device disconnected"), "{message}");
        }
    }

    #[test]
    fn a_colour_distortion_the_contract_cannot_express_refuses_only_what_it_touches() {
        let mut distorted = calibration();
        distorted.streams.color.distortion = Distortion::ModifiedBrownConrady;
        distorted.streams.color.coeffs = [-0.055, 0.066, -0.0007, 0.0005, -0.021];
        let unaligned = Ok(distorted.published(AlignMode::None));
        let color = color_intrinsics(&unaligned).unwrap_err();
        assert_eq!(color.kind, get_color_intrinsics::FailureKind::Rejected);
        assert!(
            color.message.contains("cannot express"),
            "{}",
            color.message
        );
        assert!(depth_intrinsics(&unaligned).is_ok());
        assert!(depth_to_color_extrinsics(&unaligned, CAMERA_FRAME).is_ok());
        // Warped into the colour image, depth carries the colour distortion.
        let depth =
            depth_intrinsics(&Ok(distorted.published(AlignMode::DepthToColor))).unwrap_err();
        assert_eq!(depth.kind, get_depth_intrinsics::FailureKind::Rejected);
    }

    #[test]
    fn the_stream_infos_take_the_targets_size_under_alignment() {
        // What the geometry answers say of the aligned streams, the stream
        // infos say too: a consumer comparing the two never sees a depth
        // answer of 1280x720 beside a depth_stream_info of 848x480.
        let configured = StreamPair {
            color: (1280, 720),
            depth: (848, 480),
        };
        let unaligned = AlignMode::None.published(configured);
        assert_eq!(
            (unaligned.color, unaligned.depth),
            ((1280, 720), (848, 480))
        );
        let to_color = AlignMode::DepthToColor.published(configured);
        assert_eq!((to_color.color, to_color.depth), ((1280, 720), (1280, 720)));
        let to_depth = AlignMode::ColorToDepth.published(configured);
        assert_eq!((to_depth.color, to_depth.depth), ((848, 480), (848, 480)));
        for mode in [
            AlignMode::None,
            AlignMode::DepthToColor,
            AlignMode::ColorToDepth,
        ] {
            let sizes = mode.published(configured);
            let published = calibration().published(mode);
            let (color, depth) = (
                published.pinholes.color.unwrap(),
                published.pinholes.depth.unwrap(),
            );
            assert_eq!(sizes.color, (color.width(), color.height()), "{mode}");
            assert_eq!(sizes.depth, (depth.width(), depth.height()), "{mode}");
        }
    }

    #[test]
    fn the_inverse_model_a_d4xx_colour_stream_reports_passes_through_by_name() {
        let mut distorted = calibration();
        distorted.streams.color.coeffs = [-0.055, 0.066, -0.0007, 0.0005, -0.021];
        let color = color_intrinsics(&Ok(distorted.published(AlignMode::None))).unwrap();
        assert_eq!(color.distortion_model, "inverse_plumb_bob");
        assert_eq!(
            color.distortion,
            [-0.055_f32, 0.066, -0.0007, 0.0005, -0.021].map(f64::from)
        );
        let depth = depth_intrinsics(&Ok(distorted.published(AlignMode::DepthToColor))).unwrap();
        assert_eq!(depth.distortion_model, "inverse_plumb_bob");
    }
}
