//! The relay loops and their assembly: pictures forward to the contract
//! surface, each in the camera's frame that sensor_mounts gives, the
//! stream descriptions feed the info services, the camera geometry feeds the
//! geometry services, the colour controls and the profile forward to the
//! simulation's camera response model under the names of the camera and its
//! robot, which the simulation link gives, and `setup` wires them together.

use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use camera_core::geometry::{depth_range_is_valid, depth_unit_is_valid, pinhole_is_valid};
use camera_core::relay::{ControlRoute, NO_GEOMETRY_MESSAGE};
use camera_core::sensor_mounts::{
    CAMERA, DESCRIBE_SENSORS_TIMEOUT, DescribedSensors, MountedSensor, check_relayed_frame,
    read_linked_sensor,
};
use camera_core::{linked_sensor, spawn_forwarding_control};
use control_core::geometry::Pose;
use control_core::latched_log::LatchedLog;
use control_core::receiving::receive;
use control_core::report_once::ReportOnce;
use control_core::serving;
use control_core::sync::lock_ignoring_poison;
use peppygen::consumed_services::control::{
    describe_camera, reset_camera as control_reset_camera, set_camera_brightness,
    set_camera_contrast, set_camera_exposure, set_camera_gain, set_camera_white_balance,
};
use peppygen::consumed_services::sensor_mounts::describe_sensors;
use peppygen::consumed_topics::simulation::{
    depth_stream as simulation_depth, geometry as simulation_geometry, stream_info,
    video_stream as simulation_video,
};
use peppygen::emitted_topics::camera::{
    depth_stream as camera_depth, video_stream as camera_video,
};
use peppygen::exposed_services::camera::{
    depth_stream_info, set_color_brightness, set_color_contrast, set_color_exposure,
    set_color_gain, set_color_white_balance, video_stream_info,
};
use peppygen::exposed_services::geometry::{
    get_color_intrinsics, get_depth_intrinsics, get_depth_to_color_extrinsics,
};
use peppygen::exposed_services::profile::{get_camera_profile, reset_camera};
use peppygen::{NodeRunner, Parameters, Result};
use peppylib::runtime::CancellationToken;
use tracing::{error, info, warn};

/// Set when a relay leg ends on its own. `setup` returns as soon as the legs
/// are spawned, so the flag, not its return value, is what tells the binary a
/// leg died: without it the process exits clean and the stack shows a node
/// that stopped relaying as a healthy finish.
static LEG_DIED: AtomicBool = AtomicBool::new(false);

/// Whether a relay leg ended on its own.
pub fn leg_died() -> bool {
    LEG_DIED.load(Ordering::SeqCst)
}

/// The simulation's latest stream description; zeros until the first one arrives.
#[derive(Clone, Default)]
struct StreamDescription {
    width: u32,
    height: u32,
    frames_per_second: u8,
    encoding: String,
    depth_width: u32,
    depth_height: u32,
    depth_encoding: String,
    depth_unit: f32,
}

type SharedDescription = Arc<Mutex<StreamDescription>>;

/// The simulation's latest camera geometry, kept as it came; none until the
/// first one arrives.
type SharedGeometry = Arc<Mutex<Option<simulation_geometry::Message>>>;

/// The part of a geometry that makes it unusable, if any. A consumer turns a
/// pixel and a depth into a position with these numbers, so one bad part
/// spoils every position: the whole geometry is ignored, as a stream
/// description with an unusable depth_unit is.
fn unusable_part(geometry: &simulation_geometry::Message) -> Option<&'static str> {
    let g = geometry;
    if !pinhole_is_valid(g.width, g.height, g.fx, g.fy, g.cx, g.cy) {
        Some("colour pinhole model")
    } else if !pinhole_is_valid(
        g.depth_width,
        g.depth_height,
        g.depth_fx,
        g.depth_fy,
        g.depth_cx,
        g.depth_cy,
    ) {
        Some("depth pinhole model")
    } else if !depth_range_is_valid(g.min_depth_m, g.max_depth_m) {
        Some("depth range")
    } else if Pose::parse(g.depth_to_color.position, g.depth_to_color.orientation).is_err() {
        Some("depth-to-colour pose")
    } else {
        None
    }
}

/// get_color_intrinsics: the colour stream's pinhole model as the simulation
/// published it.
fn color_intrinsics(g: simulation_geometry::Message) -> get_color_intrinsics::Response {
    get_color_intrinsics::Response::new(
        g.width,
        g.height,
        g.fx,
        g.fy,
        g.cx,
        g.cy,
        g.distortion_model,
        g.distortion,
    )
}

/// get_depth_intrinsics: the depth stream's own pinhole model, what its
/// samples measure and the alignment the answer holds under.
fn depth_intrinsics(g: simulation_geometry::Message) -> get_depth_intrinsics::Response {
    get_depth_intrinsics::Response::new(
        g.depth_width,
        g.depth_height,
        g.depth_fx,
        g.depth_fy,
        g.depth_cx,
        g.depth_cy,
        g.depth_distortion_model,
        g.depth_distortion,
        g.depth_model,
        g.min_depth_m,
        g.max_depth_m,
        g.align_mode,
    )
}

/// get_depth_to_color_extrinsics: where the depth optical frame sits in the
/// colour one, the camera's frame, under the same alignment
/// get_depth_intrinsics names, in the frame the simulation gives it. Both answers come from the one geometry message, so
/// they always agree.
fn depth_to_color_extrinsics(
    g: simulation_geometry::Message,
) -> get_depth_to_color_extrinsics::Response {
    let pose = g.depth_to_color;
    get_depth_to_color_extrinsics::Response::new(
        g.align_mode,
        get_depth_to_color_extrinsics::ResponseDepthToColor {
            frame: pose.frame,
            position: pose.position,
            orientation: pose.orientation,
        },
    )
}

/// Forward one simulation stream to its contract twin, each picture in the
/// frame the simulation names, which is `camera`'s frame; a picture in another
/// frame is dropped, and the first of a run of them logged. Color and depth
/// legs are the same conversation over different topics.
macro_rules! relay_stream {
    ($fn_name:ident, $consume:ident, $emit:ident, $label:literal) => {
        async fn $fn_name(
            runner: Arc<NodeRunner>,
            camera: MountedSensor,
            token: CancellationToken,
        ) {
            let mut sub = match $consume::subscribe(&runner).await {
                Ok(s) => s,
                Err(e) => return error!(concat!("simulation ", $label, " subscribe: {}"), e),
            };
            let publisher = match $emit::declare_publisher(&runner).await {
                Ok(p) => p,
                Err(e) => return error!(concat!("declare ", $label, " publisher: {}"), e),
            };
            let publish_failures = LatchedLog::warn(concat!($label, " publish"));
            let foreign_frames = LatchedLog::warn(concat!("relaying ", $label));
            let mut first = true;
            receive(
                concat!("simulation ", $label),
                token.cancelled(),
                async move || sub.next().await,
                async move |(_, msg)| {
                    if let Err(mismatch) = check_relayed_frame(&msg.header.frame, &camera) {
                        foreign_frames.failure(mismatch);
                        return ControlFlow::Continue(());
                    }
                    foreign_frames.success();
                    let header = $emit::MessageHeader {
                        timestamp: msg.header.timestamp,
                        frame: msg.header.frame,
                        capture_index: msg.header.capture_index,
                        align_mode: msg.header.align_mode,
                    };
                    let result = match $emit::build_message(
                        header,
                        msg.encoding,
                        msg.width,
                        msg.height,
                        msg.data,
                    ) {
                        Ok(payload) => publisher.publish(payload).await.map_err(|e| e.to_string()),
                        Err(e) => Err(e.to_string()),
                    };
                    match result {
                        Ok(()) => {
                            publish_failures.success();
                            if first {
                                first = false;
                                info!(concat!(
                                    "first ",
                                    $label,
                                    " frame relayed from the simulation"
                                ));
                            }
                        }
                        Err(e) => publish_failures.failure(e),
                    }
                    ControlFlow::Continue(())
                },
            )
            .await;
        }
    };
}

relay_stream!(relay_video, simulation_video, camera_video, "video_stream");
relay_stream!(relay_depth, simulation_depth, camera_depth, "depth_stream");

/// Track the simulation's latest stream description for the info services.
async fn track_stream_info(
    runner: Arc<NodeRunner>,
    description: SharedDescription,
    token: CancellationToken,
) {
    let mut sub = match stream_info::subscribe(&runner).await {
        Ok(s) => s,
        Err(e) => return error!("simulation stream_info subscribe: {e}"),
    };
    let invalid_stream_infos = ReportOnce::default();
    receive(
        "simulation stream_info",
        token.cancelled(),
        async move || sub.next().await,
        async move |(_, msg)| {
            keep_stream_info(&description, &invalid_stream_infos, msg);
            ControlFlow::Continue(())
        },
    )
    .await;
}

/// Keeps `msg` as the simulation's latest stream description. A description
/// with an invalid depth unit is ignored whole; the first of a run of them
/// is logged.
fn keep_stream_info(
    description: &SharedDescription,
    invalid_stream_infos: &ReportOnce,
    msg: stream_info::Message,
) {
    if !depth_unit_is_valid(msg.depth_unit) {
        if invalid_stream_infos.first_of_run() {
            warn!(
                "ignoring stream_info with invalid depth_unit {}, suppressing repeats",
                msg.depth_unit
            );
        }
        return;
    }
    invalid_stream_infos.clear();
    *lock_ignoring_poison(description) = StreamDescription {
        width: msg.width,
        height: msg.height,
        frames_per_second: msg.frames_per_second,
        encoding: msg.encoding,
        depth_width: msg.depth_width,
        depth_height: msg.depth_height,
        depth_encoding: msg.depth_encoding,
        depth_unit: msg.depth_unit,
    };
}

/// Track the simulation's latest camera geometry of `camera` for the geometry
/// services.
async fn track_geometry(
    runner: Arc<NodeRunner>,
    geometry: SharedGeometry,
    camera: MountedSensor,
    token: CancellationToken,
) {
    let mut sub = match simulation_geometry::subscribe(&runner).await {
        Ok(s) => s,
        Err(e) => return error!("simulation geometry subscribe: {e}"),
    };
    let unusable_geometries = ReportOnce::default();
    receive(
        "simulation geometry",
        token.cancelled(),
        async move || sub.next().await,
        async move |(_, msg)| {
            keep_geometry(&geometry, &unusable_geometries, &camera, msg);
            ControlFlow::Continue(())
        },
    )
    .await;
}

/// Keeps `msg` as the simulation's latest geometry of `camera`. A geometry
/// with an unusable part, or whose depth_to_color is in another frame than
/// the camera's, is ignored whole; the first of a run of them is logged.
fn keep_geometry(
    geometry: &SharedGeometry,
    unusable_geometries: &ReportOnce,
    camera: &MountedSensor,
    msg: simulation_geometry::Message,
) {
    if let Some(part) = unusable_part(&msg) {
        if unusable_geometries.first_of_run() {
            warn!("ignoring geometry with an unusable {part}, suppressing repeats");
        }
        return;
    }
    if let Err(mismatch) = check_relayed_frame(&msg.depth_to_color.frame, camera) {
        if unusable_geometries.first_of_run() {
            warn!("ignoring geometry, suppressing repeats: its depth_to_color: {mismatch}");
        }
        return;
    }
    unusable_geometries.clear();
    *lock_ignoring_poison(geometry) = Some(msg);
}

/// Serve `$service` with `$respond`, which maps the request to the response
/// or the failure of an error reply, until the node stops.
macro_rules! spawn_service {
    ($runner:expr, $service:ident, $respond:expr) => {{
        let runner = $runner.clone();
        let respond = $respond;
        tokio::spawn(async move {
            serving::serve(
                stringify!($service),
                runner.cancellation_token().cancelled(),
                || $service::handle_requests(&runner, &respond),
            )
            .await
        });
    }};
}

/// Answer one service from what the simulation last said in `$said`:
/// a stream-info service from the shared stream description, a geometry
/// service from the shared geometry. `$respond` gives the response, or the
/// failure of an error reply.
macro_rules! spawn_info_service {
    ($runner:expr, $said:expr, $service:ident, $respond:expr) => {{
        let said = $said.clone();
        spawn_service!($runner, $service, move |_request| {
            let latest = lock_ignoring_poison(&said).clone();
            $respond(latest)
        })
    }};
}

/// Answer one geometry service with `$answer` from the simulation's latest
/// geometry. A camera that has not heard from its simulation yet gives an
/// error reply of the kind `precondition_failed`.
macro_rules! spawn_geometry_service {
    ($runner:expr, $geometry:expr, $service:ident, $answer:expr) => {
        spawn_info_service!($runner, $geometry, $service, |geometry: Option<_>| {
            geometry.map($answer).ok_or_else(|| {
                $service::Failure::new(
                    $service::FailureKind::PreconditionFailed,
                    NO_GEOMETRY_MESSAGE,
                )
            })
        })
    };
}

/// The node's entry point, which the binary and the test harness boot. It
/// reads the camera it relays first, and relays and serves nothing before: a
/// relay whose simulation link names no camera, or a camera that sensor_mounts
/// does not list, fails its start.
pub async fn setup(_params: Parameters, node_runner: Arc<NodeRunner>) -> Result<()> {
    let token = node_runner.cancellation_token().clone();
    let description: SharedDescription = Arc::new(Mutex::new(StreamDescription::default()));
    let geometry: SharedGeometry = Arc::new(Mutex::new(None));
    let simulated = linked_sensor!(CAMERA, simulation_video::bound_producer(&node_runner))
        .map_err(|refusal| peppygen::Error::Node(refusal.into()))?;
    let asker = node_runner.clone();
    let mounts = describe_sensors::bound_producer(&node_runner).clone();
    let Some(camera) = read_linked_sensor(
        CAMERA,
        &simulated.name,
        async move || {
            describe_sensors::poll(&asker, &mounts, DESCRIBE_SENSORS_TIMEOUT)
                .await
                .map(|answer| DescribedSensors {
                    sensor_names: answer.data.sensor_names,
                    sensor_kinds: answer.data.sensor_kinds,
                    sensor_frames: answer.data.sensor_frames,
                    carried_by: answer.data.carried_by,
                })
        },
        node_runner.cancellation_token().cancelled(),
    )
    .await
    .map_err(|refusal| peppygen::Error::Node(refusal.into()))?
    else {
        info!("stopped before sensor_mounts answered");
        return Ok(());
    };
    info!(
        "this relay is camera '{}', whose pictures name frame '{}'",
        camera.name, camera.frame
    );
    let route = Arc::new(ControlRoute::new(node_runner.clone(), simulated));
    if describe_camera::bound_producer(&node_runner).is_some() {
        info!("camera response model linked: colour controls forward to the simulation");
    } else {
        info!("no camera response model linked: every colour control gets an error reply");
    }

    spawn_info_service!(
        node_runner,
        description,
        video_stream_info,
        |d: StreamDescription| {
            Ok(video_stream_info::Response::new(
                d.width,
                d.height,
                d.frames_per_second,
                d.encoding,
            ))
        }
    );
    spawn_info_service!(
        node_runner,
        description,
        depth_stream_info,
        |d: StreamDescription| {
            Ok(depth_stream_info::Response::new(
                d.depth_width,
                d.depth_height,
                d.frames_per_second,
                d.depth_encoding,
                d.depth_unit,
            ))
        }
    );
    spawn_geometry_service!(
        node_runner,
        geometry,
        get_color_intrinsics,
        color_intrinsics
    );
    spawn_geometry_service!(
        node_runner,
        geometry,
        get_depth_intrinsics,
        depth_intrinsics
    );
    spawn_geometry_service!(
        node_runner,
        geometry,
        get_depth_to_color_extrinsics,
        depth_to_color_extrinsics
    );
    spawn_forwarding_control!(
        spawn_service,
        route,
        set_color_exposure => set_camera_exposure,
        [mode, value],
        current_value
    );
    spawn_forwarding_control!(
        spawn_service,
        route,
        set_color_white_balance => set_camera_white_balance,
        [mode, temperature],
        current_temperature
    );
    spawn_forwarding_control!(
        spawn_service,
        route,
        set_color_gain => set_camera_gain,
        [value],
        current_value
    );
    spawn_forwarding_control!(
        spawn_service,
        route,
        set_color_brightness => set_camera_brightness,
        [value],
        current_value
    );
    spawn_forwarding_control!(
        spawn_service,
        route,
        set_color_contrast => set_camera_contrast,
        [value],
        current_value
    );
    // The profile is the simulation's description of the device this camera
    // stands for, and the reset puts every control back to its defaults:
    // both live with the response model, so both forward to it.
    spawn_forwarding_control!(
        spawn_service,
        route,
        get_camera_profile => describe_camera,
        [],
        profile_json
    );
    spawn_forwarding_control!(spawn_service, route, reset_camera => control_reset_camera, []);

    let video = tokio::spawn(relay_video(
        node_runner.clone(),
        camera.clone(),
        token.clone(),
    ));
    let depth = tokio::spawn(relay_depth(
        node_runner.clone(),
        camera.clone(),
        token.clone(),
    ));
    let info = tokio::spawn(track_stream_info(
        node_runner.clone(),
        description,
        token.clone(),
    ));
    let geometry = tokio::spawn(track_geometry(
        node_runner.clone(),
        geometry,
        camera,
        token.clone(),
    ));
    // A dead relay leg would hold its direction silently while the node
    // reports healthy; flag it and cancel, so the process exits with a
    // failure the stack shows instead of a clean finish.
    tokio::spawn(async move {
        tokio::select! {
            _ = video => {}
            _ = depth => {}
            _ = info => {}
            _ = geometry => {}
        }
        if !token.is_cancelled() {
            LEG_DIED.store(true, Ordering::SeqCst);
            token.cancel();
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The frame sensor_mounts gives the chest camera.
    const CAMERA_FRAME: &str = "chest_color_optical_frame";

    /// The chest camera as the engines publish it: 1280x720 colour, 640x360
    /// depth from the same 52 degree view, aligned.
    fn chest_geometry() -> simulation_geometry::Message {
        simulation_geometry::Message {
            width: 1280,
            height: 720,
            fx: 738.1094,
            fy: 738.1094,
            cx: 639.5,
            cy: 359.5,
            distortion_model: "none".to_string(),
            distortion: Vec::new(),
            depth_width: 640,
            depth_height: 360,
            depth_fx: 369.0547,
            depth_fy: 369.0547,
            depth_cx: 319.5,
            depth_cy: 179.5,
            depth_distortion_model: "none".to_string(),
            depth_distortion: Vec::new(),
            depth_model: "z".to_string(),
            min_depth_m: 0.1,
            max_depth_m: 10.0,
            align_mode: "depth_to_color".to_string(),
            depth_to_color: simulation_geometry::MessageDepthToColor {
                frame: CAMERA_FRAME.to_string(),
                position: [0.0, 0.0, 0.0],
                orientation: [0.0, 0.0, 0.0, 1.0],
            },
        }
    }

    #[test]
    fn a_geometry_is_unusable_by_its_first_bad_part() {
        assert_eq!(unusable_part(&chest_geometry()), None);
        assert_eq!(
            unusable_part(&simulation_geometry::Message {
                fx: 0.0,
                ..chest_geometry()
            }),
            Some("colour pinhole model")
        );
        assert_eq!(
            unusable_part(&simulation_geometry::Message {
                depth_width: 0,
                ..chest_geometry()
            }),
            Some("depth pinhole model")
        );
        assert_eq!(
            unusable_part(&simulation_geometry::Message {
                max_depth_m: 0.05,
                ..chest_geometry()
            }),
            Some("depth range")
        );
        assert_eq!(
            unusable_part(&simulation_geometry::Message {
                depth_to_color: simulation_geometry::MessageDepthToColor {
                    orientation: [0.0; 4],
                    ..chest_geometry().depth_to_color
                },
                ..chest_geometry()
            }),
            Some("depth-to-colour pose")
        );
    }

    #[test]
    fn each_geometry_answer_reads_its_own_stream() {
        // The depth grid is not the colour grid: an answer that read the
        // colour numbers for depth would place every point at twice its
        // distance from the optical axis.
        let color = color_intrinsics(chest_geometry());
        assert_eq!((color.width, color.height), (1280, 720));
        assert_eq!((color.fx, color.cx, color.cy), (738.1094, 639.5, 359.5));

        let depth = depth_intrinsics(chest_geometry());
        assert_eq!((depth.width, depth.height), (640, 360));
        assert_eq!((depth.fx, depth.cx, depth.cy), (369.0547, 319.5, 179.5));
        assert_eq!(depth.depth_model, "z");
        assert_eq!((depth.min_depth_m, depth.max_depth_m), (0.1, 10.0));

        // The two depth answers name the same alignment, and the pose is the
        // one the simulation gives, in its frame.
        let given = chest_geometry().depth_to_color;
        let pose = depth_to_color_extrinsics(chest_geometry());
        assert_eq!(pose.align_mode, depth.align_mode);
        assert_eq!(
            (
                pose.depth_to_color.frame,
                pose.depth_to_color.position,
                pose.depth_to_color.orientation,
            ),
            (given.frame, given.position, given.orientation)
        );
    }

    #[test]
    fn a_received_stream_description_is_kept() {
        let description = SharedDescription::default();
        keep_stream_info(
            &description,
            &ReportOnce::default(),
            stream_info::Message {
                width: 1280,
                height: 720,
                frames_per_second: 30,
                encoding: "rgb8".to_owned(),
                depth_width: 640,
                depth_height: 360,
                depth_encoding: "16UC1".to_owned(),
                depth_unit: 0.001,
            },
        );
        assert_eq!(lock_ignoring_poison(&description).width, 1280);
    }

    /// The chest camera as sensor_mounts places it.
    fn chest() -> MountedSensor {
        MountedSensor {
            class: CAMERA,
            name: "chest".to_owned(),
            frame: frame_tree::FrameName::parse(CAMERA_FRAME).expect("a frame name"),
        }
    }

    #[test]
    fn a_received_geometry_is_kept() {
        let geometry = SharedGeometry::default();
        keep_geometry(
            &geometry,
            &ReportOnce::default(),
            &chest(),
            chest_geometry(),
        );
        assert!(lock_ignoring_poison(&geometry).is_some());
    }

    #[test]
    fn a_geometry_whose_depth_to_color_is_in_another_frame_is_ignored() {
        let geometry = SharedGeometry::default();
        let foreign = simulation_geometry::Message {
            depth_to_color: simulation_geometry::MessageDepthToColor {
                frame: "world".to_string(),
                ..chest_geometry().depth_to_color
            },
            ..chest_geometry()
        };
        keep_geometry(&geometry, &ReportOnce::default(), &chest(), foreign);
        assert!(lock_ignoring_poison(&geometry).is_none());
    }
}
