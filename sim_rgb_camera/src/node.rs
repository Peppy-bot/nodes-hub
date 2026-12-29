//! The relay loops and their assembly: pictures forward to the contract
//! surface, each in the camera's frame that sensor_mounts gives, the
//! stream descriptions feed the info service, the camera geometry feeds
//! get_color_intrinsics, the camera controls and the profile forward to the
//! simulation's camera response model under the names of the camera and its
//! robot, which the simulation link gives, and `setup` wires them together.

use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use camera_core::geometry::{NO_DEPTH_STREAM_MESSAGE, pinhole_is_valid};
use camera_core::relay::{ControlRoute, NO_GEOMETRY_MESSAGE};
use camera_core::sensor_mounts::{
    CAMERA, DESCRIBE_SENSORS_TIMEOUT, DescribedSensors, MountedSensor, check_relayed_frame,
    read_linked_sensor,
};
use camera_core::{linked_sensor, spawn_forwarding_control};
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
    geometry as simulation_geometry, stream_info, video_stream as simulation_video,
};
use peppygen::emitted_topics::camera::video_stream as camera_video;
use peppygen::exposed_services::camera::{
    set_brightness, set_contrast, set_exposure, set_gain, set_white_balance, video_stream_info,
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
}

type SharedDescription = Arc<Mutex<StreamDescription>>;

/// The simulation's latest camera geometry, kept as it came; none until the
/// first one arrives.
type SharedGeometry = Arc<Mutex<Option<simulation_geometry::Message>>>;

/// Forward the simulation's pictures to the contract video_stream, each in the
/// frame the simulation names, which is `camera`'s frame; a picture in another
/// frame is dropped, and the first of a run of them logged.
async fn relay_frames(runner: Arc<NodeRunner>, camera: MountedSensor, token: CancellationToken) {
    let mut sub = match simulation_video::subscribe(&runner).await {
        Ok(s) => s,
        Err(e) => return error!("simulation video_stream subscribe: {e}"),
    };
    let publisher = match camera_video::declare_publisher(&runner).await {
        Ok(p) => p,
        Err(e) => return error!("declare video_stream publisher: {e}"),
    };
    let publish_failures = LatchedLog::warn("video_stream publish");
    let foreign_frames = LatchedLog::warn("relaying video_stream");
    let mut first = true;
    receive(
        "simulation video_stream",
        token.cancelled(),
        async move || sub.next().await,
        async move |(_, msg)| {
            if let Err(mismatch) = check_relayed_frame(&msg.header.frame, &camera) {
                foreign_frames.failure(mismatch);
                return ControlFlow::Continue(());
            }
            foreign_frames.success();
            let header = camera_video::MessageHeader {
                timestamp: msg.header.timestamp,
                frame: msg.header.frame,
                capture_index: msg.header.capture_index,
            };
            let result = match camera_video::build_message(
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
                        info!("first frame relayed from the simulation");
                    }
                }
                Err(e) => publish_failures.failure(e),
            }
            ControlFlow::Continue(())
        },
    )
    .await;
}

/// get_color_intrinsics: the stream's pinhole model as the simulation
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

/// get_depth_intrinsics on a colour camera: an error reply of the kind
/// `rejected`, whatever the simulation has said, since there is no depth
/// stream to describe.
fn depth_intrinsics()
-> std::result::Result<get_depth_intrinsics::Response, get_depth_intrinsics::Failure> {
    Err(get_depth_intrinsics::Failure::new(
        get_depth_intrinsics::FailureKind::Rejected,
        NO_DEPTH_STREAM_MESSAGE,
    ))
}

/// get_depth_to_color_extrinsics on a colour camera: an error reply of the
/// kind `rejected`, since with no depth stream there is nothing to place
/// against the colour one.
fn depth_to_color_extrinsics() -> std::result::Result<
    get_depth_to_color_extrinsics::Response,
    get_depth_to_color_extrinsics::Failure,
> {
    Err(get_depth_to_color_extrinsics::Failure::new(
        get_depth_to_color_extrinsics::FailureKind::Rejected,
        NO_DEPTH_STREAM_MESSAGE,
    ))
}

/// Track the simulation's latest stream description for the info service.
async fn track_stream_info(
    runner: Arc<NodeRunner>,
    description: SharedDescription,
    token: CancellationToken,
) {
    let mut sub = match stream_info::subscribe(&runner).await {
        Ok(s) => s,
        Err(e) => return error!("simulation stream_info subscribe: {e}"),
    };
    receive(
        "simulation stream_info",
        token.cancelled(),
        async move || sub.next().await,
        async move |(_, msg)| {
            keep_stream_info(&description, msg);
            ControlFlow::Continue(())
        },
    )
    .await;
}

/// Keeps `msg` as the simulation's latest stream description.
fn keep_stream_info(description: &SharedDescription, msg: stream_info::Message) {
    *lock_ignoring_poison(description) = StreamDescription {
        width: msg.width,
        height: msg.height,
        frames_per_second: msg.frames_per_second,
        encoding: msg.encoding,
    };
}

/// Track the simulation's latest camera geometry for get_color_intrinsics.
async fn track_geometry(
    runner: Arc<NodeRunner>,
    geometry: SharedGeometry,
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
            keep_geometry(&geometry, &unusable_geometries, msg);
            ControlFlow::Continue(())
        },
    )
    .await;
}

/// Keeps `msg` as the simulation's latest camera geometry. A consumer turns
/// a pixel into a ray with these numbers, so a model it cannot divide by is
/// ignored whole; the first of a run of such models is logged.
fn keep_geometry(
    geometry: &SharedGeometry,
    unusable_geometries: &ReportOnce,
    msg: simulation_geometry::Message,
) {
    if !pinhole_is_valid(msg.width, msg.height, msg.fx, msg.fy, msg.cx, msg.cy) {
        if unusable_geometries.first_of_run() {
            warn!("ignoring geometry with an unusable pinhole model, suppressing repeats");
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
/// the stream-info service from the shared stream description, a geometry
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
        info!("camera response model linked: controls forward to the simulation");
    } else {
        info!("no camera response model linked: every control gets an error reply");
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
    spawn_geometry_service!(
        node_runner,
        geometry,
        get_color_intrinsics,
        color_intrinsics
    );
    spawn_service!(node_runner, get_depth_intrinsics, |_request| {
        depth_intrinsics()
    });
    spawn_service!(node_runner, get_depth_to_color_extrinsics, |_request| {
        depth_to_color_extrinsics()
    });
    spawn_forwarding_control!(
        spawn_service,
        route,
        set_exposure => set_camera_exposure,
        [mode, value],
        current_value
    );
    spawn_forwarding_control!(
        spawn_service,
        route,
        set_white_balance => set_camera_white_balance,
        [mode, temperature],
        current_temperature
    );
    spawn_forwarding_control!(
        spawn_service,
        route,
        set_gain => set_camera_gain,
        [value],
        current_value
    );
    spawn_forwarding_control!(
        spawn_service,
        route,
        set_brightness => set_camera_brightness,
        [value],
        current_value
    );
    spawn_forwarding_control!(
        spawn_service,
        route,
        set_contrast => set_camera_contrast,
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

    let frames = tokio::spawn(relay_frames(node_runner.clone(), camera, token.clone()));
    let info = tokio::spawn(track_stream_info(
        node_runner.clone(),
        description,
        token.clone(),
    ));
    let geometry = tokio::spawn(track_geometry(node_runner.clone(), geometry, token.clone()));
    // A dead relay leg would hold its direction silently while the node
    // reports healthy; flag it and cancel, so the process exits with a
    // failure the stack shows instead of a clean finish.
    tokio::spawn(async move {
        tokio::select! {
            _ = frames => {}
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

    /// A wrist camera as the engines publish it: 960x600 from a 66 degree
    /// view.
    fn wrist_geometry() -> simulation_geometry::Message {
        simulation_geometry::Message {
            width: 960,
            height: 600,
            fx: 461.9595,
            fy: 461.9595,
            cx: 479.5,
            cy: 299.5,
            distortion_model: "none".to_string(),
            distortion: Vec::new(),
        }
    }

    #[test]
    fn color_intrinsics_answer_the_simulations_pinhole_model() {
        let answered = color_intrinsics(wrist_geometry());
        assert_eq!((answered.width, answered.height), (960, 600));
        assert_eq!(
            (answered.fx, answered.cx, answered.cy),
            (461.9595, 479.5, 299.5)
        );
        assert_eq!(answered.distortion_model, "none");
    }

    #[test]
    fn the_depth_answers_refuse_for_want_of_a_depth_stream() {
        assert_eq!(
            depth_intrinsics().unwrap_err(),
            get_depth_intrinsics::Failure::new(
                get_depth_intrinsics::FailureKind::Rejected,
                NO_DEPTH_STREAM_MESSAGE
            )
        );
        assert_eq!(
            depth_to_color_extrinsics().unwrap_err(),
            get_depth_to_color_extrinsics::Failure::new(
                get_depth_to_color_extrinsics::FailureKind::Rejected,
                NO_DEPTH_STREAM_MESSAGE
            )
        );
    }

    #[test]
    fn a_received_stream_description_is_kept() {
        let description = SharedDescription::default();
        keep_stream_info(
            &description,
            stream_info::Message {
                width: 960,
                height: 600,
                frames_per_second: 30,
                encoding: "rgb8".to_owned(),
            },
        );
        assert_eq!(lock_ignoring_poison(&description).width, 960);
    }

    #[test]
    fn a_received_geometry_is_kept() {
        let geometry = SharedGeometry::default();
        keep_geometry(&geometry, &ReportOnce::default(), wrist_geometry());
        assert!(lock_ignoring_poison(&geometry).is_some());
    }
}
