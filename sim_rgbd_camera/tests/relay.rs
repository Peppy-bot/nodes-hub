//! Integration tests over the generated harness: the node in-process, the
//! simulation played by the generated contract mock over the real wire,
//! the camera response model played by the generated control mock, and the
//! contract surface observed the way a consumer sees it.

use std::sync::{Mutex, Once, PoisonError};
use std::time::{Duration, SystemTime};

use frame_tree::arithmetic;

use peppygen::consumed_topics::simulation::{
    depth_stream::MessageHeader as DepthHeader, geometry::MessageDepthToColor as DepthToColor,
    video_stream::MessageHeader as ColorHeader,
};
use peppygen::fixtures::exposed_services::camera::{
    depth_stream_info, set_color_brightness, set_color_contrast, set_color_exposure,
    set_color_gain, set_color_white_balance, video_stream_info,
};
use peppygen::fixtures::exposed_services::geometry::{
    get_color_intrinsics, get_depth_intrinsics, get_depth_to_color_extrinsics,
};
use peppygen::fixtures::exposed_services::profile::{get_camera_profile, reset_camera};
use peppygen::fixtures::harness::{Config, Harness, Mocks};
use peppygen::mock::deps::control as control_mock;
use peppygen::mock::deps::sensor_mounts::describe_sensors;
use peppygen::mock::deps::simulation::{
    depth_stream as simulation_depth, geometry as simulation_geometry,
    stream_info as simulation_info, video_stream as simulation_video,
};

/// Bounds every poll and every wait for a relayed frame. Generous: the
/// assertions are about what arrives, never about how fast.
const TIMEOUT: Duration = Duration::from_secs(10);

/// The camera the tests link the relay to, by its name on its robot, and the
/// endpoint that the simulation offers it at for the robot `alpha`.
const CAMERA: &str = "chest";
const ROBOT_CAMERA: &str = "alpha.chest";

/// A link of the relay to the camera that the simulation offers at `endpoint`.
fn link_to(endpoint: &str) -> String {
    format!("simulation_inst/rgbd_cameras/{endpoint}")
}

/// The frame sensor_mounts gives the camera [`CAMERA`].
const CAMERA_FRAME: &str = "chest_color_optical_frame";

/// A frame that is not the camera's, which a simulation that renders another
/// camera, or another robot, names.
const OTHER_FRAME: &str = "wrist_left_color_optical_frame";

/// The message of the error reply the node gives on every control while the
/// control slot is vacant, verbatim: a caller reads it to learn there is no
/// model to adjust.
const NO_RESPONSE_MODEL_MESSAGE: &str =
    "no camera response model is linked: nothing to adjust, describe or reset";

/// The profile the control mock describes the camera with; opaque to the
/// relay, which must hand it over untouched.
const PROFILE_JSON: &str =
    r#"{"device":"sim","label":"Sim RGB-D camera","encoding":"rgb8","controls":{}}"#;

/// The simulation renders one camera, so color and depth are aligned by
/// construction and say so.
const ALIGN_MODE: &str = "depth_to_color";

/// Metres per depth LSB on the wire, the value the simulation publishes and the
/// depth info service must hand back unrounded.
const DEPTH_UNIT: f32 = 0.001;

/// Colour width carried only by the descriptions a test expects to be
/// rejected, so adopting one is visible on a second field.
const REJECTED_WIDTH: u32 = 999;

/// The message of the error reply every geometry service gives before the
/// simulation's first geometry, verbatim: a consumer reads it to learn it is
/// early, not broken.
const NO_GEOMETRY_MESSAGE: &str = "no camera geometry received from the simulation yet";

/// How long to let rejected descriptions settle before reading the served one
/// back. The harness wire delivers in-process, so this is a wide margin over
/// the delivery it waits out, not a guess at it.
const REJECTION_SETTLE: Duration = Duration::from_millis(500);

fn description(depth_unit: f32) -> simulation_info::Message {
    simulation_info::Message {
        width: 1280,
        height: 720,
        frames_per_second: 15,
        encoding: "rgb8".to_string(),
        depth_width: 640,
        depth_height: 360,
        depth_encoding: "z16".to_string(),
        depth_unit,
    }
}

/// The chest camera as the engines publish it: 1280x720 colour and 640x360
/// depth from one 52 degree view, so the depth model is half the colour one
/// and the two streams are aligned.
fn geometry() -> simulation_geometry::Message {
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
        align_mode: ALIGN_MODE.to_string(),
        depth_to_color: DepthToColor {
            frame: CAMERA_FRAME.to_string(),
            position: [0.0, 0.0, 0.0],
            orientation: [0.0, 0.0, 0.0, 1.0],
        },
    }
}

/// [`geometry`] with the depth-to-colour pose turned to `orientation`.
fn geometry_turned(orientation: [f64; 4]) -> simulation_geometry::Message {
    simulation_geometry::Message {
        depth_to_color: DepthToColor {
            orientation,
            ..geometry().depth_to_color
        },
        ..geometry()
    }
}

/// Every line logged in this test binary, as an operator reads it.
static LOGGED: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// One logged line on its way to [`LOGGED`]: the formatter writes an event whole, then
/// drops the line.
#[derive(Default)]
struct Line(Vec<u8>);

impl std::io::Write for Line {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Drop for Line {
    fn drop(&mut self) {
        let line = String::from_utf8_lossy(&self.0).trim_end().to_owned();
        LOGGED
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(line);
    }
}

/// Captures every line logged in this test binary from now on. Each test calls this
/// before it starts the relay, so no relay logs before the capture holds.
fn capture_logs() {
    static CAPTURING: Once = Once::new();
    CAPTURING.call_once(|| {
        tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(Line::default)
            .init();
    });
}

/// How many lines logged so far hold `text`.
fn lines_holding(text: &str) -> usize {
    LOGGED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .iter()
        .filter(|line| line.contains(text))
        .count()
}

/// Waits until the node's setup has returned.
async fn setup_returned(harness: &Harness) {
    let deadline = tokio::time::Instant::now() + TIMEOUT;
    while !harness.setup_finished() {
        assert!(
            tokio::time::Instant::now() < deadline,
            "the setup never returned"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// The answer of sensor_mounts for a robot with a chest camera and a camera
/// on its left wrist.
fn described_sensors() -> describe_sensors::ResponseData {
    let strings = |values: &[&str]| values.iter().map(|value| (*value).to_owned()).collect();
    describe_sensors::ResponseData {
        robot_frame: "base_link".to_owned(),
        sensor_names: strings(&[CAMERA, "wrist_left"]),
        sensor_kinds: strings(&["rgbd_camera", "rgb_camera"]),
        sensor_frames: strings(&[CAMERA_FRAME, "wrist_left_color_optical_frame"]),
        carried_by: strings(&["", "left_arm"]),
    }
}

/// Answers the relay's ask of describe_sensors with `answer`.
async fn answer_describe_sensors(
    mocks: &Mocks,
    answer: describe_sensors::ResponseData,
) -> peppygen::Result<()> {
    mocks
        .deps
        .sensor_mounts
        .describe_sensors
        .next_request(TIMEOUT)
        .await?
        .respond(answer)
        .await
}

/// A boot of the relay as the camera [`CAMERA`] on the robot
/// [`described_sensors`] describes, its ask of sensor_mounts answered;
/// `config` gives the rest of the boot.
async fn mounted(config: Config) -> peppygen::Result<(Harness, Mocks)> {
    capture_logs();
    let config = Config {
        simulation_target: config
            .simulation_target
            .or_else(|| Some(link_to(ROBOT_CAMERA))),
        ..config
    };
    let (harness, mocks) = Harness::start_with(config, sim_rgbd_camera::setup).await?;
    answer_describe_sensors(&mocks, described_sensors()).await?;
    Ok((harness, mocks))
}

/// Polls `service` until `ready` accepts the response, so a test never assumes
/// one round trip ordered the info leg against the service leg. The error
/// reply of a geometry service that has no geometry yet is polled again.
macro_rules! poll_until {
    ($service:ident, $harness:expr, $ready:expr) => {{
        let deadline = tokio::time::Instant::now() + TIMEOUT;
        loop {
            match $service::poll($harness, TIMEOUT).await {
                Ok(response) if $ready(&response) => break response,
                Ok(_) => {}
                Err(error) => {
                    let early = $service::Failure::of(&error)
                        .is_some_and(|failure| failure.message == NO_GEOMETRY_MESSAGE);
                    if !early {
                        return Err(error);
                    }
                }
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                concat!(
                    stringify!($service),
                    " never reflected the simulation's description"
                )
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }};
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn relays_both_streams_verbatim_at_any_timestamp() -> peppygen::Result<()> {
    let (mut harness, mocks) = mounted(Config::default()).await?;

    // A picture stamped at the epoch is a picture taken at that time, which
    // the relay passes on like any other. Each leg publishes it first through
    // the same mock publisher, so it is the first picture to surface.
    let timestamp = SystemTime::UNIX_EPOCH + Duration::from_secs(1_780_000_000);
    let color = |timestamp, capture_index, fill| simulation_video::Message {
        header: ColorHeader {
            timestamp,
            frame: CAMERA_FRAME.to_string(),
            capture_index,
            align_mode: ALIGN_MODE.to_string(),
        },
        encoding: "rgb8".to_string(),
        width: 4,
        height: 2,
        data: vec![fill; 4 * 2 * 3],
    };
    // Depth carries the same capture_index as the color picture it was
    // captured with, which is what lets a consumer pair them.
    let depth = |timestamp, capture_index, data| simulation_depth::Message {
        header: DepthHeader {
            timestamp,
            frame: CAMERA_FRAME.to_string(),
            capture_index,
            align_mode: ALIGN_MODE.to_string(),
        },
        encoding: "z16".to_string(),
        width: 2,
        height: 2,
        data,
    };
    let colors = [
        color(SystemTime::UNIX_EPOCH, 7, 0x11),
        color(timestamp, 42, 0xA5),
    ];
    let depths = [
        depth(SystemTime::UNIX_EPOCH, 7, vec![0x00; 2 * 2 * 2]),
        depth(
            timestamp,
            42,
            vec![0x34, 0x12, 0x78, 0x56, 0xBC, 0x9A, 0xF0, 0xDE],
        ),
    ];
    for sent in &colors {
        mocks.deps.simulation.video_stream.publish(sent).await?;
    }
    for sent in &depths {
        mocks.deps.simulation.depth_stream.publish(sent).await?;
    }

    for sent in &colors {
        let relayed = tokio::time::timeout(TIMEOUT, harness.emitted.camera_video_stream.next())
            .await
            .expect("no color frame reached the contract surface")?
            .expect("video_stream subscription should be open");
        assert_eq!(relayed.header.timestamp, sent.header.timestamp);
        assert_eq!(relayed.header.frame, CAMERA_FRAME);
        assert_eq!(relayed.header.capture_index, sent.header.capture_index);
        assert_eq!(relayed.header.align_mode, ALIGN_MODE);
        assert_eq!(relayed.encoding, sent.encoding);
        assert_eq!(relayed.width, sent.width);
        assert_eq!(relayed.height, sent.height);
        assert_eq!(relayed.data, sent.data);
    }

    for sent in &depths {
        let relayed = tokio::time::timeout(TIMEOUT, harness.emitted.camera_depth_stream.next())
            .await
            .expect("no depth frame reached the contract surface")?
            .expect("depth_stream subscription should be open");
        assert_eq!(relayed.header.timestamp, sent.header.timestamp);
        assert_eq!(relayed.header.frame, CAMERA_FRAME);
        assert_eq!(relayed.header.capture_index, sent.header.capture_index);
        assert_eq!(relayed.header.align_mode, ALIGN_MODE);
        assert_eq!(relayed.encoding, sent.encoding);
        assert_eq!(relayed.width, sent.width);
        assert_eq!(relayed.height, sent.height);
        // Byte for byte: the depth wire format is little-endian u16, and a
        // relay that reordered or rescaled would silently change every
        // reading.
        assert_eq!(relayed.data, sent.data);
    }

    // The depth stream's pose against the colour one is in the frame the
    // simulation gives it.
    mocks.deps.simulation.geometry.publish(&geometry()).await?;
    let pose = poll_until!(
        get_depth_to_color_extrinsics,
        &harness,
        |_: &get_depth_to_color_extrinsics::Response| true
    );
    assert_eq!(pose.depth_to_color.frame, CAMERA_FRAME);

    harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_picture_in_another_frame_than_the_cameras_is_dropped_and_the_first_of_a_run_logged()
-> peppygen::Result<()> {
    let (mut harness, mocks) = mounted(Config::default()).await?;
    let depth = |frame: &str, capture_index| simulation_depth::Message {
        header: DepthHeader {
            timestamp: SystemTime::UNIX_EPOCH + Duration::from_secs(1_780_000_000),
            frame: frame.to_string(),
            capture_index,
            align_mode: ALIGN_MODE.to_string(),
        },
        encoding: "z16".to_string(),
        width: 1,
        height: 1,
        data: vec![0x34, 0x12],
    };
    // The publishes share one mock publisher, so their order holds: each relayed
    // picture proves the drops before it. Two runs of pictures in another frame,
    // each ended by a picture in the camera's.
    let published = [
        depth(OTHER_FRAME, 8),
        depth(OTHER_FRAME, 9),
        depth(CAMERA_FRAME, 10),
        depth(OTHER_FRAME, 11),
        depth(CAMERA_FRAME, 12),
    ];
    for picture in &published {
        mocks.deps.simulation.depth_stream.publish(picture).await?;
    }

    for capture_index in [10, 12] {
        let relayed = tokio::time::timeout(TIMEOUT, harness.emitted.camera_depth_stream.next())
            .await
            .expect("no depth frame reached the contract surface")?
            .expect("depth_stream subscription should be open");
        assert_eq!(relayed.header.frame, CAMERA_FRAME);
        assert_eq!(relayed.header.capture_index, capture_index);
    }
    // The relay logs a dropped picture before it relays the next one, so both runs
    // are logged by now: one line each, with both frames and what to fix.
    let dropped = format!(
        "relaying depth_stream failing, suppressing repeats: the simulation names the frame \
         {OTHER_FRAME:?} where sensor_mounts gives camera {CAMERA:?} the frame \
         {CAMERA_FRAME:?}, so the relay drops it: link its simulation and its sensor_mounts to \
         the same robot"
    );
    assert_eq!(lines_holding(&dropped), 2);

    harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_camera_sensor_mounts_does_not_list_fails_its_start() -> peppygen::Result<()> {
    let config = Config {
        simulation_target: Some(link_to("alpha.head")),
        ..Config::default()
    };
    capture_logs();
    let (harness, mocks) = Harness::start_with(config, sim_rgbd_camera::setup).await?;
    answer_describe_sensors(&mocks, described_sensors()).await?;

    setup_returned(&harness).await;
    let refusal = harness
        .shutdown()
        .await
        .expect_err("the start fails")
        .to_string();
    assert!(
        refusal.contains(
            "sensor_mounts' describe_sensors names no sensor \"head\" (its sensor_names: chest, \
             wrist_left): link the relay to a camera of one of those names, or bind its \
             sensor_mounts link to the robot that carries it, whose robot_identity implementer serves \
             sensor_mounts"
        ),
        "{refusal}"
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn both_info_services_answer_from_the_simulation_description() -> peppygen::Result<()> {
    let (harness, mocks) = mounted(Config::default()).await?;

    // Before the simulation describes its stream, depth_unit is zero: a recorder
    // reading it refuses rather than scaling every depth reading by a guess.
    let depth = depth_stream_info::poll(&harness, TIMEOUT).await?;
    assert_eq!(depth.depth_unit, 0.0);
    assert_eq!(depth.width, 0);

    mocks
        .deps
        .simulation
        .stream_info
        .publish(&description(DEPTH_UNIT))
        .await?;

    let color = poll_until!(
        video_stream_info,
        &harness,
        |r: &video_stream_info::Response| r.width != 0
    );
    assert_eq!(color.width, 1280);
    assert_eq!(color.height, 720);
    assert_eq!(color.frames_per_second, 15);
    assert_eq!(color.encoding, "rgb8");

    let depth = poll_until!(
        depth_stream_info,
        &harness,
        |r: &depth_stream_info::Response| r.width != 0
    );
    // The depth service describes the depth stream, not the color one: a relay
    // that answered with the color geometry would have a consumer decode
    // 1280x720 worth of bytes out of a 640x360 frame.
    assert_eq!(depth.width, 640);
    assert_eq!(depth.height, 360);
    assert_eq!(depth.frames_per_second, 15);
    assert_eq!(depth.encoding, "z16");
    assert_eq!(depth.depth_unit, DEPTH_UNIT);

    harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_description_with_an_unusable_depth_unit_is_ignored() -> peppygen::Result<()> {
    let (harness, mocks) = mounted(Config::default()).await?;

    // Establish a usable description first, so a rejection can be told apart
    // from never having had one.
    mocks
        .deps
        .simulation
        .stream_info
        .publish(&description(DEPTH_UNIT))
        .await?;
    let accepted = poll_until!(
        depth_stream_info,
        &harness,
        |r: &depth_stream_info::Response| r.depth_unit != 0.0
    );
    assert_eq!(accepted.depth_unit, DEPTH_UNIT);

    // A depth_unit that is zero, negative or non-finite scales every reading
    // into nonsense. The relay must ignore the whole description rather than
    // adopt it, so each bad one also carries a width the good one does not:
    // adopting it would show up on either field.
    for unusable in [0.0, -0.001, f32::NAN, f32::INFINITY] {
        mocks
            .deps
            .simulation
            .stream_info
            .publish(&simulation_info::Message {
                width: REJECTED_WIDTH,
                depth_unit: unusable,
                ..description(DEPTH_UNIT)
            })
            .await?;
    }

    // These are the last messages on the leg, so nothing later can restore the
    // served description: whatever it holds after the settle is what the
    // rejections left it. The wire delivers in milliseconds in-process, so the
    // window is orders of magnitude longer than the delivery it waits out.
    tokio::time::sleep(REJECTION_SETTLE).await;
    let after = depth_stream_info::poll(&harness, TIMEOUT).await?;
    assert_eq!(
        after.depth_unit, DEPTH_UNIT,
        "an unusable depth_unit was adopted"
    );
    assert_ne!(
        after.width, REJECTED_WIDTH,
        "a description rejected for its depth_unit was adopted anyway"
    );

    // A later good description must still land, which proves the loop stayed
    // alive through the rejections rather than having ended.
    mocks
        .deps
        .simulation
        .stream_info
        .publish(&simulation_info::Message {
            depth_unit: 0.002,
            ..description(DEPTH_UNIT)
        })
        .await?;
    let settled = poll_until!(
        depth_stream_info,
        &harness,
        |r: &depth_stream_info::Response| r.depth_unit == 0.002
    );
    assert_eq!(settled.depth_unit, 0.002);

    harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_control_refuses_without_a_response_model() -> peppygen::Result<()> {
    // A launch on a simulation without a camera response model writes the
    // control slot vacant; the simulation link is bound as ever.
    let (harness, mocks) = mounted(Config {
        control_vacant: true,
        ..Config::default()
    })
    .await?;
    assert!(
        mocks.deps.control.is_none(),
        "a vacant boot must start no control mock"
    );

    // The contract requires these services to exist, and with no model linked
    // there is nothing behind them. An error reply is the honest answer; a
    // response would tell a caller its adjustment took effect. Its kind is
    // the one a model gives for a control it does not model, and its message
    // names the cause verbatim, so a caller can tell it apart from a model
    // that refused a value.
    camera_core_testing::assert_refuses!(
        harness: harness,
        timeout: TIMEOUT,
        message: NO_RESPONSE_MODEL_MESSAGE,
        set_color_exposure => set_color_exposure::RequestData {
            mode: "manual".to_string(),
            value: Some(100),
        },
        set_color_white_balance => set_color_white_balance::RequestData {
            mode: "manual".to_string(),
            temperature: Some(4000),
        },
        set_color_gain => set_color_gain::RequestData { value: 10 },
        set_color_brightness => set_color_brightness::RequestData { value: 10 },
        set_color_contrast => set_color_contrast::RequestData { value: 10 },
    );

    // The profile is the model's description of the device, so without a
    // model there is none, and nothing to reset either.
    let profile = get_camera_profile::poll(&harness, TIMEOUT)
        .await
        .expect_err("no profile without a response model");
    assert_eq!(
        get_camera_profile::Failure::of(&profile),
        Some(get_camera_profile::Failure::new(
            get_camera_profile::FailureKind::Rejected,
            NO_RESPONSE_MODEL_MESSAGE
        ))
    );
    let reset = reset_camera::poll(&harness, TIMEOUT)
        .await
        .expect_err("no reset without a response model");
    assert_eq!(
        reset_camera::Failure::of(&reset),
        Some(reset_camera::Failure::new(
            reset_camera::FailureKind::Rejected,
            NO_RESPONSE_MODEL_MESSAGE
        ))
    );

    harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn every_control_forwards_to_the_response_model_under_the_camera_name() -> peppygen::Result<()>
{
    // The default boot binds the control slot to the mock model, and the
    // relay runs under the camera's name, which is all a request's `camera`
    // comes from: the slot the relay views says nothing of it.
    let (harness, mocks) = mounted(Config::default()).await?;
    let control = mocks
        .deps
        .control
        .as_ref()
        .expect("the default boot binds the control slot");

    // Each colour control goes to its twin on the model with the request's
    // own fields under the camera's name, and the model's answer comes
    // back verbatim: a relay that rewrote the reading would hide what the
    // device model decided. The scripted answers are served by
    // the mock as the requests arrive, and every request is captured before
    // its answer leaves, so the capture is complete once the poll returns.
    camera_core_testing::assert_forwards!(
        harness: harness,
        model: control,
        robot: Some("alpha"),
        camera: CAMERA,
        timeout: TIMEOUT,
        set_color_exposure => set_camera_exposure {
            request: set_color_exposure::RequestData {
                mode: "manual".to_string(),
                value: Some(250),
            },
            answer: control_mock::set_camera_exposure::ResponseData::new(240),
            reading: current_value,
            expect: |request: &control_mock::set_camera_exposure::Request| {
                assert_eq!(request.mode, "manual");
                assert_eq!(request.value, Some(250));
            },
        },
        set_color_white_balance => set_camera_white_balance {
            request: set_color_white_balance::RequestData {
                mode: "auto".to_string(),
                temperature: None,
            },
            answer: control_mock::set_camera_white_balance::ResponseData::new(4600),
            reading: current_temperature,
            expect: |request: &control_mock::set_camera_white_balance::Request| {
                assert_eq!(request.mode, "auto");
                assert_eq!(request.temperature, None);
            },
        },
        set_color_gain => set_camera_gain {
            request: set_color_gain::RequestData { value: 12 },
            answer: control_mock::set_camera_gain::ResponseData::new(10),
            reading: current_value,
            expect: |request: &control_mock::set_camera_gain::Request| assert_eq!(request.value, 12),
        },
        set_color_brightness => set_camera_brightness {
            request: set_color_brightness::RequestData { value: 64 },
            answer: control_mock::set_camera_brightness::ResponseData::new(60),
            reading: current_value,
            expect: |request: &control_mock::set_camera_brightness::Request| assert_eq!(request.value, 64),
        },
        set_color_contrast => set_camera_contrast {
            request: set_color_contrast::RequestData { value: 40 },
            answer: control_mock::set_camera_contrast::ResponseData::new(38),
            reading: current_value,
            expect: |request: &control_mock::set_camera_contrast::Request| assert_eq!(request.value, 40),
        },
    );

    // The profile is whatever the model describes, byte for byte: the relay
    // has no device of its own to describe.
    control
        .describe_camera
        .enqueue_response(control_mock::describe_camera::ResponseData::new(
            PROFILE_JSON.to_string(),
        ))?;
    let profile = get_camera_profile::poll(&harness, TIMEOUT).await?;
    assert_eq!(profile.profile_json, PROFILE_JSON);
    let described = control.describe_camera.captured()?;
    assert_eq!(described.len(), 1);
    assert_eq!(described[0].camera, CAMERA);

    control.reset_camera.enqueue_response()?;
    reset_camera::poll(&harness, TIMEOUT).await?;
    let resets = control.reset_camera.captured()?;
    assert_eq!(resets.len(), 1);
    assert_eq!(resets[0].camera, CAMERA);

    harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_error_reply_of_the_response_model_passes_on_with_its_kind_and_its_message()
-> peppygen::Result<()> {
    let (harness, mocks) = mounted(Config::default()).await?;
    let control = mocks
        .deps
        .control
        .as_ref()
        .expect("the default boot binds the control slot");

    // An unscripted request parks at the mock until the test answers it, so
    // the relay's poll and the mock's error reply run side by side: the poll
    // returns only once the reply is delivered. The relay passes the reply on
    // as it is: a kind or a message of its own would hide why the model
    // refused.
    for kind in control_mock::set_camera_gain::FailureKind::ALL {
        let message = format!("the device model gives {kind}");
        let (relayed, served) = tokio::join!(
            set_color_gain::poll(
                &harness,
                &set_color_gain::RequestData { value: 9000 },
                TIMEOUT
            ),
            async {
                let (request, responder) = control.set_camera_gain.next_request(TIMEOUT).await?;
                assert_eq!(request.value, 9000);
                responder.respond_failure(kind, message.clone()).await
            }
        );
        served?;
        let error = relayed.expect_err("the model gave an error reply");
        let failure = set_color_gain::Failure::of(&error).expect("the relay gives an error reply");
        assert_eq!(failure.kind.as_str(), kind.as_str());
        assert_eq!(failure.message, message);
    }

    // A setpoint that its mode does not take goes to the model as it is, and
    // the model's refusal of it passes on.
    let refusal = "auto mode takes no `value`: leave it out";
    let with_a_value = set_color_exposure::RequestData {
        mode: "auto".to_string(),
        value: Some(250),
    };
    let (relayed, served) = tokio::join!(
        set_color_exposure::poll(&harness, &with_a_value, TIMEOUT),
        async {
            let (request, responder) = control.set_camera_exposure.next_request(TIMEOUT).await?;
            assert_eq!((request.mode.as_str(), request.value), ("auto", Some(250)));
            responder
                .respond_failure(
                    control_mock::set_camera_exposure::FailureKind::Rejected,
                    refusal,
                )
                .await
        }
    );
    served?;
    assert_eq!(
        set_color_exposure::Failure::of(&relayed.expect_err("the model refused the value")),
        Some(set_color_exposure::Failure::new(
            set_color_exposure::FailureKind::Rejected,
            refusal
        ))
    );

    // The profile and the reset pass on the model's error replies the same
    // way.
    let (relayed, served) = tokio::join!(get_camera_profile::poll(&harness, TIMEOUT), async {
        let (_, responder) = control.describe_camera.next_request(TIMEOUT).await?;
        responder
            .respond_failure(
                control_mock::describe_camera::FailureKind::PreconditionFailed,
                "the camera is not attached to its simulation yet",
            )
            .await
    });
    served?;
    assert_eq!(
        get_camera_profile::Failure::of(&relayed.expect_err("the model gave an error reply")),
        Some(get_camera_profile::Failure::new(
            get_camera_profile::FailureKind::PreconditionFailed,
            "the camera is not attached to its simulation yet"
        ))
    );
    let (relayed, served) = tokio::join!(reset_camera::poll(&harness, TIMEOUT), async {
        let (_, responder) = control.reset_camera.next_request(TIMEOUT).await?;
        responder
            .respond_failure(
                control_mock::reset_camera::FailureKind::ResourceUnavailable,
                "the robot of this camera is gone",
            )
            .await
    });
    served?;
    assert_eq!(
        reset_camera::Failure::of(&relayed.expect_err("the model gave an error reply")),
        Some(reset_camera::Failure::new(
            reset_camera::FailureKind::ResourceUnavailable,
            "the robot of this camera is gone"
        ))
    );

    harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_geometry_services_answer_from_the_simulation_geometry() -> peppygen::Result<()> {
    let (harness, mocks) = mounted(Config::default()).await?;

    // Before the simulation says where the pixels point there is no model to
    // hand over. Zeros in a response would have a consumer divide by a focal
    // length of zero, so every service gives an error reply of the kind
    // `precondition_failed` and says why.
    macro_rules! assert_early {
        ($service:ident) => {{
            let early = $service::poll(&harness, TIMEOUT)
                .await
                .expect_err(concat!(stringify!($service), " has no geometry yet"));
            assert_eq!(
                $service::Failure::of(&early),
                Some($service::Failure::new(
                    $service::FailureKind::PreconditionFailed,
                    NO_GEOMETRY_MESSAGE
                ))
            );
        }};
    }
    assert_early!(get_color_intrinsics);
    assert_early!(get_depth_intrinsics);
    assert_early!(get_depth_to_color_extrinsics);

    mocks.deps.simulation.geometry.publish(&geometry()).await?;

    let color = poll_until!(
        get_color_intrinsics,
        &harness,
        |_: &get_color_intrinsics::Response| true
    );
    assert_eq!((color.width, color.height), (1280, 720));
    assert_eq!((color.fx, color.fy), (738.1094, 738.1094));
    assert_eq!((color.cx, color.cy), (639.5, 359.5));
    assert_eq!(color.distortion_model, "none");
    assert!(color.distortion.is_empty());

    // The depth service describes the depth grid, not the colour one: with
    // the colour numbers a consumer would place every point at twice its
    // distance from the optical axis.
    let depth = poll_until!(
        get_depth_intrinsics,
        &harness,
        |_: &get_depth_intrinsics::Response| true
    );
    assert_eq!((depth.width, depth.height), (640, 360));
    assert_eq!((depth.fx, depth.fy), (369.0547, 369.0547));
    assert_eq!((depth.cx, depth.cy), (319.5, 179.5));
    assert_eq!(depth.distortion_model, "none");
    assert!(depth.distortion.is_empty());
    assert_eq!(depth.depth_model, "z");
    assert_eq!((depth.min_depth_m, depth.max_depth_m), (0.1, 10.0));
    assert_eq!(depth.align_mode, ALIGN_MODE);

    let pose = poll_until!(
        get_depth_to_color_extrinsics,
        &harness,
        |_: &get_depth_to_color_extrinsics::Response| true
    );
    assert_eq!(pose.align_mode, ALIGN_MODE);
    assert_eq!(pose.depth_to_color.frame, CAMERA_FRAME);
    assert_eq!(pose.depth_to_color.position, [0.0, 0.0, 0.0]);
    assert_eq!(pose.depth_to_color.orientation, [0.0, 0.0, 0.0, 1.0]);

    // A camera that stops aligning publishes a different geometry, and the
    // answers follow it: the pose is the simulation's, not an identity the
    // relay assumes, and both depth answers name the alignment they hold
    // under.
    let unaligned = simulation_geometry::Message {
        align_mode: "none".to_string(),
        depth_cx: 322.25,
        depth_to_color: DepthToColor {
            position: [-0.015, 0.0005, 0.0],
            // Ten degrees about the optical axis, +z.
            orientation: arithmetic::quaternion_of_yaw(10f64.to_radians()),
            ..geometry().depth_to_color
        },
        ..geometry()
    };
    mocks.deps.simulation.geometry.publish(&unaligned).await?;
    let pose = poll_until!(
        get_depth_to_color_extrinsics,
        &harness,
        |r: &get_depth_to_color_extrinsics::Response| r.align_mode == "none"
    );
    assert_eq!(
        pose.depth_to_color.position,
        unaligned.depth_to_color.position
    );
    assert_eq!(
        pose.depth_to_color.orientation,
        unaligned.depth_to_color.orientation
    );
    let depth = get_depth_intrinsics::poll(&harness, TIMEOUT).await?;
    assert_eq!(depth.align_mode, "none");
    assert_eq!(depth.cx, 322.25);

    harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_unusable_geometry_is_ignored() -> peppygen::Result<()> {
    let (harness, mocks) = mounted(Config::default()).await?;

    // Establish a usable geometry first, so a rejection can be told apart
    // from never having had one.
    mocks.deps.simulation.geometry.publish(&geometry()).await?;
    let accepted = poll_until!(
        get_color_intrinsics,
        &harness,
        |_: &get_color_intrinsics::Response| true
    );
    assert_eq!(accepted.width, 1280);

    // Each of these spoils every position a consumer would compute. The
    // relay must ignore the whole geometry rather than adopt it, so each bad
    // one also carries a width the good one does not.
    let unusable = [
        simulation_geometry::Message {
            fx: 0.0,
            ..geometry()
        },
        simulation_geometry::Message {
            fy: f64::NAN,
            ..geometry()
        },
        simulation_geometry::Message {
            depth_fx: -369.0547,
            ..geometry()
        },
        simulation_geometry::Message {
            depth_height: 0,
            ..geometry()
        },
        simulation_geometry::Message {
            max_depth_m: 0.05,
            ..geometry()
        },
        geometry_turned([0.0; 4]),
        geometry_turned([0.0, 0.0, 0.0, 2.0]),
    ];
    for bad in unusable {
        mocks
            .deps
            .simulation
            .geometry
            .publish(&simulation_geometry::Message {
                width: REJECTED_WIDTH,
                ..bad
            })
            .await?;
    }

    // These are the last messages on the leg, so whatever the services hold
    // after the settle is what the rejections left them.
    tokio::time::sleep(REJECTION_SETTLE).await;
    let after = get_color_intrinsics::poll(&harness, TIMEOUT).await?;
    assert_ne!(
        after.width, REJECTED_WIDTH,
        "an unusable geometry was adopted"
    );
    assert_eq!(after.fx, 738.1094);

    // A later good geometry must still land, which proves the loop stayed
    // alive through the rejections rather than having ended.
    mocks
        .deps
        .simulation
        .geometry
        .publish(&simulation_geometry::Message {
            width: 1920,
            ..geometry()
        })
        .await?;
    let settled = poll_until!(
        get_color_intrinsics,
        &harness,
        |r: &get_color_intrinsics::Response| r.width == 1920
    );
    assert_eq!(settled.width, 1920);

    harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_camera_of_a_robot_outside_a_copy_forwards_its_controls_with_no_robot()
-> peppygen::Result<()> {
    let (harness, mocks) = mounted(Config {
        simulation_target: Some(link_to(CAMERA)),
        ..Config::default()
    })
    .await?;
    let control = mocks.deps.control.as_ref().expect("the control mock runs");
    let answer = control_mock::set_camera_gain::ResponseData::new(12);
    control.set_camera_gain.enqueue_response(answer)?;
    let request = set_color_gain::RequestData { value: 10 };
    set_color_gain::poll(&harness, &request, TIMEOUT).await?;

    let captured = control.set_camera_gain.captured()?;
    assert_eq!(captured.len(), 1);
    assert_eq!(captured[0].robot, None);
    assert_eq!(captured[0].camera, CAMERA);
    harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_simulation_link_that_names_no_camera_fails_the_start() -> peppygen::Result<()> {
    let config = Config {
        simulation_target: Some("simulation_inst/camera".to_string()),
        ..Config::default()
    };
    let (harness, _mocks) = Harness::start_with(config, sim_rgbd_camera::setup).await?;
    setup_returned(&harness).await;
    let refusal = harness
        .shutdown()
        .await
        .expect_err("the start fails")
        .to_string();
    assert!(
        refusal.contains(
            "the simulation link \"simulation_inst/camera\" names no camera: write it as \
             <simulation>/<slot>/<camera>"
        ),
        "{refusal}"
    );
    Ok(())
}
