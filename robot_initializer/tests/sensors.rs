//! Where the robot carries its sensors, over the wire: describe_sensors
//! answers the model's root link and each camera and lidar with its
//! contract, frame and carrier.

use std::time::Duration;

use peppygen::fixtures::exposed_services::robot_capabilities::get_capabilities;
use peppygen::fixtures::exposed_services::sensor_mounts::describe_sensors;
use peppygen::fixtures::harness::{Config, Harness};

mod common;
use common::{an_so101_on_its_own_hardware, on_its_own_hardware, parameters};

/// How long the wire may take for any one exchange.
const WIRE: Duration = Duration::from_secs(10);

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_openarm_v2_names_its_chest_camera_and_the_camera_each_arm_carries()
-> peppygen::Result<()> {
    let (harness, _mocks) =
        Harness::start_with(on_its_own_hardware(), robot_initializer::setup).await?;

    let answer = describe_sensors::poll(&harness, WIRE).await?;
    assert_eq!(answer.robot_frame, "base_link");
    assert_eq!(answer.sensor_names, ["wrist_left", "wrist_right", "chest"]);
    assert_eq!(
        answer.sensor_kinds,
        ["rgb_camera", "rgb_camera", "rgbd_camera"]
    );
    assert_eq!(
        answer.sensor_frames,
        [
            "wrist_left_optical_frame",
            "wrist_right_optical_frame",
            "chest_optical_frame"
        ]
    );
    assert_eq!(answer.carried_by, ["left_arm", "right_arm", ""]);

    harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_so101_names_the_wrist_camera_its_arm_carries() -> peppygen::Result<()> {
    let (harness, _mocks) =
        Harness::start_with(an_so101_on_its_own_hardware(), robot_initializer::setup).await?;

    let answer = describe_sensors::poll(&harness, WIRE).await?;
    assert_eq!(answer.robot_frame, "base_link");
    assert_eq!(answer.sensor_names, ["wrist"]);
    assert_eq!(answer.sensor_kinds, ["rgb_camera"]);
    assert_eq!(answer.sensor_frames, ["wrist_optical_frame"]);
    assert_eq!(answer.carried_by, ["arm"]);

    harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_robot_whose_model_carries_no_camera_answers_empty_arrays() -> peppygen::Result<()> {
    let config = Config {
        parameters: Some(parameters("openarm_v1")),
        ..on_its_own_hardware()
    };
    let (harness, _mocks) = Harness::start_with(config, robot_initializer::setup).await?;

    let answer = describe_sensors::poll(&harness, WIRE).await?;
    assert_eq!(answer.robot_frame, "base_link");
    assert!(answer.sensor_names.is_empty() && answer.sensor_kinds.is_empty());
    assert!(answer.sensor_frames.is_empty() && answer.carried_by.is_empty());

    harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_botshare_base_has_a_fixed_depth_camera_and_lidar() -> peppygen::Result<()> {
    let config = Config {
        parameters: Some(parameters("botshare_base")),
        ..on_its_own_hardware()
    };
    let (harness, _mocks) = Harness::start_with(config, robot_initializer::setup).await?;

    let answer = describe_sensors::poll(&harness, WIRE).await?;
    assert_eq!(answer.robot_frame, "base_footprint");
    assert_eq!(answer.sensor_names, ["base_camera", "lidar"]);
    assert_eq!(answer.sensor_kinds, ["rgbd_camera", "lidar_2d"]);
    assert_eq!(
        answer.sensor_frames,
        ["base_camera_optical_frame", "lidar_frame"]
    );
    assert_eq!(answer.carried_by, ["", ""]);

    harness.shutdown().await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn openamrobot_reports_the_same_five_carriers_in_both_services() -> peppygen::Result<()> {
    let config = Config {
        parameters: Some(parameters("openamrobot_v2")),
        ..on_its_own_hardware()
    };
    let (harness, _mocks) = Harness::start_with(config, robot_initializer::setup).await?;
    let mounts = describe_sensors::poll(&harness, WIRE).await?;
    let caps = get_capabilities::poll(&harness, WIRE).await?;
    assert_eq!(mounts.robot_frame, "base_footprint");
    assert_eq!(
        mounts.sensor_names,
        [
            "base_camera",
            "head_camera",
            "wrist_left",
            "wrist_right",
            "lidar"
        ]
    );
    assert_eq!(mounts.carried_by, ["", "lift", "left_arm", "right_arm", ""]);
    assert_eq!(caps.sensors.len(), mounts.sensor_names.len());
    for (index, sensor) in caps.sensors.iter().enumerate() {
        assert_eq!(sensor.name, mounts.sensor_names[index]);
        assert_eq!(sensor.kind, mounts.sensor_kinds[index]);
        assert_eq!(
            sensor.mounted_on, mounts.carried_by[index],
            "{}",
            sensor.name
        );
    }

    harness.shutdown().await
}
