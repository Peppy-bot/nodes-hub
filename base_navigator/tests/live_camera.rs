use peppygen::consumed_services::sensor_streams::{hold, release};
use peppygen::fixtures::harness::{Config, Harness};
use peppygen::mock::deps::sensor_mounts;
use peppylib::testing::HarnessClock;
use std::time::Duration;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn simulated_cameras_run_live_until_shutdown() {
    let names = vec!["front".to_owned(), "rear".to_owned()];
    let (harness, mocks) = Harness::start_with(
        Config {
            parameters: Some(serde_json::from_str(include_str!("parameters.json")).unwrap()),
            clock: HarnessClock::Consumer,
            cameras_instance_ids: names.clone(),
            geometry_instance_ids: names.clone(),
            lidars_instance_ids: vec!["roof".to_owned()],
            room_map_vacant: true,
            transforms_instance_ids: vec!["backbone".to_owned(), "initializer".to_owned()],
            ..Config::default()
        },
        base_navigator::setup,
    )
    .await
    .unwrap();
    let streams = mocks.deps.sensor_streams.unwrap();
    let (request, reply) = streams
        .hold
        .next_request(Duration::from_secs(3))
        .await
        .unwrap();
    assert_eq!(request.robot, sensor_mounts::MOCK_INSTANCE_ID);
    assert_eq!(request.holder, harness.instance_id());
    assert_eq!(request.sensors.as_deref(), Some(names.as_slice()));
    let sensors = names
        .into_iter()
        .map(|name| hold::ResponseDataSensorsItem {
            robot: request.robot.clone(),
            name,
            kind: "rgbd_camera".into(),
            mode: "live".into(),
            holders: vec![request.holder.clone()],
            requested_hz: 15.,
            measured_hz: 15.,
            health: "healthy".into(),
        })
        .collect();
    streams
        .release
        .enqueue_response(release::ResponseData::new(10_000, vec![], vec![], vec![]))
        .unwrap();
    reply
        .respond(hold::ResponseData::new(10_000, sensors, vec![], vec![]))
        .await
        .unwrap();
    harness.shutdown().await.unwrap();
    let releases = streams.release.captured().unwrap();
    assert_eq!(releases.len(), 1);
    assert_eq!(releases[0].robot, request.robot);
    assert_eq!(releases[0].holder, request.holder);
}
