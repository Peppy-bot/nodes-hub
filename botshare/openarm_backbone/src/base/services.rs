use base_control_core::config::{BaseConfig, MotionLimits};
use base_control_core::control::BASE_NAME;
use base_control_core::transforms::ROBOT_FRAME;
use control_core::{footprint::Footprint, serving};
use peppygen::{NodeRunner, exposed_services::base_state::describe_base};
use std::sync::Arc;
fn base_description(config: &BaseConfig, footprint: &Footprint) -> describe_base::Response {
    let MotionLimits { linear, angular } = config.motion_limits();
    describe_base::Response::new(
        BASE_NAME.to_string(),
        "measured".to_string(),
        describe_base::ResponseLinearLimits {
            min_velocity: linear.min_velocity,
            max_velocity: linear.max_velocity,
            max_acceleration: linear.max_acceleration,
            max_deceleration: linear.max_deceleration,
            deadband: linear.deadband,
            rest_velocity: linear.rest_velocity,
        },
        describe_base::ResponseAngularLimits {
            min_rate: angular.min_rate,
            max_rate: angular.max_rate,
            max_acceleration: angular.max_acceleration,
            max_deceleration: angular.max_deceleration,
            deadband: angular.deadband,
            rest_rate: angular.rest_rate,
        },
        describe_base::ResponseFootprint {
            frame: ROBOT_FRAME.to_owned(),
            timestamp: None,
            points: footprint
                .points()
                .iter()
                .map(|&[x, y]| describe_base::ResponseFootprintPointsItem {
                    position: [x, y, 0.0],
                })
                .collect(),
        },
    )
}

pub async fn serve_describe_base(
    runner: Arc<NodeRunner>,
    config: Arc<BaseConfig>,
    footprint: Footprint,
) {
    let token = runner.cancellation_token().clone();
    serving::serve("describe_base", token.cancelled(), || {
        describe_base::handle_requests(&runner, |_request| {
            Ok(base_description(&config, &footprint))
        })
    })
    .await;
}
