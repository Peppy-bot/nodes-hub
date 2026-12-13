//! What a test gives the stick: the pairs of its bases, the drive_states
//! they send and the limits those carry, and drive_link's follower that
//! sends them (`follower_model`).

pub mod follower_model;

use std::time::{Duration, UNIX_EPOCH};

use control_core::drive_link::FollowState;
use peppygen::paired_topics::base::drive_states::{
    self, MessageAngularLimits, MessageLinearLimits, MessagePose, MessageTwist,
};
use peppylib::messaging::{PeerInfo, PeerMember, ProducerRef};

/// The limits a drive_states gives, `linear` and `angular`.
pub type Reported = (MessageLinearLimits, MessageAngularLimits);

/// One millisecond, in ns.
pub const MS: i64 = 1_000_000;

/// The pair of the base of `robot`, its base node `<robot>_backbone_inst`
/// on `cn-a` in the copy `robot`.
pub fn member(robot: &str) -> PeerMember {
    member_of(robot, &format!("{robot}_backbone_inst"))
}

/// The pair of the base of `robot`, its base node `instance_id` on `cn-a`
/// in the copy `robot`.
pub fn member_of(robot: &str, instance_id: &str) -> PeerMember {
    PeerMember {
        info: PeerInfo {
            producer: ProducerRef::new("cn-a", instance_id),
            peer_link_id: "leader_base".into(),
        },
        copy: Some(robot.into()),
    }
}

/// A drive_states of a resting base that says `follow_state` and gives
/// the limits `limits`.
pub fn states(follow_state: FollowState, (linear, angular): &Reported) -> drive_states::Message {
    let stamp = UNIX_EPOCH + Duration::from_secs(1_800_000_000);
    drive_states::Message {
        timestamp: stamp,
        odometry_start_timestamp: stamp,
        frame: "odom".into(),
        child_frame: "base_footprint".into(),
        pose: MessagePose {
            position: [0.0; 3],
            orientation: [0.0, 0.0, 0.0, 1.0],
        },
        twist: MessageTwist {
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
        },
        mode: "standing".into(),
        parts_within_footprint: true,
        linear_limits: linear.clone(),
        angular_limits: angular.clone(),
        follow_state: follow_state.as_str().into(),
    }
}

/// The limits a drive_states gives for a base whose velocity range along x
/// is `x`, along y `y`, and whose turn's is `turn`. Each axis that moves
/// accelerates and decelerates at 1, rests within 0.01 and has no deadband;
/// one whose range is 0 to 0 has each of these 0.
pub fn limits(x: [f64; 2], y: [f64; 2], turn: [f64; 2]) -> Reported {
    let moves = |[min, max]: [f64; 2]| if min == 0.0 && max == 0.0 { 0.0 } else { 1.0 };
    (
        MessageLinearLimits {
            min_velocity: [x[0], y[0]],
            max_velocity: [x[1], y[1]],
            max_acceleration: [moves(x), moves(y)],
            max_deceleration: [moves(x), moves(y)],
            deadband: [0.0, 0.0],
            rest_velocity: [0.01 * moves(x), 0.01 * moves(y)],
        },
        MessageAngularLimits {
            min_rate: turn[0],
            max_rate: turn[1],
            max_acceleration: moves(turn),
            max_deceleration: moves(turn),
            deadband: 0.0,
            rest_rate: 0.01 * moves(turn),
        },
    )
}

/// A differential base: forward faster than back, no sideways, and a turn
/// faster one way than the other.
pub fn differential() -> Reported {
    limits([-0.2, 0.5], [0.0, 0.0], [-0.8, 1.0])
}

/// A base that drives sideways too, faster leftward than rightward.
pub fn holonomic() -> Reported {
    limits([-0.2, 0.5], [-0.3, 0.4], [-0.8, 1.0])
}
