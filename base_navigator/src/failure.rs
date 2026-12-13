//! Why the navigator refuses or fails a goal: a failure kind that peppy or
//! base_navigation declares, and a message for a person. Each action has a
//! generated `FailureKind`; the admission, the control loop and a
//! compute_path's task pass the node's own kinds, and each member gets the
//! kind of the same name.
//!
//! [`FailureKind`] holds the kinds every action that moves the base declares,
//! and [`NavigationKind`] adds the kinds of a plan and of a map, which
//! navigate_to_pose and navigate_through_poses declare; a follow_path declares
//! the map's alone. A compute_path declares the kinds of a plan and of a map,
//! and each kind of [`FailureKind`] but `blocked`. A spin, a
//! drive_on_heading and a back_up fail with a [`Failure`], whose kind holds
//! none of a navigation's own. Poses the robot's tree cannot place are refused
//! with the kind of the placement (control_core's
//! [`Unplaced`](control_core::robot_tree::Unplaced)), through
//! [`TargetFailure`].

use control_core::robot_tree;
use peppygen::exposed_actions::base_navigation::{
    back_up, compute_path, drive_on_heading, follow_path, navigate_through_poses, navigate_to_pose,
    spin,
};
use peppygen::exposed_services::base_navigation::get_grid;

/// A failure kind of every goal of base_navigation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailureKind {
    /// A value the navigator does not take.
    Rejected,
    /// A valid goal the base cannot take now: describe_base names commanded
    /// odometry, or drive_states reports a hold or a limb outside the
    /// footprint.
    PreconditionFailed,
    /// The base or a sensor delivers nothing fresh: describe_base's answer,
    /// drive_states, a sensor's readings, or the odometry, which started over.
    ResourceUnavailable,
    /// A goal's timeout passed before the odometry measured its whole turn
    /// or distance.
    Timeout,
    /// The goal cannot go on for another reason.
    AttemptFailed,
    /// The moving base found no way forward.
    Blocked,
}

/// Why a spin, a drive_on_heading or a back_up is refused or fails, and why
/// a goal of any action is refused before its own checks.
pub type Failure = robot_tree::Failure<FailureKind>;

control_core::member_failure_kinds!(
    FailureKind {
        Rejected,
        PreconditionFailed,
        ResourceUnavailable,
        Timeout,
        AttemptFailed,
        Blocked,
    } => navigate_to_pose::FailureKind, navigate_through_poses::FailureKind,
        follow_path::FailureKind, spin::FailureKind, drive_on_heading::FailureKind,
        back_up::FailureKind
);

/// A failure kind of a goal that follows a path and of a compute_path: a kind
/// of every goal, or one of a plan and of a map.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NavigationKind {
    Goal(FailureKind),
    /// A pose is in collision with an obstacle the sensors have seen.
    Unreachable,
    /// The base, or a compute_path's start, stands in collision with an
    /// obstacle the sensors have seen.
    StartInCollision,
    /// No path joins the poses: for a navigation, after the recoveries.
    NoPath,
    /// Poses in the map frame have no loaded map, the base is not localized
    /// in it, or the loaded map changed.
    NotLocalized,
}

impl From<FailureKind> for NavigationKind {
    fn from(kind: FailureKind) -> Self {
        Self::Goal(kind)
    }
}

/// `From<NavigationKind>` for the kind of each action `$member` that declares
/// every kind of a navigation, each by the kind of the same name. Written once
/// here because the generated kinds carry distinct types with identical
/// members.
macro_rules! navigation_failure_kinds {
    ($($member:ty),+) => {$(
        impl From<NavigationKind> for $member {
            fn from(kind: NavigationKind) -> Self {
                match kind {
                    NavigationKind::Goal(kind) => kind.into(),
                    NavigationKind::Unreachable => Self::Unreachable,
                    NavigationKind::StartInCollision => Self::StartInCollision,
                    NavigationKind::NoPath => Self::NoPath,
                    NavigationKind::NotLocalized => Self::NotLocalized,
                }
            }
        }
    )+};
}

navigation_failure_kinds!(
    navigate_to_pose::FailureKind,
    navigate_through_poses::FailureKind
);

impl From<NavigationKind> for follow_path::FailureKind {
    fn from(kind: NavigationKind) -> Self {
        match kind {
            NavigationKind::Goal(kind) => kind.into(),
            NavigationKind::NotLocalized => Self::NotLocalized,
            NavigationKind::Unreachable
            | NavigationKind::StartInCollision
            | NavigationKind::NoPath => {
                unreachable!("a follow_path makes no plan: {kind:?}")
            }
        }
    }
}

impl From<NavigationKind> for compute_path::FailureKind {
    fn from(kind: NavigationKind) -> Self {
        match kind {
            NavigationKind::Goal(FailureKind::Rejected) => Self::Rejected,
            NavigationKind::Goal(FailureKind::PreconditionFailed) => Self::PreconditionFailed,
            NavigationKind::Goal(FailureKind::ResourceUnavailable) => Self::ResourceUnavailable,
            NavigationKind::Goal(FailureKind::Timeout) => Self::Timeout,
            NavigationKind::Goal(FailureKind::AttemptFailed) => Self::AttemptFailed,
            NavigationKind::Goal(FailureKind::Blocked) => {
                unreachable!("a compute_path moves nothing: {kind:?}")
            }
            NavigationKind::Unreachable => Self::Unreachable,
            NavigationKind::StartInCollision => Self::StartInCollision,
            NavigationKind::NoPath => Self::NoPath,
            NavigationKind::NotLocalized => Self::NotLocalized,
        }
    }
}

impl From<NavigationKind> for get_grid::FailureKind {
    fn from(kind: NavigationKind) -> Self {
        match kind {
            NavigationKind::Goal(FailureKind::Rejected) => Self::Rejected,
            NavigationKind::Goal(FailureKind::PreconditionFailed) => Self::PreconditionFailed,
            NavigationKind::Goal(FailureKind::ResourceUnavailable) => Self::ResourceUnavailable,
            NavigationKind::Goal(FailureKind::Timeout) => Self::Timeout,
            NavigationKind::Goal(FailureKind::AttemptFailed) => Self::AttemptFailed,
            NavigationKind::NotLocalized => Self::NotLocalized,
            NavigationKind::Goal(FailureKind::Blocked)
            | NavigationKind::Unreachable
            | NavigationKind::StartInCollision
            | NavigationKind::NoPath => {
                unreachable!("a get_grid plans nothing and moves nothing: {kind:?}")
            }
        }
    }
}

/// Why a goal that follows a path, or a compute_path, is refused or fails.
pub type NavigationFailure = robot_tree::Failure<NavigationKind>;

/// Why such a goal or request is refused: a failure of its own, or a pose the
/// robot's tree cannot place.
pub type TargetFailure = robot_tree::TargetFailure<NavigationKind>;

/// How a goal's own step ends it: completed at its end, failed with
/// `timeout` once its timeout_s passed, the message saying why, or failed
/// for another cause, with a failure of the goal's kinds `K`. The control
/// loop ends a goal cancelled, and fails it for the causes every goal shares.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ended<K> {
    Completed,
    TimedOut(String),
    Failed(robot_tree::Failure<K>),
}

/// `failure`, of a kind every goal shares, as the failure of a navigation.
pub fn of_navigation(failure: Failure) -> NavigationFailure {
    NavigationFailure::new(failure.kind.into(), failure.message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use control_core::robot_tree::{PlaceKind, Unplaced};

    const SHARED: [(FailureKind, &str); 6] = [
        (FailureKind::Rejected, "rejected"),
        (FailureKind::PreconditionFailed, "precondition_failed"),
        (FailureKind::ResourceUnavailable, "resource_unavailable"),
        (FailureKind::Timeout, "timeout"),
        (FailureKind::AttemptFailed, "attempt_failed"),
        (FailureKind::Blocked, "blocked"),
    ];

    /// The kinds of a plan and of a map.
    const OWN: [(NavigationKind, &str); 4] = [
        (NavigationKind::Unreachable, "unreachable"),
        (NavigationKind::StartInCollision, "start_in_collision"),
        (NavigationKind::NoPath, "no_path"),
        (NavigationKind::NotLocalized, "not_localized"),
    ];

    /// The shared kinds as kinds of a navigation.
    fn shared_of_a_navigation() -> [(NavigationKind, &'static str); 6] {
        SHARED.map(|(kind, name)| (NavigationKind::Goal(kind), name))
    }

    // get_grid gets each kind of a navigation it declares by its own name: the
    // shared kinds but blocked, and not_localized.
    #[test]
    fn get_grid_gets_the_kinds_of_a_navigation_by_name() {
        let declared = shared_of_a_navigation()
            .into_iter()
            .filter(|(kind, _)| *kind != NavigationKind::Goal(FailureKind::Blocked))
            .chain([(NavigationKind::NotLocalized, "not_localized")]);
        for (kind, name) in declared {
            assert_eq!(get_grid::FailureKind::from(kind).as_str(), name);
        }
    }

    #[test]
    fn each_member_gets_the_shared_kind_of_the_same_name() {
        for (kind, name) in SHARED {
            assert_eq!(navigate_to_pose::FailureKind::from(kind).as_str(), name);
            assert_eq!(
                navigate_through_poses::FailureKind::from(kind).as_str(),
                name
            );
            assert_eq!(follow_path::FailureKind::from(kind).as_str(), name);
            assert_eq!(spin::FailureKind::from(kind).as_str(), name);
            assert_eq!(drive_on_heading::FailureKind::from(kind).as_str(), name);
            assert_eq!(back_up::FailureKind::from(kind).as_str(), name);
        }
    }

    #[test]
    fn a_navigation_gets_its_own_kinds_by_name() {
        for (kind, name) in OWN.into_iter().chain(shared_of_a_navigation()) {
            assert_eq!(navigate_to_pose::FailureKind::from(kind).as_str(), name);
            assert_eq!(
                navigate_through_poses::FailureKind::from(kind).as_str(),
                name
            );
        }
    }

    // A follow_path gets not_localized and the shared kinds by name, and a
    // compute_path each kind but blocked.
    #[test]
    fn a_follow_path_and_a_compute_path_get_the_kinds_they_declare_by_name() {
        let not_localized = [(NavigationKind::NotLocalized, "not_localized")];
        for (kind, name) in not_localized.into_iter().chain(shared_of_a_navigation()) {
            assert_eq!(follow_path::FailureKind::from(kind).as_str(), name);
        }
        let computed = OWN
            .into_iter()
            .chain(shared_of_a_navigation())
            .filter(|&(kind, _)| kind != NavigationKind::Goal(FailureKind::Blocked));
        for (kind, name) in computed {
            assert_eq!(compute_path::FailureKind::from(kind).as_str(), name);
        }
    }

    /// get_grid gets each kind of a placement ([`PlaceKind::ALL`]) by the same
    /// name, as it places its frame in odom.
    #[test]
    fn get_grid_gets_each_kind_of_a_placement() {
        for kind in PlaceKind::ALL {
            let parsed = get_grid::FailureKind::parse(kind.name());
            assert_eq!(parsed.map(|parsed| parsed.as_str()), Some(kind.name()));
        }
    }

    /// A navigation gets each kind of a placement ([`PlaceKind::ALL`]) by the
    /// same name, and the message of the placement.
    #[test]
    fn a_navigation_gets_each_kind_of_a_placement() {
        for kind in PlaceKind::ALL {
            let unplaced = TargetFailure::from(Unplaced {
                kind,
                message: "the target: unplaced".to_string(),
            });
            let (member, message) = unplaced.for_member(navigate_to_pose::FailureKind::parse);
            assert_eq!(member.as_str(), kind.name());
            assert_eq!(message, "the target: unplaced");
        }
    }
}
