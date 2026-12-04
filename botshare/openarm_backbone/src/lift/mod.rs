//! The lift that carries the arms, as this backbone runs it: robot_description's
//! lift of the robot's model ([`LiftModel`]), whose part name is the link id of
//! the lift's pairing slot ([`LIFT_NAME`]) and whose step is the least spacing
//! between its named states; and arm_control_core's handler of its goals
//! (`action`), its sends (`port`) and its measured state (`streams`), each
//! expanded over the generated crate, with the base the lift stands on, as a
//! goal of the lift reads it and holds it (`base`).

pub mod action;
pub mod base;
pub mod port;
pub mod streams;

use std::sync::Arc;

use peppygen::paired_topics::lift::joint_setpoints;
use robot_description::Lift;

/// The lift's part name: the link id of its pairing slot, the name
/// describe_lift answers and the name a robot stop answers when it stopped the
/// lift. The robot's SRDF names the lift's group by it.
pub const LIFT_NAME: &str = joint_setpoints::LINK_ID;

/// Why this backbone does not run the lift of a robot's model.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum LiftModelError {
    #[error(
        "the robot's lift is the group {group} of its SRDF, and this backbone runs its lift on \
         the pairing slot {LIFT_NAME}: name the group {LIFT_NAME}"
    )]
    OtherName { group: String },

    #[error(
        "the lift names fewer than two states, and this backbone takes no step of its own: give \
         its group two named states in the SRDF"
    )]
    FewerThanTwoStates,
}

/// The robot's lift as this backbone runs it: its group named [`LIFT_NAME`],
/// with two named states or more, the least spacing between adjacent ones its
/// step.
#[derive(Debug)]
pub struct LiftModel {
    lift: Arc<Lift>,
    step_length: f64,
}

impl LiftModel {
    /// The lift `lift` of the robot's model, or why this backbone does not run
    /// it.
    pub fn of(lift: Lift) -> Result<Self, LiftModelError> {
        if lift.name != LIFT_NAME {
            return Err(LiftModelError::OtherName { group: lift.name });
        }
        let step_length = lift
            .step_length()
            .ok_or(LiftModelError::FewerThanTwoStates)?;
        Ok(Self {
            lift: Arc::new(lift),
            step_length,
        })
    }

    /// The lift, as the robot's model gives it, which the admission of its
    /// goals shares.
    pub fn lift(&self) -> &Arc<Lift> {
        &self.lift
    }

    /// The length of the lift's step (m), above 0: the least spacing between
    /// adjacent named states.
    pub fn step_length(&self) -> f64 {
        self.step_length
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use robot_description::RobotDescription;

    use crate::test_rig::MODEL;

    /// The lift of the platform's model, its SRDF edited by `srdf`.
    fn lift_of(srdf: impl FnOnce(&str) -> String) -> Lift {
        let model = robot_description::model(MODEL).expect("the bundled platform");
        RobotDescription::parse(model.urdf(), &srdf(model.srdf()))
            .expect("the edited description parses")
            .lift()
            .expect("the edited lift is a lift")
            .expect("the platform has a lift")
    }

    /// `srdf` with each `from` replaced by `to`, which it holds at least once.
    fn replaced(srdf: &str, from: &str, to: &str) -> String {
        assert!(srdf.contains(from), "the SRDF holds {from:?}");
        srdf.replace(from, to)
    }

    // The platform's lift runs, its step the spacing of its three named
    // states, 0.175 m.
    #[test]
    fn the_platforms_lift_runs_with_the_spacing_of_its_states_as_its_step() {
        let lift = LiftModel::of(lift_of(str::to_owned)).expect("the platform's lift");
        assert_eq!(lift.lift().name, LIFT_NAME);
        assert!((lift.step_length() - 0.175).abs() < 1e-12, "{lift:?}");
    }

    // A lift group named other than the lift's pairing slot is refused,
    // naming both.
    #[test]
    fn a_lift_group_of_another_name_is_refused_naming_both() {
        let lift = lift_of(|srdf| {
            let srdf = replaced(srdf, r#"group name="lift""#, r#"group name="column""#);
            replaced(&srdf, r#"group="lift""#, r#"group="column""#)
        });
        let refused = LiftModel::of(lift).expect_err("a lift named column");
        assert_eq!(
            refused.to_string(),
            "the robot's lift is the group column of its SRDF, and this backbone runs its lift \
             on the pairing slot lift: name the group lift"
        );
    }

    /// `srdf` without its group state `name` of the lift.
    fn without_state(srdf: &str, name: &str) -> String {
        let opening = format!(r#"<group_state name="{name}" group="lift">"#);
        let start = srdf.find(&opening).expect("the SRDF names the state");
        let closing = "</group_state>";
        let end = start + srdf[start..].find(closing).expect("the state closes") + closing.len();
        format!("{}{}", &srdf[..start], &srdf[end..])
    }

    // A lift of fewer than two named states is refused: this backbone takes
    // no step of its own.
    #[test]
    fn a_lift_of_fewer_than_two_named_states_is_refused() {
        let lift = lift_of(|srdf| without_state(&without_state(srdf, "L1175"), "L1350"));
        assert_eq!(lift.named_states.as_slice().len(), 1, "{lift:?}");
        assert_eq!(
            LiftModel::of(lift).expect_err("a lift of one state"),
            LiftModelError::FewerThanTwoStates
        );
    }
}
