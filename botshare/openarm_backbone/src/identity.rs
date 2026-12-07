//! The robot the backbone drives, as its initializer names it: the initializer answers
//! the robot's model on robot_identity's `get_identity` and serves the description of
//! that model on `get_description`. The backbone drives the bundled model the
//! initializer names when its arms are the ones this node drives on a lift on a
//! differential base ([`LIMBS`]), its URDF gives the base this node drives
//! (base_control_core's model), and its lift is one this node runs ([`LiftModel`]); it
//! holds the description's digest to the digest of the bundled description it was built
//! with, so every part is modeled from the URDF the rest of the robot reads. The
//! backbone asks after its setup has returned, since its initializer may start after
//! it, and asks until the initializer answers.

use std::sync::Arc;
use std::time::{Duration, SystemTime};

use arm_control_core::lift::LiftModel;
use arm_control_core::robot::ARMS;
use base_control_core::config::{BaseConfig, BaseParameters};
use control_core::asking;
use peppygen::NodeRunner;
use peppygen::consumed_services::robot_identity::{get_description, get_identity};
use robot_description::{Body, Driven, NodeArms, TWO_ARM_LIMBS};
use srs_model::ARM_DOF;

use crate::lift::LIFT_NAME;
use crate::node::NodeError;

/// This backbone's arms, arm_control_core's on a lift on a differential base, as
/// botshare's platform carries them.
const LIMBS: NodeArms<ARM_DOF, ARMS> =
    NodeArms::new(TWO_ARM_LIMBS, &[Body::LiftOnDifferentialBase]);

/// How long the initializer may take to answer each question: the description carries
/// the collision meshes.
const ANSWER_TIMEOUT: Duration = Duration::from_secs(10);

/// What the initializer answers: the robot's model id and the digest of the
/// description it serves.
struct Answer {
    model: String,
    digest: String,
}

/// The robot of a bundled model this backbone drives: the model with its arms, its
/// base configured by the node's parameters, and its lift.
#[derive(Debug)]
pub struct Identified {
    pub driven: Driven<ARM_DOF, ARMS>,
    pub base: BaseConfig,
    pub lift: LiftModel,
}

/// The robot of the bundled model the robot's initializer names, its base configured
/// by `parameters` for a node started at `started` on the wall clock, or `None` once
/// the node is cancelled before the initializer answers: refused when this node does
/// not drive the model's arms or body, naming the models it drives, when the model's
/// URDF gives no differential base or its lift is none this node runs, and when the
/// initializer serves another description of the model.
pub async fn identify(
    runner: &Arc<NodeRunner>,
    parameters: &BaseParameters,
    started: SystemTime,
) -> Option<Result<Identified, NodeError>> {
    let asker = runner.clone();
    let answer = asking::ask(
        "robot_identity",
        runner.cancellation_token().cancelled(),
        async move || ask(&asker).await,
    )
    .await?;
    Some(driven_by(answer, parameters, started))
}

/// One ask of the robot's model and of the digest of its description.
async fn ask(runner: &NodeRunner) -> peppygen::Result<Answer> {
    let model = get_identity::poll(runner, get_identity::bound_producer(runner), ANSWER_TIMEOUT)
        .await?
        .data
        .model;
    let digest = get_description::poll(
        runner,
        get_description::bound_producer(runner),
        ANSWER_TIMEOUT,
    )
    .await?
    .data
    .digest;
    Ok(Answer { model, digest })
}

/// The robot of the bundled model `answer` names, held to this node's arms on their
/// body, its base, its lift and the description `answer` describes, for a node started
/// at `started`.
fn driven_by(
    answer: Answer,
    parameters: &BaseParameters,
    started: SystemTime,
) -> Result<Identified, NodeError> {
    let driven = LIMBS
        .model(&answer.model)
        .map_err(|undriven| NodeError::Model(undriven.into()))?;
    let base = parameters.configure(&answer.model, started)?;
    let lift = driven
        .description()
        .lift()
        .ok()
        .flatten()
        .expect("a model of arms on a lift on a differential base has a lift");
    let lift = LiftModel::of(lift, LIFT_NAME)?;
    driven.model().hold_digest(&answer.digest)?;
    Ok(Identified { driven, base, lift })
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::config::base_params;
    use crate::test_support::{MODEL, params};

    fn parameters() -> BaseParameters {
        BaseParameters::parse(&base_params(&params())).expect("the rig's parameters")
    }

    /// The robot of the bundled model `answer` names, for a node started at the epoch.
    fn robot_of(answer: Answer) -> Result<Identified, NodeError> {
        driven_by(answer, &parameters(), SystemTime::UNIX_EPOCH)
    }

    /// The answer of the initializer of `model`, built with this node's libraries.
    fn answer_of(model: &str) -> Answer {
        Answer {
            model: model.to_owned(),
            digest: robot_description::model(model)
                .expect("a bundled model")
                .digest()
                .to_owned(),
        }
    }

    /// The refusal of the model the robot's initializer serves, as its source gives it.
    fn model_refusal(refused: &NodeError) -> String {
        assert_eq!(
            refused.to_string(),
            "the model the robot's initializer serves"
        );
        std::error::Error::source(refused)
            .expect("the model's refusal")
            .to_string()
    }

    // botshare's platform drives the backbone: its arms, its base and its lift.
    #[test]
    fn botshares_platform_drives_the_backbone() {
        let robot = robot_of(answer_of(MODEL)).expect("the platform drives the backbone");
        assert_eq!(robot.driven.model().id(), MODEL);
        assert_eq!(robot.base.model.id(), MODEL);
        assert_eq!(robot.lift.lift().joint, "lift_joint");
    }

    // botshare's base alone has no arms, and is refused by them, naming the platform.
    #[test]
    fn botshares_base_is_refused_by_its_arms_naming_the_platform() {
        let refused = robot_of(answer_of("botshare_base")).expect_err("a base of no arms");
        assert!(
            matches!(
                &refused,
                NodeError::Model(arm_control_core::robot::ModelError::Undriven(
                    robot_description::UndrivenModel::OtherArms { .. }
                ))
            ),
            "{refused:?}"
        );
        let model = model_refusal(&refused);
        assert!(
            model.starts_with("model botshare_base describes")
                && model.ends_with("the models of that shape are \"botshare_openarm_v2\""),
            "{model}"
        );
    }

    // An OpenArm stands on a fixed body, and is refused by it, naming the platform.
    #[test]
    fn an_openarm_is_refused_by_its_body_naming_the_platform() {
        for model in ["openarm_v1", "openarm_v2"] {
            let refused = robot_of(answer_of(model)).expect_err("an OpenArm on its table");
            assert!(
                matches!(
                    &refused,
                    NodeError::Model(arm_control_core::robot::ModelError::Undriven(
                        robot_description::UndrivenModel::OtherBody { .. }
                    ))
                ),
                "{model}: {refused:?}"
            );
            let refusal = model_refusal(&refused);
            assert!(
                refusal.starts_with(&format!("model {model} stands on"))
                    && refusal.ends_with("the models it runs are \"botshare_openarm_v2\""),
                "{refusal}"
            );
        }
    }

    // An initializer that serves another build of the model's description is refused,
    // naming both digests and what to rebuild.
    #[test]
    fn another_description_of_the_model_is_refused_naming_both_digests() {
        let other = "0".repeat(64);
        let built = answer_of(MODEL).digest;
        let refused = robot_of(Answer {
            model: MODEL.to_owned(),
            digest: other.clone(),
        })
        .expect_err("another description is refused")
        .to_string();
        assert_eq!(
            refused,
            format!(
                "the robot's initializer serves the description {other} of {MODEL}, and this \
                 backbone was built with {built}: build the backbone and the initializer from \
                 one public-peppy-libs commit"
            )
        );
    }
}
