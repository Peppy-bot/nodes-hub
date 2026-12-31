use std::sync::Arc;
use std::time::Duration;

use control_core::asking;
use peppygen::NodeRunner;
use peppygen::consumed_services::robot_identity::{get_description, get_identity};
use robot_description::{Driven, DrivenModels};
use srs_model::ARM_DOF;

use crate::node::NodeError;
use arm_control_core::robot::{ARMS, LIMBS};

const ANSWER_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Debug)]
struct Answer {
    model: String,
    digest: String,
}

pub async fn identify(
    runner: &Arc<NodeRunner>,
) -> Option<Result<Driven<ARM_DOF, ARMS>, NodeError>> {
    let asker = runner.clone();
    let answer = asking::ask(
        "robot_identity",
        runner.cancellation_token().cancelled(),
        async move || ask(&asker).await,
    )
    .await?;
    Some(driven_by(answer))
}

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

fn driven_by(answer: Answer) -> Result<Driven<ARM_DOF, ARMS>, NodeError> {
    const MODELS: DrivenModels<(), 1> = DrivenModels::new([("botshare_openarm_v2", ())]);
    let (model, ()) = MODELS
        .model(&answer.model)
        .map_err(|e| NodeError::Model(e.into()))?;
    model.hold_digest(&answer.digest)?;
    LIMBS
        .model(model.id())
        .map_err(|e| NodeError::Model(e.into()))
}
