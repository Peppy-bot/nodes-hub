//! The robot the node runs on (criterion 7): a model whose arms or whose body
//! are not the platform's ends the node at start, naming the models it runs.

mod helpers;
use helpers::{MODEL, Rig};

/// The node, told the robot's model `model` by its initializer: the refusal
/// that ends it.
async fn refusal_of(model: &str) -> String {
    let (rig, _pairings) = Rig::boot_unnamed().await;
    rig.identify_as(model).await;
    let refusal = rig.ended_by().await;
    rig.shutdown().await;
    refusal
}

// botshare's base alone, of no arms, ends the node by its arms, naming the
// platform.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn botshares_base_ends_the_node_naming_the_platform() {
    let refusal = refusal_of("botshare_base").await;
    assert!(
        refusal
            .starts_with("the model the robot's initializer serves: model botshare_base describes")
            && refusal.ends_with(&format!("the models of that shape are \"{MODEL}\"")),
        "{refusal}"
    );
}

// An OpenArm on its table ends the node by its body, naming the platform.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_openarm_ends_the_node_by_its_body_naming_the_platform() {
    for model in ["openarm_v1", "openarm_v2"] {
        let refusal = refusal_of(model).await;
        assert!(
            refusal.starts_with(&format!(
                "the model the robot's initializer serves: model {model} stands on"
            )) && refusal.ends_with(&format!("the models it runs are \"{MODEL}\"")),
            "{refusal}"
        );
    }
}
