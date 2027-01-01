use std::sync::Arc;

use control_core::robot_tree::{RobotTree, follow_moving, follow_static};
use frame_tree::{MovingMessage, Publisher, StaticMessage, TransformRecord};
use peppygen::consumed_topics::other_transforms::{static_transforms, transforms};
use peppygen::{NodeRunner, ProducerRef};

pub(crate) async fn follow_tree(
    runner: &Arc<NodeRunner>,
    tree: Arc<RobotTree>,
) -> peppygen::Result<()> {
    let mut moving = transforms::subscribe(runner).await?;
    let mut fixed = static_transforms::subscribe(runner).await?;
    let moving_stopped = runner.cancellation_token().clone();
    let fixed_stopped = moving_stopped.clone();
    tokio::spawn(follow_moving(
        tree.clone(),
        async move { moving_stopped.cancelled().await },
        async move || {
            let received = moving.next().await?;
            Ok::<_, peppygen::Error>(
                received
                    .map(|(producer, message)| (publisher_of(producer), moving_message(message))),
            )
        },
    ));
    tokio::spawn(follow_static(
        tree,
        async move { fixed_stopped.cancelled().await },
        async move || {
            let received = fixed.next().await?;
            Ok::<_, peppygen::Error>(
                received
                    .map(|(producer, message)| (publisher_of(producer), static_message(message))),
            )
        },
    ));
    Ok(())
}

fn publisher_of(producer: ProducerRef) -> Publisher {
    Publisher {
        core_node: producer.core_node,
        instance_id: producer.instance_id,
    }
}

macro_rules! records {
    ($transforms:expr) => {
        $transforms
            .into_iter()
            .map(|t| TransformRecord {
                frame: t.frame,
                child_frame: t.child_frame,
                position: t.position,
                orientation: t.orientation,
            })
            .collect()
    };
}

fn moving_message(message: transforms::Message) -> MovingMessage {
    MovingMessage {
        timestamp: message.timestamp,
        transforms: records!(message.transforms),
        start_timestamp: message.start_timestamp,
    }
}

fn static_message(message: static_transforms::Message) -> StaticMessage {
    StaticMessage {
        transforms: records!(message.transforms),
    }
}
