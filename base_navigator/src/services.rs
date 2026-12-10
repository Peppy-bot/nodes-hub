//! base_navigation's services. clear_grid hands the clearing to the control
//! loop, which empties the grid between two steps, and answers once the loop
//! took it, within a timeout; an error reply, with `attempt_failed`, says why
//! the loop did not. get_grid gives the cost grid a plan in its frame reads at
//! the time of the answer, as Nav2's GetCostmap gives its cost map stamped
//! with the time of the answer (nav2_costmap_2d
//! src/costmap_2d_publisher.cpp:292-301): in map the loaded map's layers with
//! the keepout cells of its zones, in any other frame the grid of the floor on
//! the square centered on the base, each as a compute_path in that frame plans
//! on it.

use std::sync::Arc;
use std::time::Duration;

use control_core::asking::ask_loop;
use control_core::node_clock::wire_from_ns;
use control_core::serving;
use control_core::sync::wait_for;
use peppygen::NodeRunner;
use peppygen::exposed_services::base_navigation::{clear_grid, get_grid};
use tokio::sync::{mpsc, oneshot};
use tracing::error;

use crate::admission::{Admission, GridRequest, Shared};
use crate::clock;
use crate::compute::request_plan_grid;
use crate::control::Event;
use crate::failure::{FailureKind, NavigationFailure, TargetFailure};
use crate::planning::PlanGrid;

/// How long a clearing waits for the control loop to take and answer it:
/// many steps of the slowest loop, so only a loop that stopped answering runs
/// it out.
const ANSWER_TIMEOUT: Duration = Duration::from_secs(5);

/// Serve clear_grid until the node cancels.
pub async fn serve_clear_grid(runner: Arc<NodeRunner>, events: mpsc::Sender<Event>) {
    let token = runner.cancellation_token().clone();
    serving::serve("clear_grid", token.cancelled(), || {
        clear_grid::handle_requests(&runner, |_request| {
            let (reply, answer) = oneshot::channel();
            wait_for(ask_loop(
                "control loop",
                &events,
                Event::ClearGrid { reply },
                answer,
                ANSWER_TIMEOUT,
            ))
            .inspect_err(|reason| error!("clear_grid: {reason}"))
            .map_err(|reason| {
                clear_grid::Failure::new(clear_grid::FailureKind::AttemptFailed, reason)
            })
        })
    })
    .await;
}

/// The answer of a get_grid in `request`'s frame on the node's clock now: the
/// grid a plan in that frame reads, as a compute_path builds it, its costs row
/// by row from its least corner; or why it gives none.
fn grid_answer(
    shared: &Shared,
    request: &GridRequest,
) -> Result<get_grid::Response, NavigationFailure> {
    let (_, build) = request_plan_grid(
        shared,
        &request.frame,
        &request.at.state,
        request.base.inflation.clone(),
    )?;
    let not_built =
        |why: String| NavigationFailure::new(FailureKind::ResourceUnavailable.into(), why);
    let costs = build().and_then(PlanGrid::costs).map_err(not_built)?.0;
    let geometry = costs.geometry();
    let [x_min, y_min] = geometry.origin();
    let cell = geometry.resolution_m();
    Ok(get_grid::Response {
        frame: request.frame.name().to_string(),
        timestamp: wire_from_ns(clock::now_ns(&shared.clock)),
        cell_size_m: cell,
        extent: [
            x_min,
            x_min + f64::from(geometry.size_x()) * cell,
            y_min,
            y_min + f64::from(geometry.size_y()) * cell,
        ],
        columns: geometry.size_x(),
        rows: geometry.size_y(),
        costs: costs.costs().to_vec(),
    })
}

/// Serve get_grid until the node cancels: each request checked by
/// `admission`, and its grid built and filtered on the handler's thread, off
/// the control loop.
pub async fn serve_get_grid(runner: Arc<NodeRunner>, admission: Admission) {
    let token = runner.cancellation_token().clone();
    serving::serve("get_grid", token.cancelled(), || {
        get_grid::handle_requests(&runner, |request| {
            tokio::task::block_in_place(|| {
                admission
                    .get_grid(request.data.frame.as_deref())
                    .and_then(|admitted| {
                        grid_answer(&admission.shared, &admitted).map_err(TargetFailure::from)
                    })
                    .map_err(|refusal| {
                        let (kind, message) = refusal.for_member(get_grid::FailureKind::parse);
                        get_grid::Failure::new(kind, message)
                    })
            })
        })
    })
    .await;
}
