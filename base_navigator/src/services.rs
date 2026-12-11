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
use std::time::{Duration, SystemTime};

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
/// grid a plan in that frame reads, as a compute_path builds it; or why it
/// gives none.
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
    let timestamp = wire_from_ns(clock::now_ns(&shared.clock));
    build()
        .and_then(|grid| grid_response(grid, request.frame.name(), timestamp))
        .map_err(|why| NavigationFailure::new(FailureKind::AttemptFailed.into(), why))
}

/// get_grid's answer of `grid` in `frame` at `timestamp`: the costs the
/// planner reads of it, row by row from its least corner; or why it gives
/// none.
fn grid_response(
    grid: PlanGrid,
    frame: &str,
    timestamp: SystemTime,
) -> Result<get_grid::Response, String> {
    let costs = grid.costs()?.read;
    let geometry = costs.geometry();
    let [x_min, y_min] = geometry.origin();
    let cell = geometry.resolution_m();
    Ok(get_grid::Response {
        frame: frame.to_string(),
        timestamp,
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

#[cfg(test)]
mod tests {
    use super::*;

    use navigation_core::grid::LETHAL;
    use navigation_core::zones::{Zone, ZoneKind, ZonePolygon};

    use crate::planning::tests::walled_layers;

    // get_grid gives, cell for cell, the costs the planner reads of the same
    // layers, their keepout cells lethal, placed by the plan's lattice.
    #[test]
    fn get_grid_gives_the_costs_the_planner_reads() {
        let zone = || {
            vec![Zone {
                name: "box".to_string(),
                kind: ZoneKind::Keepout,
                polygon: ZonePolygon::parse(&[[2.5, 2.0], [3.0, 2.0], [3.0, 2.5], [2.5, 2.5]])
                    .expect("a square"),
            }]
        };
        let read = PlanGrid::Map(Box::new(walled_layers(zone())))
            .costs()
            .expect("the plan's costs")
            .read;
        let answer = grid_response(
            PlanGrid::Map(Box::new(walled_layers(zone()))),
            "map",
            SystemTime::UNIX_EPOCH,
        )
        .expect("an answer");
        assert_eq!(answer.costs, read.costs(), "cell for cell");
        let geometry = read.geometry();
        assert_eq!(
            (answer.columns, answer.rows, answer.cell_size_m),
            (
                geometry.size_x(),
                geometry.size_y(),
                geometry.resolution_m()
            )
        );
        let at = |[x, y]: [f64; 2]| {
            let [x_min, _, y_min, _] = answer.extent;
            let column = ((x - x_min) / answer.cell_size_m) as u32;
            let row = ((y - y_min) / answer.cell_size_m) as u32;
            answer.costs[(row * answer.columns + column) as usize]
        };
        assert_eq!(at([2.75, 2.25]), LETHAL, "a keepout cell");
    }
}
