//! Placing a value in the robot's tree from a handler the generated code calls
//! synchronously.

use control_core::geometry::{Placed, Stamped};
use control_core::robot_tree::{PlaceError, PlacedValue, Placer};
use control_core::sync::wait_for;
use peppylib::runtime::CancellationToken;

/// Why a value has no place once the node stops.
pub const NODE_STOPS: &str = "the backbone stops";

/// [`Placer::place`], waiting in place on the runtime until `stopped` is
/// cancelled, which gives `None`: on a simulation clock that stands still,
/// only the node's stop ends the wait for a place the tree does not hold, as
/// in tf2_ros's `canTransform`, which waits while `rclcpp::ok()`.
pub fn place_until<T: Placed>(
    stopped: &CancellationToken,
    placer: &Placer,
    stamped: &Stamped<T>,
) -> Option<Result<PlacedValue<T>, PlaceError>> {
    wait_for(async {
        tokio::select! {
            biased;
            placed = placer.place(stamped) => Some(placed),
            () = stopped.cancelled() => None,
        }
    })
}
