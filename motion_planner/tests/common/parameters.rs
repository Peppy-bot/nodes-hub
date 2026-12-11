//! The parameters the OpenArm v2 launchers give the planner, as their motion_planner
//! fragment sets them, and the default of the one they leave out. The harness tests reach this file as `common::parameters`, and the
//! node's own tests as `config::launched`.

use peppygen::Parameters;

/// The parameters the OpenArm v2 launchers give the planner.
pub fn parameters() -> Parameters {
    Parameters {
        cache_window_s: 10.0,
        goal_samples: 10,
        map_max_x_m: 0.66,
        map_max_y_m: 0.82,
        map_max_z_m: 1.36,
        map_min_x_m: -0.66,
        map_min_y_m: -0.82,
        map_min_z_m: 0.04,
        lookup_timeout_s: 0.1,
        max_iterations: 20_000,
        max_range_m: 1.36,
        max_update_rate_hz: 5.0,
        // The OpenArm launcher ships 0.01. These cases are drawn at 0.04: node.rs's
        // a_path_keeps_clear_of_the_other_arm_where_it_was_measured and
        // an_arm_that_stays_at_its_start_beside_a_moving_one_is_not_checked stand the
        // arms between 0.01 and 0.04 apart, which a check at 0.01 passes.
        min_clearance_m: 0.04,
        occupancy_map_rate_hz: 1.0,
        padding_offset_m: 0.04,
        padding_scale: 1.0,
        planning_attempts: 1,
        start_tolerance_rad: 0.05,
        voxel_size_m: 0.02,
    }
}
