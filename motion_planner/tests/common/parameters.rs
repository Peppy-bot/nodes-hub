//! The parameters the OpenArm v2 launchers give the planner, as their motion_planner
//! fragment sets them, and the defaults of those they leave out. The harness tests reach
//! this file as `common::parameters`, and the node's own tests as `config::launched`.

use peppygen::Parameters;

/// The parameters the OpenArm v2 launchers give the planner.
pub fn parameters() -> Parameters {
    Parameters {
        cache_window_s: 10.0,
        free_above_seen_m: 0.0,
        goal_samples: 10,
        known_free_boxes: String::new(),
        known_free_joint_paths: String::new(),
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
        world_clearance_m: 0.02,
        self_clearance_m: 0.02,
        occupancy_map_rate_hz: 1.0,
        padding_offset_m: 0.06,
        padding_scale: 0.0,
        planning_attempts: 1,
        shadow_threshold_m: 0.1,
        start_tolerance_rad: 0.05,
        top_under_view_m: 0.0,
        unseen_space: "free".to_string(),
        voxel_size_m: 0.02,
    }
}
