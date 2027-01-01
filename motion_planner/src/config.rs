//! The node's parameters, parsed once at start: a parameter outside its range stops the
//! node with a message that names it and the range.

use std::collections::BTreeMap;
use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::time::Duration;

use control_core::non_negative_finite::NonNegativeFinite;
use control_core::positive_finite::PositiveFinite;
use control_core::time::{DurationError, duration_from_secs, wait_from_secs};
use motion_planning_core::{Clearances, LinkClearance};
use occupancy_map::Bounds;
use peppygen::Parameters;

/// The parameters of the lowest and of the highest corner of the map's box, along x, y
/// and z of the robot frame.
const MAP_MIN: [&str; 3] = ["map_min_x_m", "map_min_y_m", "map_min_z_m"];
const MAP_MAX: [&str; 3] = ["map_max_x_m", "map_max_y_m", "map_max_z_m"];

/// The settings of the mesh filter that the node's parameters give: the shadow threshold,
/// and the padding's offset and scale, in meters, the scale in units of
/// 0.125 / (525 * 0.075) per square meter of depth. The clipping planes come from the
/// depths the depth camera reports (`MeshFilterSettings::for_depth_range`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshFilterParameters {
    pub shadow_threshold: NonNegativeFinite,
    pub padding_offset: NonNegativeFinite,
    pub padding_scale: NonNegativeFinite,
}

/// How plans and checks count the voxels of the map's box that no ray of the depth camera
/// has reached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnseenSpace {
    /// Free: nothing to keep clear of.
    Free,
    /// Occupied, but where the robot shows it clear (`known_free`).
    Occupied,
}

/// What plans and checks count of the space no ray has reached, from the node's parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct KnownFreeParameters {
    pub unseen_space: UnseenSpace,
    /// Each arm's known-free joint path, by the arm's name: its joint positions, in order.
    pub joint_paths: BTreeMap<String, Vec<Vec<f64>>>,
    /// The boxes known to be clear, each its lowest and its highest corner in the robot
    /// frame (m).
    pub boxes: Vec<[[f64; 3]; 2]>,
    /// How far above the highest voxel seen in its column unseen space counts free (m).
    pub free_above_seen_m: f64,
    /// How far ahead along the camera's forward direction a column the camera has not seen
    /// down to a surface looks for a top face to take the band of, under its view (m).
    pub top_under_view_m: f64,
}

/// The planner's settings, from the node's parameters.
pub struct Config {
    pub world_clearance_m: f64,
    pub self_clearance_m: f64,
    pub start_tolerance: PositiveFinite,
    /// How the map draws the robot and the objects into a depth frame's image, and labels
    /// the frame's points against them, between the depths the depth camera reports.
    pub mesh_filter: MeshFilterParameters,
    pub voxel_size: PositiveFinite,
    pub bounds: Bounds,
    pub max_range_m: PositiveFinite,
    /// The least time between two depth frames the map takes in.
    pub frame_interval: Duration,
    /// The time between two messages of occupancy_map.
    pub map_interval: Duration,
    /// How long the robot's tree keeps each moving transform's stamps, counted back from
    /// the newest stamp of its child frame.
    pub cache_window: Duration,
    /// How long a goal, a request or an object waits for the robot's tree to place it at its
    /// timestamp with a publisher of the tree bound, and a depth frame for the tree to place the
    /// camera at its stamp.
    pub lookup_timeout: Duration,
    pub goal_samples: NonZeroUsize,
    pub max_iterations: NonZeroU64,
    pub planning_attempts: NonZeroU32,
    pub known_free: KnownFreeParameters,
}

/// A parameter outside its range.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("{name} is {value}; {rule}")]
    Parameter {
        name: &'static str,
        value: String,
        rule: String,
    },
    /// A duration parameter refused by control_core's parse of seconds.
    #[error("{name} {error}")]
    Duration {
        name: &'static str,
        error: DurationError,
    },
}

fn refuse<T>(
    name: &'static str,
    value: impl ToString,
    rule: impl Into<String>,
) -> Result<T, ConfigError> {
    Err(ConfigError::Parameter {
        name,
        value: value.to_string(),
        rule: rule.into(),
    })
}

fn distance(name: &'static str, value: f64) -> Result<NonNegativeFinite, ConfigError> {
    NonNegativeFinite::parse(value)
        .or_else(|_| refuse(name, value, "it is a finite distance of 0 or more (m)"))
}

fn non_negative(name: &'static str, value: f64) -> Result<NonNegativeFinite, ConfigError> {
    NonNegativeFinite::parse(value)
        .or_else(|_| refuse(name, value, "it is a finite number of 0 or more"))
}

fn positive(name: &'static str, value: f64) -> Result<PositiveFinite, ConfigError> {
    PositiveFinite::parse(value)
        .or_else(|_| refuse(name, value, "it is a finite number more than 0"))
}

fn at_least_one<T>(name: &'static str, value: Option<T>) -> Result<T, ConfigError> {
    value.map_or_else(|| refuse(name, 0, "it is 1 or more"), Ok)
}

/// The time between two events at `name`, a rate a second: refused unless the rate is a
/// finite number above 0 whose interval is at least 1 ns and fits the clock.
fn interval(name: &'static str, rate_hz: f64) -> Result<Duration, ConfigError> {
    let rate = positive(name, rate_hz)?;
    Duration::try_from_secs_f64(1.0 / rate.get())
        .ok()
        .filter(|interval| !interval.is_zero())
        .map_or_else(
            || {
                refuse(
                    name,
                    rate.get(),
                    format!(
                        "it is more than 0 and its interval, 1 / {name} s, is at least 1 ns and \
                         fits the clock"
                    ),
                )
            },
            Ok,
        )
}

/// A parse of seconds into a duration, refused naming the parameter `name`.
fn seconds_of(
    name: &'static str,
    seconds: f64,
    parse: fn(f64) -> Result<Duration, DurationError>,
) -> Result<Duration, ConfigError> {
    parse(seconds).map_err(|error| ConfigError::Duration { name, error })
}

/// How plans and checks count unseen space, as `unseen_space` names it.
fn unseen_space(value: &str) -> Result<UnseenSpace, ConfigError> {
    match value {
        "free" => Ok(UnseenSpace::Free),
        "occupied" => Ok(UnseenSpace::Occupied),
        _ => refuse(
            "unseen_space",
            format!("{value:?}"),
            "it is \"free\" or \"occupied\"",
        ),
    }
}

/// The known-free joint paths `value` gives: none when it is empty, else a JSON object from
/// an arm's name to a list of its joint positions, each a list of numbers. The robot's model
/// checks the names and the joint counts at start.
fn joint_paths(value: &str) -> Result<BTreeMap<String, Vec<Vec<f64>>>, ConfigError> {
    if value.trim().is_empty() {
        return Ok(BTreeMap::new());
    }
    serde_json::from_str(value).or_else(|error| {
        refuse(
            "known_free_joint_paths",
            value,
            format!(
                "it is empty, or a JSON object from an arm's name to a list of its joint \
                 positions, each a list of numbers: {error}"
            ),
        )
    })
}

/// The known-free boxes `value` gives: none when it is empty, else a JSON list of boxes,
/// each its lowest and its highest corner, none of the lowest's coordinates above the
/// highest's.
fn known_free_boxes(value: &str) -> Result<Vec<[[f64; 3]; 2]>, ConfigError> {
    if value.trim().is_empty() {
        return Ok(Vec::new());
    }
    let rule = "it is empty, or a JSON list of boxes, each its lowest and its highest corner, \
                [[x_min, y_min, z_min], [x_max, y_max, z_max]] (m), each minimum at or below \
                its maximum";
    let boxes: Vec<[[f64; 3]; 2]> = serde_json::from_str(value)
        .or_else(|error| refuse("known_free_boxes", value, format!("{rule}: {error}")))?;
    if boxes
        .iter()
        .any(|[min, max]| (0..3).any(|axis| min[axis] > max[axis]))
    {
        return refuse("known_free_boxes", value, rule);
    }
    Ok(boxes)
}

/// The map's box from its lowest and its highest corner: each coordinate finite, and
/// each of the lowest below the highest's.
fn map_bounds(min: [f64; 3], max: [f64; 3]) -> Result<Bounds, ConfigError> {
    for axis in 0..3 {
        if !min[axis].is_finite() {
            return refuse(MAP_MIN[axis], min[axis], "it is a finite number (m)");
        }
        if !max[axis].is_finite() {
            return refuse(MAP_MAX[axis], max[axis], "it is a finite number (m)");
        }
        if min[axis] >= max[axis] {
            return refuse(
                MAP_MIN[axis],
                min[axis],
                format!("it is below {}, {} (m)", MAP_MAX[axis], max[axis]),
            );
        }
    }
    Ok(Bounds { min, max })
}

impl Config {
    pub fn clearances<'a>(&self, links: &'a [LinkClearance]) -> Clearances<'a> {
        Clearances {
            world: self.world_clearance_m,
            own: self.self_clearance_m,
            links,
        }
    }

    pub fn parse(params: &Parameters) -> Result<Self, ConfigError> {
        let mesh_filter = MeshFilterParameters {
            shadow_threshold: distance("shadow_threshold_m", params.shadow_threshold_m)?,
            padding_offset: distance("padding_offset_m", params.padding_offset_m)?,
            padding_scale: non_negative("padding_scale", params.padding_scale)?,
        };
        let bounds = map_bounds(
            [params.map_min_x_m, params.map_min_y_m, params.map_min_z_m],
            [params.map_max_x_m, params.map_max_y_m, params.map_max_z_m],
        )?;
        let frame_interval = interval("max_update_rate_hz", params.max_update_rate_hz)?;
        let map_interval = interval("occupancy_map_rate_hz", params.occupancy_map_rate_hz)?;
        Ok(Self {
            world_clearance_m: distance("world_clearance_m", params.world_clearance_m)?.get(),
            self_clearance_m: distance("self_clearance_m", params.self_clearance_m)?.get(),
            start_tolerance: positive("start_tolerance_rad", params.start_tolerance_rad)?,
            mesh_filter,
            voxel_size: positive("voxel_size_m", params.voxel_size_m)?,
            bounds,
            max_range_m: positive("max_range_m", params.max_range_m)?,
            frame_interval,
            map_interval,
            cache_window: seconds_of("cache_window_s", params.cache_window_s, duration_from_secs)?,
            lookup_timeout: seconds_of(
                "lookup_timeout_s",
                params.lookup_timeout_s,
                wait_from_secs,
            )?,
            goal_samples: at_least_one(
                "goal_samples",
                NonZeroUsize::new(params.goal_samples as usize),
            )?,
            max_iterations: at_least_one("max_iterations", NonZeroU64::new(params.max_iterations))?,
            planning_attempts: at_least_one(
                "planning_attempts",
                NonZeroU32::new(params.planning_attempts),
            )?,
            known_free: KnownFreeParameters {
                unseen_space: unseen_space(&params.unseen_space)?,
                joint_paths: joint_paths(&params.known_free_joint_paths)?,
                boxes: known_free_boxes(&params.known_free_boxes)?,
                free_above_seen_m: distance("free_above_seen_m", params.free_above_seen_m)?.get(),
                top_under_view_m: distance("top_under_view_m", params.top_under_view_m)?.get(),
            },
        })
    }
}

/// The parameters the OpenArm v2 launchers give the planner, the same file the harness
/// tests reach as `common::parameters`.
#[cfg(test)]
#[path = "../tests/common/parameters.rs"]
mod launched;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) use super::launched::parameters;

    fn refused(params: Parameters) -> String {
        Config::parse(&params).err().expect("a refusal").to_string()
    }

    /// The mesh filter's settings of the shadow threshold `shadow`, and the padding's
    /// `offset` and `scale`.
    fn mesh_filter(shadow: f64, offset: f64, scale: f64) -> MeshFilterParameters {
        let non_negative = |value| NonNegativeFinite::parse(value).expect("0 or more");
        MeshFilterParameters {
            shadow_threshold: non_negative(shadow),
            padding_offset: non_negative(offset),
            padding_scale: non_negative(scale),
        }
    }

    // The launchers' parameters parse: the map's box, a frame interval of a fifth of a
    // second, a second between two messages of the map, the attempts, and the mesh
    // filter's settings: the launchers' padding offset, a shadow threshold of that offset
    // plus MoveIt's depth image updater's 0.04 m, and MoveIt's padding scale.
    #[test]
    fn the_launchers_parameters_parse() {
        let config = Config::parse(&parameters()).expect("a config");
        assert_eq!(config.bounds.min, [-0.66, -0.82, 0.04]);
        assert_eq!(config.bounds.max, [0.66, 0.82, 1.36]);
        assert_eq!(config.frame_interval, Duration::from_millis(200));
        assert_eq!(config.map_interval, Duration::from_secs(1));
        assert_eq!(config.planning_attempts.get(), 1);
        assert_eq!(config.start_tolerance.get(), 0.05);
        assert_eq!(config.cache_window, Duration::from_secs(10));
        assert_eq!(config.lookup_timeout, Duration::from_millis(100));
        assert_eq!(config.mesh_filter, mesh_filter(0.1, 0.06, 0.0));
    }

    // The cache window is above 0, and a depth frame's wait for the robot's tree 0 or
    // above, 0 waiting for nothing and a wait longer than the clock holds the longest one;
    // each refusal names the parameter in control_core's words.
    #[test]
    fn the_cache_window_is_above_0_and_the_lookup_timeout_0_or_above() {
        for window in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e-12] {
            let refused_window = refused(Parameters {
                cache_window_s: window,
                ..parameters()
            });
            let error = duration_from_secs(window).expect_err("a window refused");
            assert_eq!(refused_window, format!("cache_window_s {error}"));
        }
        for timeout in [-0.1, f64::NAN, f64::INFINITY] {
            let refused_timeout = refused(Parameters {
                lookup_timeout_s: timeout,
                ..parameters()
            });
            assert_eq!(
                refused_timeout,
                format!(
                    "lookup_timeout_s must be a finite number of seconds, 0 or more, got {timeout}"
                )
            );
        }
        let wait = |lookup_timeout_s| {
            Config::parse(&Parameters {
                lookup_timeout_s,
                ..parameters()
            })
            .expect("a lookup timeout taken")
            .lookup_timeout
        };
        assert_eq!(wait(0.0), Duration::ZERO);
        assert_eq!(wait(f64::MAX), Duration::MAX);
    }

    // The mesh filter takes the shadow threshold and the padding's offset and scale at 0 or
    // more; each refusal names the parameter and what to give.
    #[test]
    fn the_mesh_filter_takes_its_threshold_and_padding_in_range() {
        let none = Parameters {
            shadow_threshold_m: 0.0,
            padding_offset_m: 0.0,
            padding_scale: 0.0,
            ..parameters()
        };
        let config = Config::parse(&none).expect("a filter that grows nothing");
        assert_eq!(config.mesh_filter, mesh_filter(0.0, 0.0, 0.0));
        for value in [-0.01, f64::NAN, f64::INFINITY] {
            let shadow = Parameters {
                shadow_threshold_m: value,
                ..parameters()
            };
            assert_eq!(
                refused(shadow),
                format!("shadow_threshold_m is {value}; it is a finite distance of 0 or more (m)")
            );
            let offset = Parameters {
                padding_offset_m: value,
                ..parameters()
            };
            assert_eq!(
                refused(offset),
                format!("padding_offset_m is {value}; it is a finite distance of 0 or more (m)")
            );
            let scale = Parameters {
                padding_scale: value,
                ..parameters()
            };
            assert_eq!(
                refused(scale),
                format!("padding_scale is {value}; it is a finite number of 0 or more")
            );
        }
    }

    // Unseen space counts free unless the parameters say occupied; the known-free paths
    // parse from a JSON object of each arm's joint positions, and the band above the seen
    // voxels is 0 or more. Each refusal names the parameter and what it takes.
    #[test]
    fn unseen_space_and_its_known_free_space_parse() {
        let config = Config::parse(&parameters()).expect("a config");
        assert_eq!(
            config.known_free,
            KnownFreeParameters {
                unseen_space: UnseenSpace::Free,
                joint_paths: BTreeMap::new(),
                boxes: Vec::new(),
                free_above_seen_m: 0.0,
                top_under_view_m: 0.0,
            }
        );
        let occupied = Config::parse(&Parameters {
            unseen_space: "occupied".to_string(),
            known_free_joint_paths: r#"{"left_arm": [[0, 1], [0.5, -1]], "right_arm": []}"#
                .to_string(),
            known_free_boxes: "[[[-0.3, -0.4, 0.45], [0.06, 0.4, 0.95]]]".to_string(),
            free_above_seen_m: 0.1,
            top_under_view_m: 0.08,
            ..parameters()
        })
        .expect("a config");
        assert_eq!(
            occupied.known_free,
            KnownFreeParameters {
                unseen_space: UnseenSpace::Occupied,
                joint_paths: BTreeMap::from([
                    (
                        "left_arm".to_string(),
                        vec![vec![0.0, 1.0], vec![0.5, -1.0]]
                    ),
                    ("right_arm".to_string(), Vec::new()),
                ]),
                boxes: vec![[[-0.3, -0.4, 0.45], [0.06, 0.4, 0.95]]],
                free_above_seen_m: 0.1,
                top_under_view_m: 0.08,
            }
        );
        let unknown = Parameters {
            unseen_space: "unknown".to_string(),
            ..parameters()
        };
        assert_eq!(
            refused(unknown),
            r#"unseen_space is "unknown"; it is "free" or "occupied""#
        );
        for malformed in [
            "[1, 2]",
            r#"{"left_arm": [1]}"#,
            r#"{"left_arm": [["a"]]}"#,
            "{",
        ] {
            let refusal = refused(Parameters {
                known_free_joint_paths: malformed.to_string(),
                ..parameters()
            });
            assert!(
                refusal.starts_with(&format!(
                    "known_free_joint_paths is {malformed}; it is empty, or a JSON object from \
                     an arm's name to a list of its joint positions, each a list of numbers: "
                )),
                "{refusal}"
            );
        }
        for malformed in [
            "[[0, 0, 0], [1, 1, 1]]",
            "[[[0, 0], [1, 1]]]",
            r#"[[["a", 0, 0], [1, 1, 1]]]"#,
            "[[[0, 0, 0.5], [1, 1, 0.4]]]",
        ] {
            let refusal = refused(Parameters {
                known_free_boxes: malformed.to_string(),
                ..parameters()
            });
            assert!(
                refusal.starts_with(&format!(
                    "known_free_boxes is {malformed}; it is empty, or a JSON list of boxes, \
                     each its lowest and its highest corner, [[x_min, y_min, z_min], \
                     [x_max, y_max, z_max]] (m), each minimum at or below its maximum"
                )),
                "{refusal}"
            );
        }
        let below = Parameters {
            free_above_seen_m: -0.1,
            ..parameters()
        };
        assert_eq!(
            refused(below),
            "free_above_seen_m is -0.1; it is a finite distance of 0 or more (m)"
        );
        let behind = Parameters {
            top_under_view_m: -0.1,
            ..parameters()
        };
        assert_eq!(
            refused(behind),
            "top_under_view_m is -0.1; it is a finite distance of 0 or more (m)"
        );
    }

    // Each parameter outside its range stops the node with a message that names it and
    // says what it takes.
    #[test]
    fn a_parameter_outside_its_range_is_named() {
        let flat = Parameters {
            map_max_z_m: 0.0,
            ..parameters()
        };
        assert_eq!(
            refused(flat),
            "map_min_z_m is 0.04; it is below map_max_z_m, 0 (m)"
        );
        let endless = Parameters {
            map_max_x_m: f64::INFINITY,
            ..parameters()
        };
        assert_eq!(
            refused(endless),
            "map_max_x_m is inf; it is a finite number (m)"
        );
        let none = Parameters {
            goal_samples: 0,
            ..parameters()
        };
        assert_eq!(refused(none), "goal_samples is 0; it is 1 or more");
        let no_attempt = Parameters {
            planning_attempts: 0,
            ..parameters()
        };
        assert_eq!(
            refused(no_attempt),
            "planning_attempts is 0; it is 1 or more"
        );
        let negative = Parameters {
            world_clearance_m: -0.01,
            ..parameters()
        };
        assert_eq!(
            refused(negative),
            "world_clearance_m is -0.01; it is a finite distance of 0 or more (m)"
        );
        assert_eq!(
            refused(Parameters {
                self_clearance_m: f64::NAN,
                ..parameters()
            }),
            "self_clearance_m is NaN; it is a finite distance of 0 or more (m)"
        );
        let exact = Parameters {
            start_tolerance_rad: 0.0,
            ..parameters()
        };
        assert_eq!(
            refused(exact),
            "start_tolerance_rad is 0; it is a finite number more than 0"
        );
        let still = Parameters {
            max_update_rate_hz: 0.0,
            ..parameters()
        };
        assert_eq!(
            refused(still),
            "max_update_rate_hz is 0; it is a finite number more than 0"
        );
        let glacial = Parameters {
            max_update_rate_hz: 1e-20,
            ..parameters()
        };
        assert_eq!(
            refused(glacial),
            "max_update_rate_hz is 0.00000000000000000001; it is more than 0 and its \
             interval, 1 / max_update_rate_hz s, is at least 1 ns and fits the clock"
        );
        let unpublished = Parameters {
            occupancy_map_rate_hz: f64::NAN,
            ..parameters()
        };
        assert_eq!(
            refused(unpublished),
            "occupancy_map_rate_hz is NaN; it is a finite number more than 0"
        );
        let rare = Parameters {
            occupancy_map_rate_hz: 1e-20,
            ..parameters()
        };
        assert_eq!(
            refused(rare),
            "occupancy_map_rate_hz is 0.00000000000000000001; it is more than 0 and its \
             interval, 1 / occupancy_map_rate_hz s, is at least 1 ns and fits the clock"
        );
        let unpaced = Parameters {
            occupancy_map_rate_hz: 1e10,
            ..parameters()
        };
        assert_eq!(
            refused(unpaced),
            "occupancy_map_rate_hz is 10000000000; it is more than 0 and its interval, 1 / \
             occupancy_map_rate_hz s, is at least 1 ns and fits the clock"
        );
    }
}
