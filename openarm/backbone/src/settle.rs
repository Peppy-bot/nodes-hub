//! How an arm move ends: the slack and the time its goal names for its
//! settle, the gap its goal names for a contact, the verdict the move gets on
//! each tick, and how far a joint target or a grasp point still stands from
//! its target. The joint move, the joint path and the Cartesian move are
//! judged by this one rule.

use std::time::{Duration, Instant};

use control_core::positive_finite::PositiveFinite;
use srs_model::ARM_DOF;
use srs_model::JointVec;
use srs_model::nalgebra::Isometry3;

/// The slack a move's measured limb must stand within, judged from the
/// planned end of its motion on, and how long after that end it may stand
/// outside the slack before the move fails.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settle<T> {
    pub tolerance: T,
    pub timeout: Duration,
}

/// A slack around a grasp-point pose: a position (m) and an orientation (rad).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoseTolerance {
    pub position_m: f64,
    pub orientation_rad: f64,
}

/// How far the measured grasp point of an arm may stand from the grasp point
/// the arm is commanded to before its move ends on contact, as a goal's
/// `contact_gap_m` gives it: a gap in meters, or no contact check when the
/// goal leaves it out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactGap(Option<PositiveFinite>);

impl ContactGap {
    /// No contact check: the move ends by its settle alone.
    pub const NONE: Self = Self(None);

    /// The gap `gap_m` meters.
    pub fn of(gap_m: PositiveFinite) -> Self {
        Self(Some(gap_m))
    }

    /// Whether a measured grasp point `distance_m` from the commanded one
    /// stands farther than the gap allows.
    pub fn is_exceeded_by(self, distance_m: f64) -> bool {
        self.0.is_some_and(|gap_m| distance_m > gap_m.get())
    }
}

/// How a move ends on a tick.
#[derive(Debug, PartialEq)]
pub enum Verdict {
    /// The measured limb stands within the tolerance of the target.
    Settled,
    /// The measured grasp point stands farther from the commanded one than
    /// the goal's contact gap allows, and the move completes on contact.
    Contact,
    /// The timeout passed with the limb still short of the target, and the
    /// move fails with `timeout`; the message says how far and how long
    /// after the planned end.
    TimedOut(String),
}

/// Whether the settle `timeout` of a move whose motion ends at `planned_end`
/// has passed at `now`.
pub fn settle_time_passed(planned_end: Instant, timeout: Duration, now: Instant) -> bool {
    now.checked_duration_since(planned_end)
        .is_some_and(|since_end| since_end >= timeout)
}

/// Judge a move at `now` whose motion ends at `planned_end`, in the order
/// limb_motion gives its ends. Before the planned end only a contact ends
/// the move: `contact` says its grasp point stands past its contact gap.
/// From the planned end on the move is settled once `shortfall` finds
/// nothing short of the target; else it ends on contact; else it has timed
/// out once `timeout` has passed since the planned end; and it is in flight
/// otherwise. `shortfall` is asked from the planned end on.
pub fn verdict(
    shortfall: impl FnOnce() -> Option<String>,
    contact: bool,
    planned_end: Instant,
    now: Instant,
    timeout: Duration,
) -> Option<Verdict> {
    let Some(since_end) = now.checked_duration_since(planned_end) else {
        return contact.then_some(Verdict::Contact);
    };
    match shortfall() {
        None => Some(Verdict::Settled),
        Some(_) if contact => Some(Verdict::Contact),
        Some(shortfall) if settle_time_passed(planned_end, timeout, now) => {
            Some(Verdict::TimedOut(format!(
                "still {shortfall}, {:.1} s after the planned end",
                since_end.as_secs_f64()
            )))
        }
        Some(_) => None,
    }
}

/// Where `measured` stands outside `tolerances` of `target`, at the joint
/// farthest outside its own tolerance; `None` with every joint within it.
pub fn joint_shortfall(
    measured: &JointVec,
    target: &JointVec,
    tolerances: &JointVec,
) -> Option<String> {
    let (joint, error_rad) = farthest_outside(measured, target, tolerances)?;
    Some(format!(
        "{error_rad:.3} rad from the target at joint {}",
        joint + 1
    ))
}

/// The joint, counted from 0, at which `measured` stands farthest outside
/// its tolerance in `tolerances` of `target`, and how far it stands from the
/// target there; `None` with every joint within its tolerance.
pub fn farthest_outside(
    measured: &JointVec,
    target: &JointVec,
    tolerances: &JointVec,
) -> Option<(usize, f64)> {
    // Scanned last to first, so the first of equally far joints is named,
    // as the so101 backbone names it.
    (0..ARM_DOF)
        .rev()
        .map(|j| (j, (measured[j] - target[j]).abs()))
        .filter(|&(j, error_rad)| error_rad > tolerances[j])
        .max_by(|a, b| (a.1 - tolerances[a.0]).total_cmp(&(b.1 - tolerances[b.0])))
}

/// Where `measured` stands outside `tolerance` of `target`: the distance
/// between the grasp points and the angle between the orientations; `None`
/// within both.
pub fn pose_shortfall(
    measured: &Isometry3<f64>,
    target: &Isometry3<f64>,
    tolerance: &PoseTolerance,
) -> Option<String> {
    let error_m = (measured.translation.vector - target.translation.vector).norm();
    let error_rad = measured.rotation.angle_to(&target.rotation);
    (error_m > tolerance.position_m || error_rad > tolerance.orientation_rad).then(|| {
        format!(
            "{:.1} mm / {error_rad:.2} rad from the target",
            error_m * 1000.0
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::cell::Cell;

    use hegel::TestCase;
    use hegel::generators as gs;
    use srs_model::nalgebra::{Translation3, UnitQuaternion, Vector3};

    fn seconds(s: f64) -> Duration {
        Duration::from_secs_f64(s)
    }

    // The verdict follows limb_motion's order. Before the planned end only a
    // contact ends the move, and the settle is not judged. From it on the
    // move settles on nothing short of the target, else ends on contact, else
    // times out once the timeout has passed with a shortfall still standing,
    // and waits otherwise.
    #[hegel::test]
    fn the_verdict_settles_ends_on_contact_times_out_or_waits(tc: TestCase) {
        let short: bool = tc.draw(gs::booleans());
        let contact: bool = tc.draw(gs::booleans());
        let [since_end_s, timeout_s]: [f64; 2] =
            tc.draw(gs::arrays(gs::floats().min_value(-1.0).max_value(10.0)));
        let planned_end = Instant::now();
        let now = if since_end_s < 0.0 {
            planned_end - seconds(-since_end_s)
        } else {
            planned_end + seconds(since_end_s)
        };
        let shortfall = short.then(|| "8 mm / 0.02 rad from the target".to_string());
        let settle_judged = Cell::new(false);
        let judged = verdict(
            || {
                settle_judged.set(true);
                shortfall.clone()
            },
            contact,
            planned_end,
            now,
            seconds(timeout_s.max(0.0)),
        );
        assert_eq!(settle_judged.get(), now >= planned_end);
        if now < planned_end {
            assert_eq!(
                judged,
                contact.then_some(Verdict::Contact),
                "before the planned end only a contact ends the move"
            );
            return;
        }
        let timed_out = now.duration_since(planned_end) >= seconds(timeout_s.max(0.0));
        match (shortfall, contact, timed_out, judged) {
            (None, _, _, Some(Verdict::Settled)) => {}
            (Some(_), true, _, Some(Verdict::Contact)) => {}
            (Some(shortfall), false, true, Some(Verdict::TimedOut(message))) => {
                assert!(
                    message.starts_with(&format!("still {shortfall}, ")),
                    "{message}"
                );
                assert!(message.ends_with(" s after the planned end"), "{message}");
            }
            (Some(_), false, false, None) => {}
            (shortfall, contact, timed_out, judged) => {
                panic!(
                    "shortfall {shortfall:?}, contact {contact}, timed out {timed_out}: {judged:?}"
                )
            }
        }
    }

    #[test]
    fn a_contact_gap_is_exceeded_by_a_distance_past_it_alone() {
        let gap = ContactGap::of(PositiveFinite::parse(0.005).expect("a positive gap"));
        assert!(!gap.is_exceeded_by(0.0));
        assert!(!gap.is_exceeded_by(0.005), "the gap itself is allowed");
        assert!(gap.is_exceeded_by(0.0051));
        assert!(
            !ContactGap::NONE.is_exceeded_by(f64::MAX),
            "no contact check is exceeded by no distance"
        );
    }

    #[test]
    fn a_timed_out_verdict_names_the_time_since_the_planned_end() {
        let planned_end = Instant::now();
        assert_eq!(
            verdict(
                || Some("8 mm / 0.02 rad from the target".to_string()),
                false,
                planned_end,
                planned_end + seconds(2.04),
                seconds(2.0)
            ),
            Some(Verdict::TimedOut(
                "still 8 mm / 0.02 rad from the target, 2.0 s after the planned end".to_string()
            ))
        );
    }

    #[test]
    fn equally_far_joints_name_the_first() {
        let measured = [0.0; ARM_DOF];
        let target = [0.2; ARM_DOF];
        let tolerances = [0.1; ARM_DOF];
        assert_eq!(
            joint_shortfall(&measured, &target, &tolerances),
            Some("0.200 rad from the target at joint 1".to_string())
        );
    }

    // The joint shortfall is empty exactly when every joint stands within its
    // tolerance, and otherwise names a joint no other joint stands farther
    // past its own tolerance than.
    #[hegel::test]
    fn the_joint_shortfall_names_the_joint_farthest_past_its_tolerance(tc: TestCase) {
        let measured: JointVec = tc.draw(gs::arrays(gs::floats().min_value(-3.0).max_value(3.0)));
        let target: JointVec = tc.draw(gs::arrays(gs::floats().min_value(-3.0).max_value(3.0)));
        let tolerances: JointVec = tc.draw(gs::arrays(gs::floats().min_value(1e-3).max_value(1.0)));
        let excess = |j: usize| (measured[j] - target[j]).abs() - tolerances[j];
        let worst_excess = (0..ARM_DOF).map(excess).fold(f64::MIN, f64::max);
        match joint_shortfall(&measured, &target, &tolerances) {
            None => assert!(
                worst_excess <= 0.0,
                "a joint stands {worst_excess} rad past its tolerance"
            ),
            Some(shortfall) => {
                let named = (0..ARM_DOF)
                    .find(|j| shortfall.ends_with(&format!(" at joint {}", j + 1)))
                    .unwrap_or_else(|| panic!("no joint named in {shortfall:?}"));
                assert!(
                    excess(named) > 0.0,
                    "joint {} stands within its tolerance",
                    named + 1
                );
                assert_eq!(excess(named), worst_excess, "{shortfall}");
                assert!(shortfall.starts_with(&format!(
                    "{:.3} rad from the target",
                    (measured[named] - target[named]).abs()
                )));
            }
        }
    }

    // The pose shortfall is empty exactly when the grasp point and the
    // orientation both stand within tolerance, and otherwise says how far
    // each stands.
    #[hegel::test]
    fn the_pose_shortfall_is_empty_exactly_within_both_tolerances(tc: TestCase) {
        let offset: [f64; 3] = tc.draw(gs::arrays(gs::floats().min_value(-0.02).max_value(0.02)));
        let turn: [f64; 3] = tc.draw(gs::arrays(gs::floats().min_value(-0.1).max_value(0.1)));
        let [position_m, orientation_rad]: [f64; 2] =
            tc.draw(gs::arrays(gs::floats().min_value(1e-4).max_value(0.1)));
        let target = Isometry3::from_parts(
            Translation3::new(0.4, 0.1, 0.8),
            UnitQuaternion::from_euler_angles(0.3, -0.2, 0.1),
        );
        let measured = Isometry3::from_parts(
            Translation3::from(target.translation.vector + Vector3::from(offset)),
            target.rotation * UnitQuaternion::from_euler_angles(turn[0], turn[1], turn[2]),
        );
        let error_m = (measured.translation.vector - target.translation.vector).norm();
        let error_rad = measured.rotation.angle_to(&target.rotation);
        let tolerance = PoseTolerance {
            position_m,
            orientation_rad,
        };
        let shortfall = pose_shortfall(&measured, &target, &tolerance);
        assert_eq!(
            shortfall.is_none(),
            error_m <= position_m && error_rad <= orientation_rad,
            "{error_m} m / {error_rad} rad against {tolerance:?}: {shortfall:?}"
        );
        if let Some(shortfall) = shortfall {
            assert_eq!(
                shortfall,
                format!(
                    "{:.1} mm / {error_rad:.2} rad from the target",
                    error_m * 1000.0
                )
            );
        }
    }
}
