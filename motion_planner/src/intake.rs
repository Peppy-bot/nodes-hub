//! The robot and the planning scene's objects as the map cuts them out of a depth frame:
//! each arm where it stood when the camera took it, on its base where the lift held it
//! then, carrying its fingers at the gripper's opening then and the objects attached to its
//! grasp link, the body around them where the lift held it then, and the objects no link
//! carries where they stand, each piece and each shape grown by the padding.

use collision_geometry::chain::{BodyGeometry, Padding, Rider};
use motion_planning_core::{PlanningScene, PosedChain, RobotMask};
use robot_description::PerArm;

use crate::history::Measured;
use crate::robot::{ArmModel, bases_at};

/// The robot of `models` and `body` as `measured` stands it, each arm at its joints on its
/// base where the lift holds it, carrying `carried`, each arm's fingers and held objects
/// ([`with_held_objects`](crate::fingers::with_held_objects)), and the body where the lift
/// holds it, with the objects of `scene` that no link carries, grown by `padding`.
pub fn robot_mask<'a, const N: usize, const K: usize>(
    models: &'a PerArm<ArmModel<N>, K>,
    body: &'a BodyGeometry,
    measured: &Measured<N, K>,
    carried: &'a PerArm<Vec<Rider<'a>>, K>,
    scene: &'a PlanningScene,
    padding: Padding,
) -> RobotMask<'a, N> {
    let bases = bases_at(models, measured.lift);
    let chains: Vec<PosedChain<'a, N>> = PerArm::<(), K>::ids()
        .map(|arm| PosedChain {
            geometry: &models[arm].geometry,
            base: bases[arm],
            joints: measured.arms[arm],
            riders: &carried[arm],
        })
        .collect();
    let body = body
        .place(measured.lift.as_slice())
        .expect("the body's mount joints are the lift's joint, or none without a lift");
    RobotMask::new(&chains, &body, padding).with_objects(scene.standing_shapes())
}
