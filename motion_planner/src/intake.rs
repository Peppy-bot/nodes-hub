//! The robot and the planning scene's objects as the map cuts them out of a depth frame:
//! each arm where it stood when the camera took it, carrying its fingers at the gripper's
//! opening then and the objects attached to its grasp link, the body fixed around them, and
//! the objects no link carries where they stand, each as the mesh MoveIt's mesh filter
//! draws of it.

use collision_geometry::chain::{BodyGeometry, Rider};
use motion_planning_core::{PlanningScene, PosedChain, RobotMeshes};
use robot_description::PerArm;

use crate::history::ArmJoints;
use crate::robot::ArmModel;

/// The meshes of the robot of `models` and `body`, its arms at `arms` carrying `carried`,
/// each arm's fingers and held objects ([`with_held_objects`](crate::fingers::with_held_objects)),
/// with the objects of `scene` that no link carries.
pub fn robot_meshes<'a, const N: usize, const K: usize>(
    models: &'a PerArm<ArmModel<N>, K>,
    body: &'a BodyGeometry,
    arms: &ArmJoints<N, K>,
    carried: &'a PerArm<Vec<Rider<'a>>, K>,
    scene: &'a PlanningScene,
) -> RobotMeshes<'a> {
    let chains: Vec<PosedChain<'a, N>> = PerArm::<(), K>::ids()
        .map(|arm| PosedChain {
            geometry: &models[arm].geometry,
            joints: arms[arm],
            riders: &carried[arm],
        })
        .collect();
    RobotMeshes::new(&chains, body).with_objects(scene.standing_shapes())
}
