//! OpenArm v2 on a mobile base. The harness tests reach this file as `common::mobile_base`, and
//! the node's own tests as `node::mobile_base`.

/// OpenArm v2's URDF `urdf` on a mobile base: its root, base_link, carried by a fixed joint
/// from base_footprint, the robot frame base_state places in odom.
pub fn on_a_mobile_base(urdf: &str) -> String {
    urdf.replace(
        "</robot>",
        r#"<link name="base_footprint"/>
           <joint name="base_footprint_joint" type="fixed">
             <parent link="base_footprint"/><child link="base_link"/>
           </joint>
         </robot>"#,
    )
}
