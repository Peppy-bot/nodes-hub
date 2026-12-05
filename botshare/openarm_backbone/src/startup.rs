//! Bringup gate: the backbone waits for the launcher-bound robot_initializer
//! to report the robot ready before it runs its goals, its streams and the
//! robot stop, so it never commands a part the robot has not brought up.

control_core::bringup_gate!();
