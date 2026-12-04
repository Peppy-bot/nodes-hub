//! Bringup gate: the backbone waits for the launcher-bound robot_initializer
//! before exposing actions or streaming, so it never commands an arm whose
//! driver has not finished coming up.

control_core::bringup_gate!();
