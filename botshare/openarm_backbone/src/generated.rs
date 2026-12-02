//! A generated goal context, behind the traits through which the libraries
//! read its cancel and end it: the base's port implements base_control_core's
//! for base_motion's contexts (`base::port`), each arm handler
//! arm_control_core's for its action's context (`arms::actions`), and the
//! lift's handler arm_control_core's lift context for move_lift's
//! (`lift::action`).

/// A generated goal context, behind the libraries' context traits.
pub struct Generated<C>(pub C);
