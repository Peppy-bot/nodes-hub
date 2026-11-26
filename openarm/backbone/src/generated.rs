//! A generated goal context, behind the traits through which arm_control_core
//! reads its cancel and ends it: each handler module implements the trait of
//! its action for its action's context (`actions`).

/// A generated goal context, behind arm_control_core's context traits.
pub struct Generated<C>(pub C);
