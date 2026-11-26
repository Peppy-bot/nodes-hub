//! A generated goal context, behind the traits through which base_control_core
//! reads its cancel, ends it and gives it feedback: the port implements them for
//! each action's context (`port`).

/// A generated goal context, behind base_control_core's context traits.
pub struct Generated<C>(pub C);
