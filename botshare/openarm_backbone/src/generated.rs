//! A generated goal context, behind the traits through which the libraries
//! read its cancel and end it: the base's port implements base_control_core's
//! for base_motion's contexts (`base::port`).

/// A generated goal context, behind the libraries' context traits.
pub struct Generated<C>(pub C);
