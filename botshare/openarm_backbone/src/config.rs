//! The node's parameters as each library takes its own: the base's as
//! base_control_core does
//! ([`BaseParams`](base_control_core::config::BaseParams)) and the arms' as
//! arm_control_core does ([`ArmParams`](arm_control_core::config::ArmParams)),
//! field for field from the generated [`Parameters`](peppygen::Parameters).
//! stop_answer_timeout_s, cache_window_s and lookup_timeout_s go to both.

base_control_core::base_params!();

arm_control_core::arm_params!();
