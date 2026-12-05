//! The actions and services a caller reaches the limbs through, as this node
//! exposes them over its generated types. Each handler gives
//! arm_control_core's admission ([`arm_control_core::actions`]) the fields of
//! its generated request, field for field, answers its decision, and hands an
//! admitted goal on with its generated context behind arm_control_core's
//! context trait ([`Generated`](crate::generated::Generated)); the stop asks
//! the coordinator and answers what it says.

pub mod arm;
pub mod gripper;
pub mod path;
pub mod postures;
pub mod stop;
