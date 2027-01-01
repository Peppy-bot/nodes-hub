//! One coordinator for the mobile base, vertical lift and bimanual arm controllers.

#![forbid(unsafe_code)]

mod actions;
mod base;
mod clock;
mod failure;
mod fleet;
mod follow;
mod goals;
mod identity;
mod lift;
mod motion;
mod node;
mod publish;
mod startup;
mod streams;
mod upstream;

pub use node::{NodeError, setup};
