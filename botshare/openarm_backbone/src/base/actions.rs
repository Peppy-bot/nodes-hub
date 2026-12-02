//! The base_motion actions: each goal's generated request goes to
//! base_control_core's goal, which parses it off the wire, places it by the
//! robot's tree, holds it to the floor plane and the base's limits, and admits
//! it against the base's state
//! ([`admit_drive`](base_control_core::goal::admit_drive),
//! [`admit_move`](base_control_core::goal::admit_move)), each refusal in its
//! failure kind; an admitted goal goes with its claim on the base to the
//! control loop, which runs it and ends it.

use peppygen::exposed_actions::base_motion::{drive_base, move_base};

use crate::base::port::Port;
use crate::clock;
use crate::generated::Generated;

base_control_core::base_motion_handlers! {
    context: Generated,
    port: Port,
    clock: clock::now_ns,
    drive_base: drive_base,
    move_base: move_base,
}
