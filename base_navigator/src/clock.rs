//! The node's clock: the wall clock, or the simulation clock the launcher binds the
//! node to, fed the ticks of its domain. Every time the node reads is this clock: the
//! steps of the control loop, the arrivals of drive_states and of each sensor's
//! readings, the waits of the placements by the robot's tree and of the admission, in
//! integer nanoseconds as navigation_core's checks compare times. Each setpoint the node
//! streams carries its step's time on this clock.

control_core::node_clock!("no step of the navigator runs");
