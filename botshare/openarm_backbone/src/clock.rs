//! The node's clock, which the wait of each placement by the robot's tree reads: the
//! wall clock, or the simulation clock the launcher binds the node to, fed the ticks of
//! its domain; and the clock peppy's runtime binds the node to, as control_core's
//! `RuntimeClock` ([`now_ns`]): the stamp of each message, the steps of the base's
//! limiter, the plan of the lift's moves, and the time of a result that has no
//! measurement.

control_core::node_clock!("no placement of a command waits");
control_core::runtime_now_ns!();
