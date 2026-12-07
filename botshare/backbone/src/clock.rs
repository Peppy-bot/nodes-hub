//! The node's clock: the wall clock, or the simulation clock the launcher binds the
//! node to, fed the ticks of its domain, which the limiter's steps and the wait of each
//! placement by the robot's tree read, in integer nanoseconds as control_core's limiter
//! compares times.

control_core::node_clock!("no placement of a command waits");
control_core::runtime_now_ns!();

#[cfg(test)]
mod tests {
    use control_core::fault::Fault;
    use control_core::node_clock::clock_closed;

    use super::WAITS_ON_THE_CLOCK;

    #[test]
    fn the_end_of_the_simulation_clocks_ticks_ends_the_node_naming_the_placement_of_a_command() {
        let fault = Fault::default();
        clock_closed(&fault, WAITS_ON_THE_CLOCK, || ());
        assert_eq!(
            fault.take().map(|reason| reason.to_string()).as_deref(),
            Some(
                "the simulation clock of the node closed: no placement of a command waits past \
                 its last tick, so the node exits for its restart policy to subscribe again"
            )
        );
    }
}
