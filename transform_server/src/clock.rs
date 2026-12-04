//! The node's clock, which every wait of a lookup reads: the wall clock, or the
//! simulation clock the launcher binds the node to, fed the ticks of its domain.

control_core::node_clock!("no wait of a lookup ends");
