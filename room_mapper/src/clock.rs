//! The node's clock, which the waits of the members, the source timeout of the lidar and
//! the period of map_grids read: the wall clock, or the simulation clock the launcher binds
//! the node to, fed the ticks of its domain.

control_core::node_clock!("no wait of a member ends");
