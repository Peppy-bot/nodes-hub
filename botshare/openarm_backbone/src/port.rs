//! The messaging of the node's ports (`base::port`, `arms::port`,
//! `lift::port`): each message built for a generated publisher, then
//! published, or why it was not built or not published ([`Peppy`]).

control_core::messaging!(pub Peppy);
