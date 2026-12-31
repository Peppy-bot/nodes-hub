use base_control_core::failure::FailureKind;
use peppygen::exposed_actions::base_motion::{drive_base, move_base};

control_core::member_failure_kinds!(
    FailureKind {
        Rejected,
        PreconditionFailed,
        ResourceUnavailable,
        Halted,
        Timeout,
        LeaderStreaming,
    } => Member { drive_base::FailureKind, move_base::FailureKind }
);
