//! The commands that an event of a run gives a person at a terminal: how to
//! confirm each assumption that waits, and how to resume or abort a
//! suspended run, each as a `peppy node call` on the instance of the
//! director.

use workflow_documents::EventKind;
use workflow_documents::result::ToConfirm;

use crate::engine::host::Event;

/// `event` of `run` with the commands of its next steps in its message, for
/// a director that runs as `instance`. A `to_confirm` names the confirmation
/// of each assumption that waits. A `run_suspends` keeps its message, which
/// says why a resume was refused, and names the resume and the abort. Each
/// other event is as it came.
pub fn with_commands(mut event: Event, instance: &str, run: &str) -> Event {
    let commands = match event.kind {
        EventKind::ToConfirm => confirmations(instance, run, &event),
        EventKind::RunSuspends => resume_or_abort(instance, run),
        _ => return event,
    };
    event.message = match event.message.is_empty() {
        true => commands,
        false => format!("{}; {commands}", event.message),
    };
    event
}

/// How to confirm each assumption that the `to_confirm` event `event` of
/// `run` waits for. Details that do not read as the assumptions that wait
/// give no command, and a warning in the log.
fn confirmations(instance: &str, run: &str, event: &Event) -> String {
    let waiting: Vec<ToConfirm> = match serde_json::from_value(event.details.clone()) {
        Ok(waiting) => waiting,
        Err(error) => {
            tracing::warn!(
                "the details of the to_confirm event of {run} did not read, so its message names no command: {error}"
            );
            return String::new();
        }
    };
    let commands: Vec<String> = waiting
        .iter()
        .map(|waits| {
            format!(
                "to confirm `{name}`: `peppy node call {instance} confirm --set run={run} --set assumption={name}`",
                name = waits.assumption
            )
        })
        .collect();
    commands.join("; ")
}

/// How to resume and how to abort the suspended run `run`.
pub fn resume_or_abort(instance: &str, run: &str) -> String {
    format!(
        "to resume: `peppy node call {instance} resume --set run={run}`; to abort: `peppy node call {instance} abort --set run={run}`"
    )
}

#[cfg(test)]
mod tests {
    use serde_json::{Value as Json, json};

    use super::*;

    const INSTANCE: &str = "workflow_director_inst";

    fn event(kind: EventKind, message: &str, details: Json) -> Event {
        Event {
            role: String::new(),
            kind,
            step: String::new(),
            failure_kind: String::new(),
            message: message.to_owned(),
            details,
        }
    }

    #[test]
    fn a_to_confirm_names_the_command_that_confirms_each_assumption_that_waits() {
        let waiting = json!([
            { "assumption": "table_is_clear", "says": "The table is clear" },
            { "assumption": "box_is_open", "says": "The box is open" },
        ]);
        let given = with_commands(
            event(EventKind::ToConfirm, "", waiting.clone()),
            INSTANCE,
            "r7",
        );
        assert_eq!(
            given.message,
            "to confirm `table_is_clear`: `peppy node call workflow_director_inst confirm --set run=r7 --set assumption=table_is_clear`; \
             to confirm `box_is_open`: `peppy node call workflow_director_inst confirm --set run=r7 --set assumption=box_is_open`"
        );
        assert_eq!(given.details, waiting);
    }

    #[test]
    fn a_run_suspends_names_the_resume_and_the_abort_after_the_cause_of_a_refused_resume() {
        let commands = "to resume: `peppy node call workflow_director_inst resume --set run=r7`; \
                        to abort: `peppy node call workflow_director_inst abort --set run=r7`";
        let first = with_commands(event(EventKind::RunSuspends, "", json!({})), INSTANCE, "r7");
        assert_eq!(first.message, commands);
        let refused = with_commands(
            event(EventKind::RunSuspends, "the check is false", json!({})),
            INSTANCE,
            "r7",
        );
        assert_eq!(refused.message, format!("the check is false; {commands}"));
    }

    #[test]
    fn each_other_event_keeps_its_message() {
        let ends = event(EventKind::StepEnds, "the gripper closed", json!({}));
        assert_eq!(with_commands(ends.clone(), INSTANCE, "r7"), ends);
    }
}
