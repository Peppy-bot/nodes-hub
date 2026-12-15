//! What a run runs: a workflow bound to the robots of the stack, each call
//! and observation resolved to the producer that serves it, each argument
//! in the canonical form of its field, and the type of each value an
//! expression reads. The checker makes it; the engine runs it.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value as Json;
use workflow_documents::expression::{Expression, PathStep, RefPath, Type};

use super::failure::{PRECONDITION_FAILED, REJECTED};
use crate::contract::Field;
use crate::frames::{BETWEEN_ROBOTS_IN_WORLD, FrameOfValues, Placed};
use workflow_documents::run::{Attendance, RunConfig, Severity};
use workflow_documents::work_cell::ParameterKind;
use workflow_documents::{Bound, Located, Name, RobotName, StepId, Validation, Workflow};

/// The node instance that serves a call or an observation.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Producer {
    pub core_node: String,
    pub instance: String,
}

/// Whether a member is a service or an action.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemberKind {
    Service,
    Action,
}

/// A member of a contract on one producer.
#[derive(Clone, Debug, PartialEq)]
pub struct Target {
    pub role: Name,
    /// The contract, `name:tag`, and its pin.
    pub contract: String,
    pub sha256: String,
    pub member: Name,
    pub kind: MemberKind,
    pub producer: Producer,
    /// Whether the member has the mark moves_robot, so the director asks
    /// `fleet.check_move` before each call.
    pub moves_robot: bool,
    /// The field of the feedback of an action that holds the sentence of
    /// what the robot does now (the mark `activity`), so the call of a step
    /// gives an event `step_reports` for each new sentence; `None` for a
    /// service, an observation, the monitor, and an action with no such
    /// field.
    pub activity: Option<String>,
}

/// A topic of one producer: its instance, its contract and its name.
pub type TopicKey = (String, String, String);

impl Target {
    pub fn topic_key(&self) -> TopicKey {
        (
            self.producer.instance.clone(),
            self.contract.clone(),
            self.member.to_string(),
        )
    }
}

/// An argument of a call or an observation, its literals in the canonical
/// form of their fields.
#[derive(Clone, Debug, PartialEq)]
pub enum BoundArg {
    Literal(Json),
    Object(BTreeMap<String, BoundArg>),
    List(Vec<BoundArg>),
    /// The value at `path`, read as the part of it that `field` takes (see
    /// [`Field::taken_part`]): the field that the value goes to in a request,
    /// or the enum of the key of a table.
    Ref {
        path: RefPath,
        field: Field,
    },
    /// The timestamp at the path, of the record whose values a request
    /// takes: a record that leaves it out, as a report does for values that
    /// hold at every time, leaves it out of the object that holds the
    /// argument too, which a request reads as the latest time.
    Timestamp(RefPath),
    /// The frame of the record whose values a request in one frame takes.
    Frame(FrameOfValues),
    /// The records that name their frame which a `$ref` gives a field.
    Placed(Placed),
    /// The row that the key selects, each row in the canonical form of the
    /// field it goes to.
    Table {
        rows: BTreeMap<String, Json>,
        key: Box<BoundArg>,
    },
}

impl BoundArg {
    /// The root of each path that the argument reads.
    pub fn roots(&self) -> BTreeSet<Name> {
        match self {
            BoundArg::Literal(_) => BTreeSet::new(),
            BoundArg::Object(fields) => fields.values().flat_map(BoundArg::roots).collect(),
            BoundArg::List(items) => items.iter().flat_map(BoundArg::roots).collect(),
            BoundArg::Ref { path, .. } | BoundArg::Timestamp(path) => {
                BTreeSet::from([path.root.clone()])
            }
            BoundArg::Frame(frame) => BTreeSet::from([frame.frame.root.clone()]),
            BoundArg::Placed(placed) => placed.roots(),
            BoundArg::Table { key, .. } => key.roots(),
        }
    }
}

/// A call step or a call of a `safe_state`, bound.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundCall {
    pub target: Target,
    pub args: BTreeMap<String, BoundArg>,
    /// The type of the response or result, for the expressions that read it.
    pub result_type: Type,
}

/// What an observation reads.
#[derive(Clone, Debug, PartialEq)]
pub enum ObservationRead {
    Service { args: BTreeMap<String, BoundArg> },
    Topic { max_age: Bound },
}

/// An observation, bound.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundObservation {
    pub target: Target,
    pub read: ObservationRead,
    pub ty: Type,
}

/// A role and the robot that the run binds to it.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundRole {
    pub robot: RobotName,
    pub physical: bool,
}

/// The anomaly monitor of a run.
#[derive(Clone, Debug, PartialEq)]
pub struct MonitorPlan {
    pub target: Target,
    pub continue_on_severity: BTreeSet<Severity>,
}

/// The locations that the calls of a role give one skill instance, which
/// the instance knows before the run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SkillLocations {
    pub role: Name,
    pub producer: Producer,
    pub names: BTreeSet<Name>,
}

/// The watch parameters of a run, which the engine reads through the robots
/// before the assumptions: the observation that gives the value of each, and
/// the validation of the bundle of the run, whose envelope says which values
/// a test covered.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Watch {
    pub observations: BTreeMap<Name, Expression>,
    pub validation: Option<Validation>,
}

impl Watch {
    /// The watch parameters of the settings of a run and those of the
    /// validation of its bundle.
    pub fn of(config: &RunConfig, validation: Option<&Validation>) -> Watch {
        let of_the_run = config
            .watch
            .iter()
            .map(|(name, watch)| (name.clone(), watch.observation.clone()));
        let of_the_bundle = validation
            .into_iter()
            .flat_map(|validation| &validation.work_cell_parameters)
            .filter_map(|(name, parameter)| match &parameter.kind {
                ParameterKind::Watch { observation } => Some((name.clone(), observation.clone())),
                ParameterKind::Control | ParameterKind::Distance { .. } => None,
            });
        Watch {
            observations: of_the_run.chain(of_the_bundle).collect(),
            validation: validation.cloned(),
        }
    }
}

/// The calls of the reset of the bound robots before the stage that a run
/// starts at or jumps to, each on the instances of a contract of a robot,
/// which need not be an allowed contract: get_state of each instance of
/// item_manipulation:v1, then move_to_ready of each instance of
/// postures:v1, then forget of each instance of brain_model:v1, each in the
/// order of the roles. A robot without one of these contracts has no call
/// of it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ResetCalls {
    pub get_state: Vec<Target>,
    pub move_to_ready: Vec<Target>,
    pub forget: Vec<Target>,
    /// Each call of the reset that has no target: an instance of a contract
    /// of the reset whose document the plan does not hold, or whose
    /// document has no such member. The reset refuses to start while one
    /// is left, naming it.
    pub unresolved: Vec<Located>,
}

impl ResetCalls {
    /// The target of each call of the reset.
    pub fn targets(&self) -> impl Iterator<Item = &Target> {
        self.get_state
            .iter()
            .chain(&self.move_to_ready)
            .chain(&self.forget)
    }
}

/// A call step of a role.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CallSite {
    pub role: Name,
    pub step: StepId,
}

/// A workflow bound to the robots of the stack.
#[derive(Clone, Debug)]
pub struct Plan {
    pub workflow: Arc<Workflow>,
    pub attendance: Attendance,
    pub confirmed: BTreeSet<Name>,
    pub roles: BTreeMap<Name, BoundRole>,
    pub calls: BTreeMap<CallSite, BoundCall>,
    pub observations: BTreeMap<Name, BoundObservation>,
    /// The type of each name of the trees of each role: results, loop
    /// elements and signal results.
    pub locals: BTreeMap<Name, BTreeMap<Name, Type>>,
    /// The value and the type of each table.
    pub tables: BTreeMap<Name, (Json, Type)>,
    pub monitor: Option<MonitorPlan>,
    /// The locations each skill instance of the run must know.
    pub locations: Vec<SkillLocations>,
    /// The poll interval of a step without a `poll_s` of its own.
    pub poll: Bound,
    /// How long, on wall time, a cancelled goal has to end.
    pub cancel_timeout: Duration,
    pub watch: Watch,
    /// Whether the run is a run of a trial: the engine evaluates each check
    /// of its assumptions, a false one included, and waits for the
    /// judgement of the operator before the initialization.
    pub of_a_trial: bool,
    /// The roles whose literal records the checker held against the links
    /// of their robots, which the URDF of robot_identity:v1 gives.
    pub reads_links: BTreeSet<Name>,
    /// The place, in the order of the stages, of the stage that the run
    /// starts at after a reset of its robots; none for a run that starts at
    /// the first stage with no reset.
    pub start_stage: Option<usize>,
    /// The calls of the reset before a start stage and before a jump.
    pub reset: ResetCalls,
}

impl Plan {
    /// Whether the run is unattended and binds a physical robot: it runs
    /// only inside the envelope of its bundle, as a sign-off record admits
    /// it.
    pub fn is_unattended_on_a_physical_robot(&self) -> bool {
        self.attendance == Attendance::Unattended && self.roles.values().any(|role| role.physical)
    }
}

/// Why a value at a path cannot be read.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("`{path}` has no value")]
pub struct NoValue {
    pub path: String,
}

/// Why the request of a call is not sent.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum Unsendable {
    #[error(transparent)]
    NoValue(#[from] NoValue),
    #[error(
        "`{path}` is in `{frame}`, a frame of the robot of `{from}`, and goes to the robot of `{to}`: {why}; give the call a point, a pose or a twist of a report of the robot of `{to}` by `$ref`",
        why = BETWEEN_ROBOTS_IN_WORLD
    )]
    OfAnotherRobot {
        path: String,
        frame: String,
        from: Name,
        to: Name,
    },
}

impl Unsendable {
    pub fn no_value(path: &RefPath) -> Unsendable {
        Unsendable::NoValue(NoValue {
            path: path.to_string(),
        })
    }

    /// The failure kind of a call whose request is not sent: a value the run
    /// does not hold yet fails its precondition, and a value of another
    /// robot's frame is a request no member takes.
    pub fn kind(&self) -> &'static str {
        match self {
            Unsendable::NoValue(_) => PRECONDITION_FAILED,
            Unsendable::OfAnotherRobot { .. } => REJECTED,
        }
    }
}

/// The value at `path` in `scope`.
pub fn read_path(scope: &BTreeMap<Name, Json>, path: &RefPath) -> Result<Json, NoValue> {
    let missing = || NoValue {
        path: path.to_string(),
    };
    let mut value = scope.get(&path.root).ok_or_else(missing)?;
    for step in &path.steps {
        value = match step {
            PathStep::Field(field) => value.get(field.as_str()),
            PathStep::Index(index) => value.get(*index as usize),
        }
        .ok_or_else(missing)?;
    }
    Ok(value.clone())
}

/// The field at `path` in `scope`, of the record that its last step leaves:
/// `None` when the record leaves the field out. A path whose last step names
/// no field is read whole.
pub fn read_field(scope: &BTreeMap<Name, Json>, path: &RefPath) -> Result<Option<Json>, NoValue> {
    let Some((PathStep::Field(field), record_steps)) = path.steps.split_last() else {
        return read_path(scope, path).map(Some);
    };
    let record = RefPath {
        root: path.root.clone(),
        steps: record_steps.to_vec(),
    };
    Ok(read_path(scope, &record)?.get(field.as_str()).cloned())
}

/// The JSON of `arg` in `scope`.
fn resolve(arg: &BoundArg, scope: &BTreeMap<Name, Json>) -> Result<Json, Unsendable> {
    match arg {
        BoundArg::Literal(value) => Ok(value.clone()),
        BoundArg::Object(fields) => {
            let resolved = fields
                .iter()
                .map(|(key, arg)| Ok(resolve_field(arg, scope)?.map(|value| (key.clone(), value))))
                .collect::<Result<Vec<_>, Unsendable>>()?;
            Ok(Json::Object(resolved.into_iter().flatten().collect()))
        }
        BoundArg::List(items) => items
            .iter()
            .map(|arg| resolve(arg, scope))
            .collect::<Result<Vec<_>, _>>()
            .map(Json::Array),
        BoundArg::Ref { path, field } => Ok(field.taken_part(&read_path(scope, path)?)),
        BoundArg::Timestamp(path) => Ok(read_path(scope, path)?),
        BoundArg::Frame(frame) => frame.resolve(scope),
        BoundArg::Placed(placed) => placed.resolve(scope),
        BoundArg::Table { rows, key } => {
            let key = resolve(key, scope)?;
            key.as_str()
                .and_then(|key| rows.get(key))
                .cloned()
                .ok_or_else(|| {
                    Unsendable::NoValue(NoValue {
                        path: format!("the row {key} of a table"),
                    })
                })
        }
    }
}

/// The JSON of `arg`, a field of an object, in `scope`: `None` for a
/// timestamp that its record leaves out.
fn resolve_field(arg: &BoundArg, scope: &BTreeMap<Name, Json>) -> Result<Option<Json>, Unsendable> {
    match arg {
        BoundArg::Timestamp(path) => Ok(read_field(scope, path)?),
        arg => resolve(arg, scope).map(Some),
    }
}

/// The JSON object of `args` in `scope`.
pub fn request(
    args: &BTreeMap<String, BoundArg>,
    scope: &BTreeMap<Name, Json>,
) -> Result<Json, Unsendable> {
    resolve(&BoundArg::Object(args.clone()), scope)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::{ContractShape, FieldKind, Format};
    use serde_json::json;

    /// The limbs of an arm as limb_state:v1 gives them, limb_motion:v1 moves
    /// them and a planner plans their paths, and a grab that takes a target
    /// that names its frame.
    const LIMBS: &str = r#"{
        peppy_schema: "contract/v1",
        manifest: { name: "limbs", tag: "v1", description: ["The limbs of an arm, for the tests of the requests."] },
        interfaces: {
            topics: [{
                name: "limb_states",
                description: "The measured state of every limb, as limb_states of limb_state gives it.",
                qos_profile: "sensor_data",
                message_format: {
                    frame: "string",
                    timestamp: "time",
                    arm_names: { $type: "array", $items: "string" },
                    joints_per_arm: { $type: "array", $items: "u32" },
                    joint_positions: { $type: "array", $items: "f64" },
                    grasp_points: {
                        $type: "array",
                        $items: { $type: "object", position: { $type: "array", $items: "f64", $length: 3 }, orientation: { $type: "array", $items: "f64", $length: 4 } },
                    },
                    gripper_names: { $type: "array", $items: "string" },
                    gripper_openings: { $type: "array", $items: "f64" },
                },
            }],
            services: [
                {
                    name: "plan_joint_path",
                    description: "A path of each arm through joint waypoints, each with the pose of its grasp point.",
                    request_message_format: { arm_name: "string" },
                    response_message_format: {
                        arms: {
                            $type: "array",
                            $items: {
                                $type: "object",
                                arm_name: "string",
                                waypoints: {
                                    $type: "array",
                                    $items: {
                                        $type: "object",
                                        joint_positions: { $type: "array", $items: "f64" },
                                        position: { $type: "array", $items: "f64", $length: 3 },
                                        orientation: { $type: "array", $items: "f64", $length: 4 },
                                    },
                                },
                            },
                        },
                    },
                },
                {
                    name: "settle",
                    description: "Settle the arm within limits, and report the limits it held with a note.",
                    request_message_format: {
                        limits: { $type: "object", timeout_s: "f64", tolerances: { $type: "object", position_m: "f64" } },
                    },
                    response_message_format: {
                        report: {
                            $type: "object",
                            timeout_s: "f64",
                            note: "string",
                            tolerances: { $type: "object", position_m: "f64", orientation_rad: "f64" },
                        },
                    },
                },
            ],
            actions: [
                {
                    name: "execute_joint_path",
                    description: "Move arms through joint waypoints, as execute_joint_path of limb_motion takes them.",
                    goal_service: { request_message_format: {
                        arms: {
                            $type: "array",
                            $items: {
                                $type: "object",
                                arm_name: "string",
                                waypoints: { $type: "array", $items: { $type: "object", joint_positions: { $type: "array", $items: "f64" } } },
                            },
                        },
                    } },
                },
                {
                    name: "grab",
                    description: "Grab at a target that names its frame.",
                    goal_service: { request_message_format: {
                        target: {
                            $type: "object",
                            frame: { $type: "string", $optional: true },
                            timestamp: { $type: "time", $optional: true },
                            position: { $type: "array", $items: "f64", $length: 3 },
                        },
                    } },
                },
            ],
        },
    }"#;

    fn limbs() -> ContractShape {
        ContractShape::parse(LIMBS, &"b".repeat(64)).unwrap()
    }

    fn path(text: &str) -> RefPath {
        RefPath::parse(text).unwrap()
    }

    fn scope(entries: &[(&str, Json)]) -> BTreeMap<Name, Json> {
        entries
            .iter()
            .map(|(name, value)| (Name::parse(name).unwrap(), value.clone()))
            .collect()
    }

    /// The item field of the list field `field`.
    fn item(field: &Field) -> &Field {
        match &field.kind {
            FieldKind::List(item) => item,
            other => panic!("{other:?} is no list"),
        }
    }

    /// The fields of the object field `field`.
    fn fields(field: &Field) -> &Format {
        match &field.kind {
            FieldKind::Object(format) => format,
            other => panic!("{other:?} is no object"),
        }
    }

    /// The `arms` field of the goal of execute_joint_path.
    fn arms_goal(shape: &ContractShape) -> &Field {
        &shape.members["execute_joint_path"].input.0["arms"]
    }

    /// The `waypoints` field of an arm of the goal of execute_joint_path.
    fn waypoints_goal(shape: &ContractShape) -> &Field {
        &fields(item(arms_goal(shape))).0["waypoints"]
    }

    /// A limb_states message whole goes to a waypoint of execute_joint_path
    /// as the waypoint's joint positions alone, without the frame, the
    /// timestamp, the names, the grasp points and the gripper openings that
    /// the message holds beside them.
    #[test]
    fn a_ref_to_a_limb_states_message_gives_a_waypoint_its_joint_positions_alone() {
        let shape = limbs();
        let measured = json!({
            "frame": "base_link",
            "timestamp": "2026-11-18T12:00:00Z",
            "arm_names": ["left_arm"],
            "joints_per_arm": [3],
            "joint_positions": [0.1, -0.2, 0.3],
            "grasp_points": [{ "position": [0.4, 0.0, 0.2], "orientation": [0.0, 0.0, 0.0, 1.0] }],
            "gripper_names": ["left_gripper"],
            "gripper_openings": [0.5],
        });
        let arm = BoundArg::Object(BTreeMap::from([
            ("arm_name".to_owned(), BoundArg::Literal(json!("left_arm"))),
            (
                "waypoints".to_owned(),
                BoundArg::List(vec![BoundArg::Ref {
                    path: path("limbs"),
                    field: item(waypoints_goal(&shape)).clone(),
                }]),
            ),
        ]));
        let args = BTreeMap::from([("arms".to_owned(), BoundArg::List(vec![arm]))]);
        assert_eq!(
            request(&args, &scope(&[("limbs", measured)])),
            Ok(json!({
                "arms": [{ "arm_name": "left_arm", "waypoints": [{ "joint_positions": [0.1, -0.2, 0.3] }] }],
            }))
        );
    }

    /// A nested object goes with the fields its field takes at every depth:
    /// the note of the report and the orientation tolerance inside it stay
    /// out of the limits.
    #[test]
    fn a_ref_to_a_nested_object_gives_the_fields_its_field_takes_at_every_depth() {
        let shape = limbs();
        let settled = json!({
            "report": {
                "timeout_s": 2.0,
                "note": "held within its limits",
                "tolerances": { "position_m": 0.01, "orientation_rad": 0.05 },
            },
        });
        let args = BTreeMap::from([(
            "limits".to_owned(),
            BoundArg::Ref {
                path: path("settled.report"),
                field: shape.members["settle"].input.0["limits"].clone(),
            },
        )]);
        assert_eq!(
            request(&args, &scope(&[("settled", settled)])),
            Ok(json!({ "limits": { "timeout_s": 2.0, "tolerances": { "position_m": 0.01 } } }))
        );
    }

    /// A list of objects goes with each item's fields that its field takes:
    /// the waypoints of a plan go to execute_joint_path without the pose of
    /// the grasp point of each, by a `$ref` to the waypoints of one arm and
    /// by a `$ref` to the arms whole.
    #[test]
    fn a_ref_to_a_list_of_objects_gives_each_item_the_fields_its_field_takes() {
        let shape = limbs();
        let planned = json!({
            "arms": [{
                "arm_name": "left_arm",
                "waypoints": [
                    { "joint_positions": [0.0, 0.1], "position": [0.4, 0.0, 0.2], "orientation": [0.0, 0.0, 0.0, 1.0] },
                    { "joint_positions": [0.2, 0.3], "position": [0.5, 0.0, 0.2], "orientation": [0.0, 0.0, 0.0, 1.0] },
                ],
            }],
        });
        let joint_waypoints =
            json!([{ "joint_positions": [0.0, 0.1] }, { "joint_positions": [0.2, 0.3] }]);
        let one_arm = BoundArg::Object(BTreeMap::from([
            ("arm_name".to_owned(), BoundArg::Literal(json!("left_arm"))),
            (
                "waypoints".to_owned(),
                BoundArg::Ref {
                    path: path("planned.arms[0].waypoints"),
                    field: waypoints_goal(&shape).clone(),
                },
            ),
        ]));
        let by_arm = BTreeMap::from([("arms".to_owned(), BoundArg::List(vec![one_arm]))]);
        let in_scope = scope(&[("planned", planned)]);
        let expected =
            json!({ "arms": [{ "arm_name": "left_arm", "waypoints": joint_waypoints }] });
        assert_eq!(request(&by_arm, &in_scope), Ok(expected.clone()));

        let whole = BTreeMap::from([(
            "arms".to_owned(),
            BoundArg::Ref {
                path: path("planned.arms"),
                field: arms_goal(&shape).clone(),
            },
        )]);
        assert_eq!(request(&whole, &in_scope), Ok(expected));
    }

    /// A record that names its frame goes to a target that names one with
    /// the fields of the target, its own frame and timestamp among them, and
    /// without a field the target does not take.
    #[test]
    fn a_ref_to_a_record_that_names_its_frame_gives_the_fields_of_its_target() {
        let shape = limbs();
        let target = fields(&shape.members["grab"].input.0["target"]).clone();
        let seen = json!({
            "item_point": {
                "frame": "base_link",
                "timestamp": "2026-11-18T12:00:01Z",
                "position": [0.3, 0.0, 0.1],
                "confidence": 0.9,
            },
        });
        let args = BTreeMap::from([(
            "target".to_owned(),
            BoundArg::Placed(Placed {
                value: path("seen.item_point"),
                each: false,
                stamp: None,
                target,
                crossing: None,
            }),
        )]);
        assert_eq!(
            request(&args, &scope(&[("seen", seen)])),
            Ok(json!({
                "target": { "frame": "base_link", "timestamp": "2026-11-18T12:00:01Z", "position": [0.3, 0.0, 0.1] },
            }))
        );
    }
}
