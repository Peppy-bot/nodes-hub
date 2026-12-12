//! The robot leases of a leader that drives robots, as one state that each
//! event steps. It knows robots by name and nothing of what drives them: its
//! caller says which robots it wants, runs each call the state asks for, and
//! feeds back each outcome and each event of the fleet's two goals.
//!
//! A robot the leader wants and does not hold is taken: the leader takes its
//! lease, or, while another client opened its lease for a take-over, asks the
//! daemon whether it may move it; it then stops the planned moves in flight
//! on the robot, and only then admits what waits to drive it. A take that is
//! refused, gets no answer, or whose stop fails refuses the robot to what
//! wanted it. A lease end heard while a take runs, before its stop answers,
//! admits nothing at that answer: after a take of the lease, the end is
//! confirmed with the daemon as a lease end of a hold is, and what waits
//! joins the robot once the hold stands; under another client's open lease,
//! what waits joins as it joins there. A robot the leader stops wanting is
//! released.
//!
//! What comes to drive a robot the leader holds joins at once under the
//! leader's own lease, or beside something that drives the robot now. Under
//! another client's open lease with nothing driving the robot, it joins as
//! xr_commander's grips join (grip_world.py:1511-1523, 1590-1615): the
//! leader asks the daemon whether it may move the robot, stops it, and only
//! then admits it.
//!
//! The leader lets go of a robot at once at a halt, when the robot leaves the
//! fleet listing, when the open lease it drives under closes, when a goal of
//! the fleet ends, and when its lease ends and the daemon does not confirm
//! that the leader still holds it. A lease that the newest listing shows the
//! leader holding on a robot it neither holds nor works on is released, so a
//! take the daemon served late does not stay with the leader.

use std::collections::{BTreeMap, BTreeSet};

use control_core::halt::halt_reason;

use crate::robots::JOIN_COMMAND;

/// Why a call met no answer in its time.
pub const DAEMON_SILENT: &str = "the daemon did not answer";
/// Why a take or a move check ends once the goals of the fleet it started
/// under ended.
const GOALS_ENDED: &str = "a goal of the fleet ended";
/// The cause of a lease end whose event gives none.
const LEASE_ENDED: &str = "the lease ended";

/// A client of the fleet as the listing names it: its instance and the
/// machine of that instance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Holder {
    pub instance: String,
    pub core_node: String,
}

/// The lease of one robot as the listing gives it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lease {
    pub holder: Holder,
    pub name: String,
    /// Whether the holder opened the lease for a take-over.
    pub open: bool,
}

/// One fleet listing, as the leader reads it.
#[derive(Clone, Debug)]
pub struct Listing {
    pub revision: u64,
    pub robots: BTreeSet<String>,
    pub leases: BTreeMap<String, Lease>,
    /// Who halted the stack, `None` while it is not halted.
    pub halted_by: Option<String>,
}

impl Listing {
    /// Whether `holder` holds the lease of `robot`.
    fn leased_by(&self, robot: &str, holder: &Holder) -> bool {
        self.leases
            .get(robot)
            .is_some_and(|lease| lease.holder == *holder)
    }

    /// Whether the instance `holder` holds the lease of `robot` and opened it.
    fn open_by(&self, robot: &str, holder: &str) -> bool {
        self.leases
            .get(robot)
            .is_some_and(|lease| lease.open && lease.holder.instance == holder)
    }
}

/// Why the goals of the fleet do not run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Down {
    /// The goals start, or start again, and no listing came yet.
    Starting,
    /// The daemon does not answer.
    DaemonLost,
    /// The daemon refused a goal, for the cause it gives: nothing drives
    /// until the next launch.
    Refused(String),
}

impl Down {
    /// How the leader says why it cannot ask the fleet now.
    pub fn text(&self) -> String {
        match self {
            Down::Starting => "waiting for the fleet listing".to_owned(),
            Down::DaemonLost => "the daemon is lost".to_owned(),
            Down::Refused(cause) => {
                format!("the daemon refused the fleet goals until the next launch: {cause}")
            }
        }
    }
}

/// What the fleet says of one robot to the leader: why the goals do not
/// run, or what the newest listing gives of it, the lease of another client
/// included and the leader's own lease left out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RobotView {
    Down(Down),
    Listed {
        listed: bool,
        others_lease: Option<Lease>,
        halted_by: Option<String>,
    },
}

fn not_listed(robot: &str) -> String {
    format!(
        "{robot} is not in the fleet listing, which holds the copies of the stack: {JOIN_COMMAND}"
    )
}

/// How the leader says the lease of another client, and how it frees, in
/// the words of xr_commander's page (fleet.py:166-167).
fn leased_text(lease: &Lease) -> String {
    let holder = &lease.holder.instance;
    format!(
        "leased by {holder} ({}) until {holder} releases it or opens it for a take-over",
        lease.name
    )
}

fn open_lease_closed(holder: &str) -> String {
    format!("the open lease of {holder} closed")
}

/// The id of a call or of a retry timer.
pub type Id = u64;

/// A call of a lease holder: to the daemon, or to the robot's stop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Request {
    /// Take the robot's lease.
    Take,
    /// Ask the daemon whether the leader may move the robot.
    CheckMove,
    /// Stop the planned moves in flight on the robot.
    Stop,
    /// Release the robot's lease.
    Release,
}

/// How a take, a stop or a release ended.
#[derive(Debug)]
pub enum Outcome {
    Answered,
    /// The callee refused, for the cause it gives.
    Refused(String),
    /// No answer came, for the cause given: the call may have reached the
    /// callee.
    Unanswered(String),
}

/// How a move check ended.
#[derive(Debug)]
pub enum Checked {
    /// The leader may move the robot: the answer reads the fleet at
    /// `revision`.
    MayMove {
        revision: u64,
    },
    Refused(String),
    Unanswered(String),
}

/// A call or a retry the state asks its caller to run.
#[derive(Debug, PartialEq, Eq)]
pub enum Ask {
    /// Run call `call` of `robot`; a move check's outcome comes back as
    /// [`Event::Checked`], every other one as [`Event::Called`].
    Call {
        robot: String,
        call: Id,
        request: Request,
    },
    /// Step [`Event::RetryDue`] of `robot` and `timer` once the retry's time
    /// passed.
    StartRetry { robot: String, timer: Id },
}

/// What the state asks its caller to do.
#[derive(Debug, PartialEq, Eq)]
pub enum Effect {
    /// Run what `Ask` names.
    Ask(Ask),
    /// What waits to drive `robot` drives it: its take or its join stopped
    /// it.
    Admit { robot: String },
    /// Nothing drives `robot` for what waits to drive it now, for the cause
    /// `why`.
    Refuse { robot: String, why: String },
    /// Stop driving `robot` at once, for the cause `why`.
    LetGo { robot: String, why: String },
}

/// What the leader wants of one robot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Want {
    /// Keep it: what wants it drives it, or ends its drive.
    Keep,
    /// Drive it: something waits to drive it.
    Drive,
}

/// `wanted` with `want` of `robot` added: a robot is one to drive while
/// anything waits to drive it, else one to keep.
pub fn with_want(
    mut wanted: BTreeMap<String, Want>,
    robot: String,
    want: Want,
) -> BTreeMap<String, Want> {
    let kept = wanted.entry(robot).or_insert(want);
    if want == Want::Drive {
        *kept = want;
    }
    wanted
}

/// What steps the state.
#[derive(Debug)]
pub enum Event {
    /// The robots the leader wants now, each with what it wants of the
    /// robot.
    Wanted(BTreeMap<String, Want>),
    /// Call `call` of `robot`, a take, a stop or a release, ended.
    Called {
        robot: String,
        call: Id,
        outcome: Outcome,
    },
    /// Call `call` of `robot`, a move check, ended.
    Checked {
        robot: String,
        call: Id,
        checked: Checked,
    },
    /// The timer `timer` of an unanswered release of `robot` ran out.
    RetryDue { robot: String, timer: Id },
    /// Both goals of the fleet started for the `generation`th time.
    GoalsStarted { generation: u64 },
    /// A listing of the `changes` goal.
    Listing(Listing),
    /// The `lease` goal ended a lease of the leader on `robot`, for the
    /// cause `why`.
    LeaseEnded { robot: String, why: String },
    /// The goals do not run, for the cause `why`: a goal ended, or a start
    /// of them got no answer or was refused.
    GoalsDown { down: Down, why: String },
}

/// The fleet as the leader knows it: why its goals do not run, or the newest
/// listing while they do.
#[derive(Debug)]
enum Fleet {
    Down(Down),
    Following(Listing),
}

/// How the leader drives a robot: under its own lease, or under the lease
/// that `holder` opened.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Mode {
    Taken,
    UnderOpen { holder: String },
}

/// A lease end that the daemon answered with a yes at `revision`: the first
/// listing that recent tells whether it ended the leader's lease, for the
/// cause `why`.
#[derive(Debug)]
struct PendingEnd {
    revision: u64,
    why: String,
}

/// The leader's hold on a robot: its mode, and a lease end that waits for
/// a listing.
#[derive(Debug)]
struct Hold {
    mode: Mode,
    pending_end: Option<PendingEnd>,
}

/// Where a take or a join is: its admit call (a take, or a move check under
/// an open lease), then its stop.
#[derive(Clone, Copy, Debug)]
enum Stage {
    Admit,
    Stop,
}

/// The one call a robot waits on.
#[derive(Clone, Debug)]
enum Op {
    Take {
        call: Id,
        stage: Stage,
        mode: Mode,
        generation: u64,
        /// Whether its take was answered: the leader holds the lease.
        took: bool,
    },
    /// The join of what waits to drive a robot held under another client's
    /// open lease, with nothing beside it: a move check, then the stop. No
    /// other op starts on the robot while it runs, so every loss of the
    /// robot ends its hold.
    Join {
        call: Id,
        stage: Stage,
    },
    /// A move check after a lease end, for the cause `why`.
    Confirm {
        call: Id,
        epoch: u64,
        generation: u64,
        why: String,
    },
    Release {
        call: Id,
    },
}

impl Op {
    fn call(&self) -> Id {
        match self {
            Op::Take { call, .. }
            | Op::Join { call, .. }
            | Op::Confirm { call, .. }
            | Op::Release { call } => *call,
        }
    }
}

/// One robot as the state keeps it.
#[derive(Debug, Default)]
struct Robot {
    hold: Option<Hold>,
    op: Option<Op>,
    /// The cause of a lease end that waits for the op to end.
    confirm: Option<String>,
    release_owed: bool,
    /// The timer of a release that waits for its retry.
    retry: Option<Id>,
    /// Moves at each start and end of a hold: a lease end's move check
    /// answers for the hold of its epoch alone.
    epoch: u64,
    /// The state's `listing_seq` when the robot's last release started.
    release_seq: u64,
}

/// The robot leases of one leader.
#[derive(Debug)]
pub struct Leases {
    me: Holder,
    fleet: Fleet,
    generation: u64,
    /// The number of listings stepped so far.
    listing_seq: u64,
    wanted: BTreeMap<String, Want>,
    robots: BTreeMap<String, Robot>,
    next_id: Id,
}

impl Leases {
    /// The leases of the leader `me` at its start: no listing, the goals
    /// starting.
    pub fn new(me: Holder) -> Leases {
        Leases {
            me,
            fleet: Fleet::Down(Down::Starting),
            generation: 0,
            listing_seq: 0,
            wanted: BTreeMap::new(),
            robots: BTreeMap::new(),
            next_id: 0,
        }
    }

    /// Whether what comes to drive `robot` joins it at once, with no call:
    /// the leader holds it, no call runs on it (a lease end's move check or a
    /// join), and it holds it under its own lease, or `beside` something
    /// that drives the robot now.
    pub fn joins_at_once(&self, robot: &str, beside: bool) -> bool {
        self.robots.get(robot).is_some_and(|kept| {
            kept.op.is_none()
                && kept
                    .hold
                    .as_ref()
                    .is_some_and(|hold| beside || hold.mode == Mode::Taken)
        })
    }

    /// Why the leader cannot drive `robot` now, as the fleet stands: the
    /// goals do not run, the stack is halted, the listing does not hold the
    /// robot, or another client holds its lease and did not open it; `None`
    /// while none of these holds.
    pub fn reason(&self, robot: &str) -> Option<String> {
        match self.take_listing(robot) {
            Err(why) => Some(why),
            Ok(listing) => listing
                .leases
                .get(robot)
                .filter(|lease| lease.holder != self.me && !lease.open)
                .map(leased_text),
        }
    }

    /// What the fleet says of `robot` to the leader now.
    pub fn view(&self, robot: &str) -> RobotView {
        match &self.fleet {
            Fleet::Down(down) => RobotView::Down(down.clone()),
            Fleet::Following(listing) => RobotView::Listed {
                listed: listing.robots.contains(robot),
                others_lease: listing
                    .leases
                    .get(robot)
                    .filter(|lease| lease.holder != self.me)
                    .cloned(),
                halted_by: listing.halted_by.clone(),
            },
        }
    }

    /// The state after `event`, and the effects to run in order. Every step
    /// ends with the lease reconcile and the next calls.
    pub fn step(&mut self, event: Event) -> Vec<Effect> {
        let mut effects = self.apply(event);
        self.reconcile();
        effects.extend(self.next_ops());
        effects
    }

    fn apply(&mut self, event: Event) -> Vec<Effect> {
        match event {
            Event::Wanted(wanted) => {
                self.want(wanted);
                Vec::new()
            }
            Event::Called {
                robot,
                call,
                outcome,
            } => self.called(&robot, call, outcome),
            Event::Checked {
                robot,
                call,
                checked,
            } => self.checked(&robot, call, checked),
            Event::RetryDue { robot, timer } => {
                let kept = self.robot_mut(&robot);
                if kept.retry == Some(timer) {
                    kept.retry = None;
                }
                Vec::new()
            }
            Event::GoalsStarted { generation } => {
                self.generation = generation;
                self.fleet = Fleet::Down(Down::Starting);
                Vec::new()
            }
            Event::Listing(listing) => self.listed(listing),
            Event::LeaseEnded { robot, why } => self.lease_ended(&robot, why),
            Event::GoalsDown { down, why } => self.goals_down(down, &why),
        }
    }

    fn robot_mut(&mut self, robot: &str) -> &mut Robot {
        self.robots.entry(robot.to_owned()).or_default()
    }

    fn new_id(&mut self) -> Id {
        self.next_id += 1;
        self.next_id
    }

    fn following(&self) -> bool {
        matches!(self.fleet, Fleet::Following(_))
    }

    fn halted(&self) -> bool {
        matches!(&self.fleet, Fleet::Following(listing) if listing.halted_by.is_some())
    }

    /// `robot` owes a release of a lease the leader may hold, while the
    /// goals run: the end of the goals ended every lease of their lease goal.
    fn owe_release(&mut self, robot: &str) {
        if self.following() {
            self.robot_mut(robot).release_owed = true;
        }
    }

    /// The listing a take of `robot` starts under, or why none starts now:
    /// the goals do not run, the stack is halted, or the listing does not
    /// hold the robot.
    fn take_listing(&self, robot: &str) -> Result<&Listing, String> {
        let listing = match &self.fleet {
            Fleet::Down(down) => return Err(down.text()),
            Fleet::Following(listing) => listing,
        };
        if let Some(by) = &listing.halted_by {
            return Err(halt_reason(by));
        }
        if !listing.robots.contains(robot) {
            return Err(not_listed(robot));
        }
        Ok(listing)
    }

    /// Why a call that started under `generation` in `mode` may not go on:
    /// the goals it started under ended, the stack is halted, the robot left
    /// the listing, or the open lease it drives under closed; `None` while it
    /// may.
    fn lost(&self, robot: &str, generation: u64, mode: &Mode) -> Option<String> {
        let Fleet::Following(listing) = &self.fleet else {
            return Some(GOALS_ENDED.to_owned());
        };
        if generation != self.generation {
            return Some(GOALS_ENDED.to_owned());
        }
        if let Some(by) = &listing.halted_by {
            return Some(halt_reason(by));
        }
        if !listing.robots.contains(robot) {
            return Some(not_listed(robot));
        }
        match mode {
            Mode::UnderOpen { holder } if !listing.open_by(robot, holder) => {
                Some(open_lease_closed(holder))
            }
            _ => None,
        }
    }

    /// The robots wanted now: each robot that left the wanted ones ends its
    /// hold, and a taken lease owes its release.
    fn want(&mut self, wanted: BTreeMap<String, Want>) {
        let gone: Vec<String> = self
            .wanted
            .keys()
            .filter(|robot| !wanted.contains_key(*robot))
            .cloned()
            .collect();
        self.wanted = wanted;
        for robot in gone {
            let kept = self.robot_mut(&robot);
            let Some(hold) = kept.hold.take() else {
                continue;
            };
            kept.epoch += 1;
            if hold.mode == Mode::Taken {
                self.owe_release(&robot);
            }
        }
    }

    fn called(&mut self, robot: &str, call: Id, outcome: Outcome) -> Vec<Effect> {
        let Some(op) = self.op_of(robot, call) else {
            return Vec::new();
        };
        match op {
            Op::Release { .. } => self.released(robot, outcome),
            Op::Take {
                stage: Stage::Admit,
                mode: Mode::Taken,
                ..
            } => {
                self.take_answered(robot, &outcome);
                let admitted = match outcome {
                    Outcome::Answered => Ok(()),
                    Outcome::Refused(cause) | Outcome::Unanswered(cause) => Err(cause),
                };
                self.take_step(robot, admitted)
            }
            Op::Take {
                stage: Stage::Stop, ..
            } => self.take_step(robot, stopped(outcome)),
            Op::Join {
                stage: Stage::Stop, ..
            } => self.join_step(robot, stopped(outcome)),
            Op::Take { .. } | Op::Join { .. } | Op::Confirm { .. } => Vec::new(),
        }
    }

    fn checked(&mut self, robot: &str, call: Id, checked: Checked) -> Vec<Effect> {
        let Some(op) = self.op_of(robot, call) else {
            return Vec::new();
        };
        match op {
            Op::Take {
                stage: Stage::Admit,
                mode: Mode::UnderOpen { .. },
                ..
            } => self.take_step(robot, may_move(checked)),
            Op::Join {
                stage: Stage::Admit,
                ..
            } => self.join_step(robot, may_move(checked)),
            Op::Confirm {
                epoch,
                generation,
                why,
                ..
            } => self.confirmed(robot, epoch, generation, why, checked),
            Op::Take { .. } | Op::Join { .. } | Op::Release { .. } => Vec::new(),
        }
    }

    /// The op of `robot` that waits on `call`.
    fn op_of(&self, robot: &str, call: Id) -> Option<Op> {
        self.robots
            .get(robot)
            .and_then(|kept| kept.op.clone())
            .filter(|op| op.call() == call)
    }

    /// The facts of a take call, whatever its op's state: an answer took the
    /// lease and owes no release, and a take that may have reached the
    /// daemon owes one.
    fn take_answered(&mut self, robot: &str, outcome: &Outcome) {
        match outcome {
            Outcome::Answered => {
                let kept = self.robot_mut(robot);
                if let Some(Op::Take { took, .. }) = &mut kept.op {
                    *took = true;
                }
                kept.release_owed = false;
                kept.retry = None;
            }
            Outcome::Unanswered(_) => self.owe_release(robot),
            Outcome::Refused(_) => {}
        }
    }

    /// A take's admit or stop ended with `result`: a take that nothing wants
    /// any more, or whose goals ended, ends, and a robot still wanted is
    /// taken again under the goals that run; a lost or failed one refuses
    /// the robot; an admitted one stops the robot; a stopped one holds it
    /// and admits what waits to drive it, unless a lease end came while the
    /// take ran: it then admits nothing, and [`Self::next_op`] confirms that
    /// end for a hold under the leader's lease, as a lease end of a hold is,
    /// or joins what waits under another client's open lease.
    fn take_step(&mut self, robot: &str, result: Result<(), String>) -> Vec<Effect> {
        let Some(Op::Take {
            stage,
            mode,
            generation,
            took,
            ..
        }) = self.robots.get(robot).and_then(|kept| kept.op.clone())
        else {
            return Vec::new();
        };
        if !self.wanted.contains_key(robot) || generation != self.generation {
            self.end_take(robot, took);
            return Vec::new();
        }
        let refused = self.lost(robot, generation, &mode).or_else(|| result.err());
        if let Some(why) = refused {
            self.end_take(robot, took);
            self.wanted.remove(robot);
            return vec![Effect::Refuse {
                robot: robot.to_owned(),
                why,
            }];
        }
        match stage {
            Stage::Admit => {
                let call = self.new_id();
                self.robot_mut(robot).op = Some(Op::Take {
                    call,
                    stage: Stage::Stop,
                    mode,
                    generation,
                    took,
                });
                vec![Effect::Ask(Ask::Call {
                    robot: robot.to_owned(),
                    call,
                    request: Request::Stop,
                })]
            }
            Stage::Stop => {
                let kept = self.robot_mut(robot);
                kept.epoch += 1;
                kept.hold = Some(Hold {
                    mode,
                    pending_end: None,
                });
                kept.op = None;
                if kept.confirm.is_some() {
                    return Vec::new();
                }
                self.admit(robot)
            }
        }
    }

    /// A join's move check or stop ended with `result`: a join whose hold
    /// ended, or that nothing waits on any more, ends; a failed one refuses
    /// what waits, and the hold stays for what drives the robot; a checked
    /// one stops the robot; a stopped one admits what waits.
    fn join_step(&mut self, robot: &str, result: Result<(), String>) -> Vec<Effect> {
        let Some(Op::Join { stage, .. }) = self.robots.get(robot).and_then(|kept| kept.op.clone())
        else {
            return Vec::new();
        };
        let kept = self.robot_mut(robot);
        kept.op = None;
        if kept.hold.is_none() || self.wanted.get(robot) != Some(&Want::Drive) {
            return Vec::new();
        }
        if let Err(why) = result {
            self.wanted.insert(robot.to_owned(), Want::Keep);
            return vec![Effect::Refuse {
                robot: robot.to_owned(),
                why,
            }];
        }
        match stage {
            Stage::Admit => {
                let call = self.new_id();
                self.robot_mut(robot).op = Some(Op::Join {
                    call,
                    stage: Stage::Stop,
                });
                vec![Effect::Ask(Ask::Call {
                    robot: robot.to_owned(),
                    call,
                    request: Request::Stop,
                })]
            }
            Stage::Stop => self.admit(robot),
        }
    }

    /// What waits to drive `robot` drives it: nothing waits on it any more,
    /// until the next [`Event::Wanted`] says so.
    fn admit(&mut self, robot: &str) -> Vec<Effect> {
        self.wanted.insert(robot.to_owned(), Want::Keep);
        vec![Effect::Admit {
            robot: robot.to_owned(),
        }]
    }

    /// A take ends before its hold; one that took the lease owes its
    /// release.
    fn end_take(&mut self, robot: &str, took: bool) {
        self.robot_mut(robot).op = None;
        if took {
            self.owe_release(robot);
        }
    }

    fn released(&mut self, robot: &str, outcome: Outcome) -> Vec<Effect> {
        let kept = self.robot_mut(robot);
        kept.op = None;
        match outcome {
            Outcome::Answered | Outcome::Refused(_) => {
                kept.release_owed = false;
                Vec::new()
            }
            Outcome::Unanswered(_) if kept.release_owed => {
                let timer = self.new_id();
                self.robot_mut(robot).retry = Some(timer);
                vec![Effect::Ask(Ask::StartRetry {
                    robot: robot.to_owned(),
                    timer,
                })]
            }
            Outcome::Unanswered(_) => Vec::new(),
        }
    }

    fn lease_ended(&mut self, robot: &str, why: String) -> Vec<Effect> {
        let why = match why.is_empty() {
            true => LEASE_ENDED.to_owned(),
            false => why,
        };
        let kept = self.robot_mut(robot);
        if kept.op.is_some() {
            kept.confirm.get_or_insert(why);
            return Vec::new();
        }
        self.start_confirm(robot, why)
    }

    /// A lease end of a taken hold asks the daemon whether the leader may
    /// still move `robot`; with no taken hold it ends at once.
    fn start_confirm(&mut self, robot: &str, why: String) -> Vec<Effect> {
        let taken = self
            .robots
            .get(robot)
            .and_then(|kept| kept.hold.as_ref())
            .is_some_and(|hold| hold.mode == Mode::Taken);
        if !taken {
            return Vec::new();
        }
        let call = self.new_id();
        let generation = self.generation;
        let kept = self.robot_mut(robot);
        kept.op = Some(Op::Confirm {
            call,
            epoch: kept.epoch,
            generation,
            why,
        });
        vec![Effect::Ask(Ask::Call {
            robot: robot.to_owned(),
            call,
            request: Request::CheckMove,
        })]
    }

    fn confirmed(
        &mut self,
        robot: &str,
        epoch: u64,
        generation: u64,
        why: String,
        checked: Checked,
    ) -> Vec<Effect> {
        let kept = self.robot_mut(robot);
        kept.op = None;
        let moved = kept.epoch != epoch;
        if moved || self.lost(robot, generation, &Mode::Taken).is_some() {
            return Vec::new();
        }
        match checked {
            Checked::MayMove { revision } => {
                if let Some(hold) = &mut self.robot_mut(robot).hold {
                    let earliest = hold
                        .pending_end
                        .as_ref()
                        .map_or(revision, |pending| pending.revision.min(revision));
                    hold.pending_end = Some(PendingEnd {
                        revision: earliest,
                        why,
                    });
                }
                self.settle(robot)
            }
            Checked::Refused(_) => self.let_go(robot, why, false),
            Checked::Unanswered(cause) => self.let_go(robot, cause, true),
        }
    }

    /// Once the listing is as recent as the yes to the pending lease end,
    /// let go of `robot` unless the listing names the leader as its holder.
    fn settle(&mut self, robot: &str) -> Vec<Effect> {
        let Fleet::Following(listing) = &self.fleet else {
            return Vec::new();
        };
        let (revision, holds_it) = (listing.revision, listing.leased_by(robot, &self.me));
        let Some(hold) = self
            .robots
            .get_mut(robot)
            .and_then(|kept| kept.hold.as_mut())
        else {
            return Vec::new();
        };
        let Some(end) = hold.pending_end.take_if(|end| revision >= end.revision) else {
            return Vec::new();
        };
        if holds_it {
            return Vec::new();
        }
        self.let_go(robot, end.why, false)
    }

    /// A listing: a halt's start lets go of every robot; otherwise each hold
    /// of a robot the listing does not hold lets go and owes its release,
    /// each hold under an open lease that the listing does not show open by
    /// its holder lets go, and each other hold settles its pending lease end.
    fn listed(&mut self, listing: Listing) -> Vec<Effect> {
        let halt_starts = listing.halted_by.is_some() && !self.halted();
        // Each hold with the let-go `listing` gives it, and whether that
        // let-go owes the release; `None` for a hold that settles.
        let held: Vec<(String, Option<(String, bool)>)> = self
            .robots
            .iter()
            .filter_map(|(robot, kept)| {
                let let_go = match &kept.hold.as_ref()?.mode {
                    _ if !listing.robots.contains(robot) => Some((not_listed(robot), true)),
                    Mode::UnderOpen { holder } if !listing.open_by(robot, holder) => {
                        Some((open_lease_closed(holder), false))
                    }
                    Mode::UnderOpen { .. } | Mode::Taken => None,
                };
                Some((robot.clone(), let_go))
            })
            .collect();
        let halted_by = listing.halted_by.clone();
        self.fleet = Fleet::Following(listing);
        self.listing_seq += 1;
        if let (true, Some(by)) = (halt_starts, halted_by) {
            return self.let_go_of_every_robot(&halt_reason(&by));
        }
        held.into_iter()
            .flat_map(|(robot, let_go)| match let_go {
                Some((why, release)) => self.let_go(&robot, why, release),
                None => self.settle(&robot),
            })
            .collect()
    }

    /// A goal of the fleet ended, or a start of them failed: let go of every
    /// robot, owe no release, and forget the listing.
    fn goals_down(&mut self, down: Down, why: &str) -> Vec<Effect> {
        let effects = self.let_go_of_every_robot(why);
        for kept in self.robots.values_mut() {
            kept.release_owed = false;
            kept.retry = None;
        }
        self.fleet = Fleet::Down(down);
        effects
    }

    /// Let go of `robot` at once: the hold ends, its lease released when
    /// `release`, the epoch moves, a waiting lease end drops, and nothing
    /// wants it until it is wanted again.
    fn let_go(&mut self, robot: &str, why: String, release: bool) -> Vec<Effect> {
        let wanted = self.wanted.remove(robot).is_some();
        let kept = self.robot_mut(robot);
        let hold = kept.hold.take();
        kept.epoch += 1;
        kept.confirm = None;
        if release && hold.as_ref().is_some_and(|hold| hold.mode == Mode::Taken) {
            self.owe_release(robot);
        }
        match wanted || hold.is_some() {
            true => vec![Effect::LetGo {
                robot: robot.to_owned(),
                why,
            }],
            false => Vec::new(),
        }
    }

    fn let_go_of_every_robot(&mut self, why: &str) -> Vec<Effect> {
        let every: BTreeSet<String> = self
            .robots
            .keys()
            .chain(self.wanted.keys())
            .cloned()
            .collect();
        every
            .into_iter()
            .flat_map(|robot| self.let_go(&robot, why.to_owned(), false))
            .collect()
    }

    /// Each robot with no hold, op, waiting lease end or retry that nothing
    /// wants owes a release while the newest listing, newer than the robot's
    /// last release and not halted, names the leader as its lease holder:
    /// the daemon's book holds that lease for the leader.
    fn reconcile(&mut self) {
        let Fleet::Following(listing) = &self.fleet else {
            return;
        };
        if listing.halted_by.is_some() {
            return;
        }
        let mine: Vec<String> = listing
            .leases
            .iter()
            .filter(|(_, lease)| lease.holder == self.me)
            .map(|(robot, _)| robot.clone())
            .collect();
        for robot in mine {
            let wanted = self.wanted.contains_key(&robot);
            let listing_seq = self.listing_seq;
            let kept = self.robot_mut(&robot);
            let idle = kept.hold.is_none()
                && kept.op.is_none()
                && kept.confirm.is_none()
                && kept.retry.is_none()
                && !wanted;
            if idle && listing_seq > kept.release_seq {
                kept.release_owed = true;
            }
        }
    }

    /// Each robot with no op starts its next one, in name order.
    fn next_ops(&mut self) -> Vec<Effect> {
        let every: BTreeSet<String> = self
            .robots
            .keys()
            .chain(self.wanted.keys())
            .cloned()
            .collect();
        every
            .into_iter()
            .flat_map(|robot| self.next_op(&robot))
            .collect()
    }

    /// With no op on `robot`: a waiting lease end, else the take of a
    /// wanted robot with no hold, else the join of what waits to drive a
    /// robot held under an open lease, else an owed release.
    fn next_op(&mut self, robot: &str) -> Vec<Effect> {
        let kept = self.robot_mut(robot);
        if kept.op.is_some() {
            return Vec::new();
        }
        if let Some(why) = kept.confirm.take() {
            let confirming = self.start_confirm(robot, why);
            if !confirming.is_empty() {
                return confirming;
            }
        }
        let want = self.wanted.get(robot).copied();
        let kept = self.robot_mut(robot);
        let release_due = kept.release_owed && kept.hold.is_none() && kept.retry.is_none();
        match (kept.hold.as_ref().map(|hold| &hold.mode), want) {
            (None, Some(_)) => return self.start_take(robot),
            (Some(Mode::UnderOpen { .. }), Some(Want::Drive)) => return self.start_join(robot),
            _ => {}
        }
        if release_due && self.following() {
            let call = self.new_id();
            let listing_seq = self.listing_seq;
            let kept = self.robot_mut(robot);
            kept.op = Some(Op::Release { call });
            kept.release_seq = listing_seq;
            return vec![Effect::Ask(Ask::Call {
                robot: robot.to_owned(),
                call,
                request: Request::Release,
            })];
        }
        Vec::new()
    }

    /// The take of `robot`: refused while the fleet refuses it, else its
    /// admit call, a move check under another client's open lease and a
    /// take otherwise.
    fn start_take(&mut self, robot: &str) -> Vec<Effect> {
        let mode = match self.take_listing(robot) {
            Err(why) => {
                self.wanted.remove(robot);
                return vec![Effect::Refuse {
                    robot: robot.to_owned(),
                    why,
                }];
            }
            Ok(listing) => match listing.leases.get(robot) {
                Some(lease) if lease.open && lease.holder != self.me => Mode::UnderOpen {
                    holder: lease.holder.instance.clone(),
                },
                _ => Mode::Taken,
            },
        };
        let request = match mode {
            Mode::Taken => Request::Take,
            Mode::UnderOpen { .. } => Request::CheckMove,
        };
        let call = self.new_id();
        let generation = self.generation;
        self.robot_mut(robot).op = Some(Op::Take {
            call,
            stage: Stage::Admit,
            mode,
            generation,
            took: false,
        });
        vec![Effect::Ask(Ask::Call {
            robot: robot.to_owned(),
            call,
            request,
        })]
    }

    /// The join of what waits to drive `robot`, which the leader holds under
    /// another client's open lease: its move check first.
    fn start_join(&mut self, robot: &str) -> Vec<Effect> {
        let call = self.new_id();
        self.robot_mut(robot).op = Some(Op::Join {
            call,
            stage: Stage::Admit,
        });
        vec![Effect::Ask(Ask::Call {
            robot: robot.to_owned(),
            call,
            request: Request::CheckMove,
        })]
    }
}

/// A stop's outcome as the step of a take or a join reads it.
fn stopped(outcome: Outcome) -> Result<(), String> {
    match outcome {
        Outcome::Answered => Ok(()),
        Outcome::Refused(cause) | Outcome::Unanswered(cause) => {
            Err(format!("stop failed: {cause}"))
        }
    }
}

/// A move check's answer as the admit of a take or a join reads it.
fn may_move(checked: Checked) -> Result<(), String> {
    match checked {
        Checked::MayMove { .. } => Ok(()),
        Checked::Refused(cause) | Checked::Unanswered(cause) => Err(cause),
    }
}

/// What the tests of the leases and of their callers share.
#[cfg(test)]
pub(crate) mod testing {
    use super::{Ask, Effect, Id, Request};

    /// The one call of `effects`, of `request`.
    pub(crate) fn the_call(effects: &[Effect], request: Request) -> Id {
        let found: Vec<Id> = effects
            .iter()
            .filter_map(|effect| match effect {
                Effect::Ask(Ask::Call {
                    call, request: r, ..
                }) if *r == request => Some(*call),
                _ => None,
            })
            .collect();
        assert_eq!(found.len(), 1, "one {request:?} in {effects:?}");
        found[0]
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use super::testing::the_call;
    use super::*;

    const ALPHA: &str = "alpha";
    const BRAVO: &str = "bravo";
    const DIRECTOR_LEASE: &str = "run 7";

    fn me() -> Holder {
        Holder {
            instance: "waldo_commander_inst".to_owned(),
            core_node: "cn-1".to_owned(),
        }
    }

    fn director() -> Holder {
        Holder {
            instance: "director_inst".to_owned(),
            core_node: "cn-1".to_owned(),
        }
    }

    fn lease_of(holder: Holder, open: bool) -> Lease {
        let name = match holder == me() {
            true => "driven by an operator",
            false => DIRECTOR_LEASE,
        };
        Lease {
            holder,
            name: name.to_owned(),
            open,
        }
    }

    /// A listing of alpha and bravo at `revision` with `leases`.
    fn listing(revision: u64, leases: &[(&str, Lease)]) -> Listing {
        Listing {
            revision,
            robots: [ALPHA, BRAVO].map(str::to_owned).into(),
            leases: leases
                .iter()
                .map(|(robot, lease)| ((*robot).to_owned(), lease.clone()))
                .collect(),
            halted_by: None,
        }
    }

    /// The leases of the hands once their goals run under `first`.
    fn following(first: Listing) -> Leases {
        let mut leases = Leases::new(me());
        assert!(
            leases
                .step(Event::GoalsStarted { generation: 1 })
                .is_empty()
        );
        assert!(leases.step(Event::Listing(first)).is_empty());
        leases
    }

    /// What waits to drive each of `robots`.
    fn wanted(robots: &[&str]) -> Event {
        Event::Wanted(
            robots
                .iter()
                .map(|robot| ((*robot).to_owned(), Want::Drive))
                .collect(),
        )
    }

    /// What drives `robot`, or ends its drive, with nothing waiting.
    fn driven(robot: &str) -> Event {
        Event::Wanted([(robot.to_owned(), Want::Keep)].into())
    }

    /// The calls of `effects`, by robot and request.
    fn calls(effects: &[Effect]) -> Vec<(&str, Request)> {
        effects
            .iter()
            .filter_map(|effect| match effect {
                Effect::Ask(Ask::Call { robot, request, .. }) => Some((robot.as_str(), *request)),
                _ => None,
            })
            .collect()
    }

    fn called(robot: &str, call: Id, outcome: Outcome) -> Event {
        Event::Called {
            robot: robot.to_owned(),
            call,
            outcome,
        }
    }

    fn checked(robot: &str, call: Id, checked: Checked) -> Event {
        Event::Checked {
            robot: robot.to_owned(),
            call,
            checked,
        }
    }

    fn refuse(robot: &str, why: &str) -> Effect {
        Effect::Refuse {
            robot: robot.to_owned(),
            why: why.to_owned(),
        }
    }

    fn let_go(robot: &str, why: &str) -> Effect {
        Effect::LetGo {
            robot: robot.to_owned(),
            why: why.to_owned(),
        }
    }

    fn admit(robot: &str) -> Effect {
        Effect::Admit {
            robot: robot.to_owned(),
        }
    }

    /// The hands hold alpha under their own lease, taken and stopped.
    fn holding_alpha() -> Leases {
        let mut leases = following(listing(1, &[]));
        let take = leases.step(wanted(&[ALPHA]));
        let stop = leases.step(called(
            ALPHA,
            the_call(&take, Request::Take),
            Outcome::Answered,
        ));
        let held = leases.step(called(
            ALPHA,
            the_call(&stop, Request::Stop),
            Outcome::Answered,
        ));
        assert_eq!(held, [admit(ALPHA)]);
        assert!(leases.joins_at_once(ALPHA, false));
        leases
    }

    #[test]
    fn a_wanted_robot_is_taken_then_stopped_and_only_then_driven() {
        let mut leases = following(listing(1, &[]));
        let take = leases.step(wanted(&[ALPHA]));
        assert_eq!(calls(&take), [(ALPHA, Request::Take)]);
        assert!(!leases.joins_at_once(ALPHA, true));
        let stop = leases.step(called(
            ALPHA,
            the_call(&take, Request::Take),
            Outcome::Answered,
        ));
        assert_eq!(calls(&stop), [(ALPHA, Request::Stop)]);
        assert!(
            !leases.joins_at_once(ALPHA, true),
            "no drive before the stop answers"
        );
        let held = leases.step(called(
            ALPHA,
            the_call(&stop, Request::Stop),
            Outcome::Answered,
        ));
        assert_eq!(held, [admit(ALPHA)]);
        assert!(leases.joins_at_once(ALPHA, false), "the hands' own lease");
        assert_eq!(
            leases.step(wanted(&[ALPHA])),
            [],
            "a held robot takes nothing"
        );
    }

    #[test]
    fn a_refused_take_refuses_the_robot_with_its_cause_and_stops_nothing() {
        let mut leases = following(listing(1, &[]));
        let take = leases.step(wanted(&[ALPHA]));
        let cause = "`alpha` is leased by director_inst under `run 7`";
        let refused = leases.step(called(
            ALPHA,
            the_call(&take, Request::Take),
            Outcome::Refused(cause.to_owned()),
        ));
        assert_eq!(refused, [refuse(ALPHA, cause)]);
        assert!(!leases.joins_at_once(ALPHA, true));
        assert_eq!(leases.step(wanted(&[])), [], "nothing to release");
        let again = leases.step(wanted(&[ALPHA]));
        assert_eq!(
            calls(&again),
            [(ALPHA, Request::Take)],
            "a new want takes again"
        );
    }

    #[test]
    fn an_unanswered_take_refuses_the_robot_and_releases_the_lease_it_may_have_taken() {
        let mut leases = following(listing(1, &[]));
        let take = leases.step(wanted(&[ALPHA]));
        let refused = leases.step(called(
            ALPHA,
            the_call(&take, Request::Take),
            Outcome::Unanswered(DAEMON_SILENT.to_owned()),
        ));
        assert_eq!(refused[0], refuse(ALPHA, DAEMON_SILENT));
        assert_eq!(calls(&refused), [(ALPHA, Request::Release)]);
    }

    #[test]
    fn a_failed_stop_refuses_the_robot_and_releases_its_lease() {
        let mut leases = following(listing(1, &[]));
        let take = leases.step(wanted(&[ALPHA]));
        let stop = leases.step(called(
            ALPHA,
            the_call(&take, Request::Take),
            Outcome::Answered,
        ));
        let failed = leases.step(called(
            ALPHA,
            the_call(&stop, Request::Stop),
            Outcome::Unanswered("alpha did not answer".to_owned()),
        ));
        assert_eq!(
            failed[0],
            refuse(ALPHA, "stop failed: alpha did not answer")
        );
        assert_eq!(calls(&failed), [(ALPHA, Request::Release)]);
        assert!(!leases.joins_at_once(ALPHA, true));
    }

    #[test]
    fn a_robot_no_longer_wanted_ends_its_hold_and_is_released() {
        let mut leases = holding_alpha();
        let released = leases.step(wanted(&[]));
        assert_eq!(calls(&released), [(ALPHA, Request::Release)]);
        assert!(!leases.joins_at_once(ALPHA, true));
        let done = leases.step(called(
            ALPHA,
            the_call(&released, Request::Release),
            Outcome::Answered,
        ));
        assert_eq!(done, []);
    }

    #[test]
    fn a_take_no_longer_wanted_at_its_answer_stops_nothing_and_releases() {
        let mut leases = following(listing(1, &[]));
        let take = leases.step(wanted(&[ALPHA]));
        assert_eq!(leases.step(wanted(&[])), []);
        let answered = leases.step(called(
            ALPHA,
            the_call(&take, Request::Take),
            Outcome::Answered,
        ));
        assert_eq!(calls(&answered), [(ALPHA, Request::Release)]);
    }

    #[test]
    fn a_want_during_a_take_waits_for_it_and_a_want_during_a_release_takes_after_it() {
        let mut leases = holding_alpha();
        let released = leases.step(wanted(&[]));
        let release = the_call(&released, Request::Release);
        assert_eq!(leases.step(wanted(&[ALPHA])), [], "one call at a time");
        let done = leases.step(called(ALPHA, release, Outcome::Answered));
        assert_eq!(calls(&done), [(ALPHA, Request::Take)]);
    }

    #[test]
    fn an_unanswered_release_is_asked_again_after_its_retry_and_a_refused_one_is_not() {
        let mut leases = holding_alpha();
        let released = leases.step(wanted(&[]));
        let retry = leases.step(called(
            ALPHA,
            the_call(&released, Request::Release),
            Outcome::Unanswered(DAEMON_SILENT.to_owned()),
        ));
        let [Effect::Ask(Ask::StartRetry { timer, .. })] = retry.as_slice() else {
            panic!("a retry starts: {retry:?}");
        };
        let again = leases.step(Event::RetryDue {
            robot: ALPHA.to_owned(),
            timer: *timer,
        });
        assert_eq!(calls(&again), [(ALPHA, Request::Release)]);
        let refused = leases.step(called(
            ALPHA,
            the_call(&again, Request::Release),
            Outcome::Refused("the hands hold no lease of alpha".to_owned()),
        ));
        assert_eq!(refused, []);
    }

    #[test]
    fn a_robot_outside_the_listing_is_refused_at_once() {
        let mut leases = following(listing(1, &[]));
        let refused = leases.step(wanted(&["alpha_backbone"]));
        assert_eq!(
            refused,
            [refuse("alpha_backbone", &not_listed("alpha_backbone"))]
        );
        assert_eq!(
            not_listed("alpha_backbone"),
            "alpha_backbone is not in the fleet listing, which holds the copies of the stack: \
             join an OpenArm or an SO-101 with robot_commander=none, or a botshare base with \
             navigator=none, such as with peppy stack join openarm_sim:bravo --with \
             robot_commander=none"
        );
    }

    #[test]
    fn while_the_goals_do_not_run_a_wanted_robot_is_refused_with_their_status() {
        let mut leases = Leases::new(me());
        let refused = leases.step(wanted(&[ALPHA]));
        assert_eq!(refused, [refuse(ALPHA, "waiting for the fleet listing")]);
    }

    #[test]
    fn the_end_of_a_goal_lets_go_of_every_robot_and_owes_no_release() {
        let mut leases = holding_alpha();
        let why = "the lease goal of the fleet ended";
        let ended = leases.step(Event::GoalsDown {
            down: Down::Starting,
            why: why.to_owned(),
        });
        assert_eq!(ended, [let_go(ALPHA, why)]);
        assert!(!leases.joins_at_once(ALPHA, true));
        assert_eq!(leases.step(Event::GoalsStarted { generation: 2 }), []);
        assert_eq!(leases.step(Event::Listing(listing(3, &[]))), []);
    }

    #[test]
    fn a_take_answered_after_the_goals_started_again_stops_nothing_and_releases() {
        let mut leases = following(listing(1, &[]));
        let take = leases.step(wanted(&[ALPHA]));
        let why = "the changes goal of the fleet ended";
        let ended = leases.step(Event::GoalsDown {
            down: Down::Starting,
            why: why.to_owned(),
        });
        assert_eq!(ended, [let_go(ALPHA, why)]);
        leases.step(Event::GoalsStarted { generation: 2 });
        leases.step(Event::Listing(listing(3, &[])));
        let answered = leases.step(called(
            ALPHA,
            the_call(&take, Request::Take),
            Outcome::Answered,
        ));
        assert_eq!(calls(&answered), [(ALPHA, Request::Release)]);
    }

    #[test]
    fn a_take_of_goals_that_ended_ends_and_a_robot_wanted_again_is_taken_anew() {
        let mut leases = following(listing(1, &[]));
        let take = leases.step(wanted(&[ALPHA]));
        leases.step(Event::GoalsDown {
            down: Down::Starting,
            why: "the lease goal of the fleet ended".to_owned(),
        });
        leases.step(Event::GoalsStarted { generation: 2 });
        leases.step(Event::Listing(listing(3, &[])));
        assert_eq!(leases.step(wanted(&[ALPHA])), [], "one call at a time");
        let answered = leases.step(called(
            ALPHA,
            the_call(&take, Request::Take),
            Outcome::Answered,
        ));
        assert_eq!(
            calls(&answered),
            [(ALPHA, Request::Take)],
            "the take that may hold the lease under the new goals comes first"
        );
    }

    #[test]
    fn a_take_answered_during_the_halt_is_refused_with_the_halt() {
        let mut leases = following(listing(1, &[]));
        let take = leases.step(wanted(&[ALPHA]));
        let halted = Listing {
            halted_by: Some("mcp_inst".to_owned()),
            ..listing(2, &[])
        };
        leases.step(Event::Listing(halted));
        leases.step(wanted(&[ALPHA]));
        let answered = leases.step(called(
            ALPHA,
            the_call(&take, Request::Take),
            Outcome::Answered,
        ));
        assert!(
            answered.contains(&refuse(ALPHA, &halt_reason("mcp_inst"))),
            "{answered:?}"
        );
    }

    #[test]
    fn a_halt_lets_go_of_every_robot_and_refuses_takes_until_it_clears() {
        let mut leases = holding_alpha();
        let halted = Listing {
            halted_by: Some("mcp_inst".to_owned()),
            ..listing(2, &[])
        };
        let let_go_at_halt = leases.step(Event::Listing(halted.clone()));
        assert_eq!(let_go_at_halt, [let_go(ALPHA, &halt_reason("mcp_inst"))]);
        assert!(
            calls(&let_go_at_halt).is_empty(),
            "the halt ended the lease"
        );
        let refused = leases.step(wanted(&[ALPHA]));
        assert_eq!(refused, [refuse(ALPHA, &halt_reason("mcp_inst"))]);
        assert_eq!(leases.step(Event::Listing(listing(3, &[]))), []);
        let again = leases.step(wanted(&[ALPHA]));
        assert_eq!(calls(&again), [(ALPHA, Request::Take)]);
    }

    #[test]
    fn a_lease_end_holds_new_drives_and_lets_go_when_the_daemon_refuses_the_move() {
        let mut leases = holding_alpha();
        let confirm = leases.step(Event::LeaseEnded {
            robot: ALPHA.to_owned(),
            why: "a new launch".to_owned(),
        });
        let check = the_call(&confirm, Request::CheckMove);
        assert!(
            !leases.joins_at_once(ALPHA, true),
            "no new claim joins while it confirms"
        );
        let refused = leases.step(checked(
            ALPHA,
            check,
            Checked::Refused("the hands hold no lease of alpha".to_owned()),
        ));
        assert_eq!(refused, [let_go(ALPHA, "a new launch")]);
    }

    /// The property test's counterexample: a stack reset ends the lease the
    /// hands took while their stop runs. The stop's answer admits nothing;
    /// the lease end is confirmed, and the daemon's refusal lets go.
    #[test]
    fn a_lease_end_during_the_stop_of_a_take_admits_nothing_and_lets_go_once_refused() {
        let mut leases = following(listing(1, &[]));
        let take = leases.step(wanted(&[ALPHA]));
        let stop = leases.step(called(
            ALPHA,
            the_call(&take, Request::Take),
            Outcome::Answered,
        ));
        let stopping = the_call(&stop, Request::Stop);
        let reset = leases.step(Event::LeaseEnded {
            robot: ALPHA.to_owned(),
            why: "a stack reset".to_owned(),
        });
        assert_eq!(reset, [], "the end waits for the take's stop");
        assert_eq!(leases.step(Event::Listing(listing(2, &[]))), []);
        let stopped = leases.step(called(ALPHA, stopping, Outcome::Answered));
        assert!(
            !stopped.contains(&admit(ALPHA)),
            "nothing drives a robot whose lease ended: {stopped:?}"
        );
        let check = the_call(&stopped, Request::CheckMove);
        assert!(
            !leases.joins_at_once(ALPHA, false),
            "nothing joins while the end is confirmed"
        );
        let refused = leases.step(checked(
            ALPHA,
            check,
            Checked::Refused("the hands hold no lease of alpha".to_owned()),
        ));
        assert_eq!(refused, [let_go(ALPHA, "a stack reset")]);
        assert!(!leases.joins_at_once(ALPHA, false));
    }

    /// A lease end during the stop of a take that the daemon answers with a
    /// yes leaves the hold, and what waits joins it at once.
    #[test]
    fn a_lease_end_during_the_stop_of_a_take_that_the_daemon_confirms_keeps_the_hold() {
        let mut leases = following(listing(1, &[]));
        let take = leases.step(wanted(&[ALPHA]));
        let stop = leases.step(called(
            ALPHA,
            the_call(&take, Request::Take),
            Outcome::Answered,
        ));
        let stopping = the_call(&stop, Request::Stop);
        leases.step(Event::LeaseEnded {
            robot: ALPHA.to_owned(),
            why: String::new(),
        });
        let stopped = leases.step(called(ALPHA, stopping, Outcome::Answered));
        assert!(
            !stopped.contains(&admit(ALPHA)),
            "nothing drives a robot whose lease ended: {stopped:?}"
        );
        let check = the_call(&stopped, Request::CheckMove);
        let yes = leases.step(checked(ALPHA, check, Checked::MayMove { revision: 2 }));
        assert_eq!(yes, []);
        let mine = listing(2, &[(ALPHA, lease_of(me(), false))]);
        assert_eq!(leases.step(Event::Listing(mine)), []);
        assert!(leases.joins_at_once(ALPHA, false), "the hold stands");
    }

    /// A lease end during the stop of a take under another client's open
    /// lease admits nothing at the stop's answer: what waits joins as it
    /// joins under that lease, by a move check and a stop.
    #[test]
    fn a_lease_end_during_the_stop_of_a_take_under_an_open_lease_joins_by_check_and_stop() {
        let mut leases = following(listing(1, &[(ALPHA, lease_of(director(), true))]));
        let check = leases.step(wanted(&[ALPHA]));
        let stop = leases.step(checked(
            ALPHA,
            the_call(&check, Request::CheckMove),
            Checked::MayMove { revision: 1 },
        ));
        let stopping = the_call(&stop, Request::Stop);
        leases.step(Event::LeaseEnded {
            robot: ALPHA.to_owned(),
            why: String::new(),
        });
        let stopped = leases.step(called(ALPHA, stopping, Outcome::Answered));
        assert_eq!(calls(&stopped), [(ALPHA, Request::CheckMove)]);
        assert!(
            !stopped.contains(&admit(ALPHA)),
            "nothing drives before the join: {stopped:?}"
        );
        let join_stop = leases.step(checked(
            ALPHA,
            the_call(&stopped, Request::CheckMove),
            Checked::MayMove { revision: 1 },
        ));
        let joined = leases.step(called(
            ALPHA,
            the_call(&join_stop, Request::Stop),
            Outcome::Answered,
        ));
        assert_eq!(joined, [admit(ALPHA)]);
    }

    #[test]
    fn a_confirmed_lease_end_settles_on_the_first_listing_as_recent_as_the_yes() {
        for (holder, kept) in [(me(), true), (director(), false)] {
            let mut leases = holding_alpha();
            let confirm = leases.step(Event::LeaseEnded {
                robot: ALPHA.to_owned(),
                why: String::new(),
            });
            let check = the_call(&confirm, Request::CheckMove);
            let yes = leases.step(checked(ALPHA, check, Checked::MayMove { revision: 5 }));
            assert_eq!(yes, []);
            let older = listing(4, &[(ALPHA, lease_of(director(), false))]);
            assert_eq!(leases.step(Event::Listing(older)), [], "too old to settle");
            assert!(leases.joins_at_once(ALPHA, false));
            let settled = leases.step(Event::Listing(listing(
                5,
                &[(ALPHA, lease_of(holder, false))],
            )));
            match kept {
                true => assert_eq!(settled, []),
                false => assert_eq!(settled, [let_go(ALPHA, LEASE_ENDED)]),
            }
            assert_eq!(leases.joins_at_once(ALPHA, false), kept);
        }
    }

    #[test]
    fn an_unanswered_confirm_lets_go_and_releases() {
        let mut leases = holding_alpha();
        let confirm = leases.step(Event::LeaseEnded {
            robot: ALPHA.to_owned(),
            why: "a stack reset".to_owned(),
        });
        let unanswered = leases.step(checked(
            ALPHA,
            the_call(&confirm, Request::CheckMove),
            Checked::Unanswered(DAEMON_SILENT.to_owned()),
        ));
        assert_eq!(unanswered[0], let_go(ALPHA, DAEMON_SILENT));
        assert_eq!(calls(&unanswered), [(ALPHA, Request::Release)]);
    }

    #[test]
    fn under_an_open_lease_the_hands_check_the_move_then_stop_and_let_go_when_it_closes() {
        let open = listing(1, &[(ALPHA, lease_of(director(), true))]);
        let mut leases = following(open);
        let check = leases.step(wanted(&[ALPHA]));
        assert_eq!(calls(&check), [(ALPHA, Request::CheckMove)]);
        let stop = leases.step(checked(
            ALPHA,
            the_call(&check, Request::CheckMove),
            Checked::MayMove { revision: 1 },
        ));
        let held = leases.step(called(
            ALPHA,
            the_call(&stop, Request::Stop),
            Outcome::Answered,
        ));
        assert_eq!(held, [admit(ALPHA)]);
        assert_eq!(leases.reason(ALPHA), None);
        let closed = listing(2, &[(ALPHA, lease_of(director(), false))]);
        let let_go_at_close = leases.step(Event::Listing(closed));
        assert_eq!(
            let_go_at_close,
            [let_go(ALPHA, "the open lease of director_inst closed")]
        );
        assert!(
            calls(&let_go_at_close).is_empty(),
            "the lease is the director's"
        );
    }

    #[test]
    fn a_lease_the_listing_shows_the_hands_holding_on_a_robot_they_do_not_drive_is_released() {
        let mut leases = following(listing(1, &[]));
        let late = leases.step(Event::Listing(listing(
            2,
            &[(BRAVO, lease_of(me(), false))],
        )));
        assert_eq!(calls(&late), [(BRAVO, Request::Release)]);
    }

    #[test]
    fn a_held_robot_that_leaves_the_listing_is_let_go_and_released() {
        let mut leases = holding_alpha();
        let gone = Listing {
            robots: [BRAVO.to_owned()].into(),
            ..listing(2, &[(ALPHA, lease_of(me(), false))])
        };
        let let_go_at_removal = leases.step(Event::Listing(gone));
        assert_eq!(let_go_at_removal[0], let_go(ALPHA, &not_listed(ALPHA)));
        assert_eq!(calls(&let_go_at_removal), [(ALPHA, Request::Release)]);
    }

    #[test]
    fn the_reason_says_why_the_hands_cannot_drive_a_robot_and_nothing_while_they_can() {
        let mut leases = Leases::new(me());
        assert_eq!(
            leases.reason(ALPHA).as_deref(),
            Some("waiting for the fleet listing")
        );
        leases.step(Event::GoalsDown {
            down: Down::DaemonLost,
            why: Down::DaemonLost.text(),
        });
        assert_eq!(leases.reason(ALPHA).as_deref(), Some("the daemon is lost"));
        leases.step(Event::GoalsDown {
            down: Down::Refused("no scope".to_owned()),
            why: String::new(),
        });
        assert_eq!(
            leases.reason(ALPHA).as_deref(),
            Some("the daemon refused the fleet goals until the next launch: no scope")
        );
        leases.step(Event::GoalsStarted { generation: 1 });
        leases.step(Event::Listing(listing(
            1,
            &[
                (ALPHA, lease_of(director(), false)),
                (BRAVO, lease_of(director(), true)),
            ],
        )));
        assert_eq!(
            leases.reason(ALPHA).as_deref(),
            Some(
                "leased by director_inst (run 7) until director_inst releases it or opens it for a take-over"
            )
        );
        assert_eq!(
            leases.reason(BRAVO),
            None,
            "an open lease lets the hands drive"
        );
        assert_eq!(leases.reason("zulu"), Some(not_listed("zulu")));
        leases.step(Event::Listing(Listing {
            halted_by: Some("mcp_inst".to_owned()),
            ..listing(2, &[])
        }));
        assert_eq!(leases.reason(BRAVO), Some(halt_reason("mcp_inst")));
        leases.step(Event::Listing(listing(
            3,
            &[(ALPHA, lease_of(me(), false))],
        )));
        assert_eq!(leases.reason(ALPHA), None, "the hands' own lease");
    }

    /// The hands hold alpha under the director's open lease, the move
    /// checked and alpha stopped, and what waited drives it.
    fn holding_alpha_under_the_open_lease() -> Leases {
        let mut leases = following(listing(1, &[(ALPHA, lease_of(director(), true))]));
        let check = leases.step(wanted(&[ALPHA]));
        let stop = leases.step(checked(
            ALPHA,
            the_call(&check, Request::CheckMove),
            Checked::MayMove { revision: 1 },
        ));
        let held = leases.step(called(
            ALPHA,
            the_call(&stop, Request::Stop),
            Outcome::Answered,
        ));
        assert_eq!(held, [admit(ALPHA)]);
        leases
    }

    /// xr_commander's test_grip_world.py:1331: under another client's open
    /// lease, what comes to drive a held robot with nothing driving it beside
    /// it asks the daemon whether it may move the robot, stops the robot, and
    /// only then drives it.
    #[test]
    fn a_join_under_an_open_lease_with_nothing_beside_it_checks_then_stops() {
        let mut leases = holding_alpha_under_the_open_lease();
        assert_eq!(leases.step(driven(ALPHA)), [], "what drives alpha keeps it");
        assert!(
            !leases.joins_at_once(ALPHA, false),
            "alone it joins by calls"
        );
        assert!(leases.joins_at_once(ALPHA, true), "beside a drive it joins");
        let check = leases.step(wanted(&[ALPHA]));
        assert_eq!(calls(&check), [(ALPHA, Request::CheckMove)]);
        assert!(
            !leases.joins_at_once(ALPHA, true),
            "nothing joins during a join"
        );
        let stop = leases.step(checked(
            ALPHA,
            the_call(&check, Request::CheckMove),
            Checked::MayMove { revision: 1 },
        ));
        assert_eq!(calls(&stop), [(ALPHA, Request::Stop)]);
        let joined = leases.step(called(
            ALPHA,
            the_call(&stop, Request::Stop),
            Outcome::Answered,
        ));
        assert_eq!(joined, [admit(ALPHA)]);
        assert_eq!(
            leases.step(Event::Wanted(BTreeMap::new())),
            [],
            "the lease is the director's"
        );
    }

    #[test]
    fn a_refused_join_refuses_what_waits_and_keeps_the_hold_for_what_drives() {
        let mut leases = holding_alpha_under_the_open_lease();
        let check = leases.step(wanted(&[ALPHA]));
        let refused = leases.step(checked(
            ALPHA,
            the_call(&check, Request::CheckMove),
            Checked::Refused("not allowed".to_owned()),
        ));
        assert_eq!(refused, [refuse(ALPHA, "not allowed")]);
        assert!(leases.joins_at_once(ALPHA, true));
        assert_eq!(leases.step(driven(ALPHA)), [], "no join while none waits");
        assert_eq!(leases.step(Event::Wanted(BTreeMap::new())), []);
        assert!(!leases.joins_at_once(ALPHA, true), "the hold ended");
    }

    #[test]
    fn a_join_ends_at_its_answer_once_its_hold_ended_or_nothing_waits() {
        let mut leases = holding_alpha_under_the_open_lease();
        let check = leases.step(wanted(&[ALPHA]));
        assert_eq!(leases.step(driven(ALPHA)), []);
        let answered = leases.step(checked(
            ALPHA,
            the_call(&check, Request::CheckMove),
            Checked::MayMove { revision: 1 },
        ));
        assert_eq!(answered, [], "no stop: nothing waits");

        let mut leases = holding_alpha_under_the_open_lease();
        let check = leases.step(wanted(&[ALPHA]));
        let closed = listing(2, &[(ALPHA, lease_of(director(), false))]);
        assert_eq!(
            leases.step(Event::Listing(closed)),
            [let_go(ALPHA, "the open lease of director_inst closed")]
        );
        assert_eq!(leases.step(wanted(&[ALPHA])), [], "one call at a time");
        let answered = leases.step(checked(
            ALPHA,
            the_call(&check, Request::CheckMove),
            Checked::MayMove { revision: 2 },
        ));
        assert_eq!(
            calls(&answered),
            [(ALPHA, Request::Take)],
            "the hold of the join ended, and what waits takes alpha anew"
        );
    }

    #[test]
    fn a_release_is_asked_again_only_on_a_listing_newer_than_its_start() {
        let mut leases = holding_alpha();
        leases.step(Event::Listing(listing(
            2,
            &[(ALPHA, lease_of(me(), false))],
        )));
        let released = leases.step(Event::Wanted(BTreeMap::new()));
        let done = leases.step(called(
            ALPHA,
            the_call(&released, Request::Release),
            Outcome::Answered,
        ));
        assert_eq!(done, [], "the listing it started under");
        let newer = leases.step(Event::Listing(listing(
            3,
            &[(ALPHA, lease_of(me(), false))],
        )));
        assert_eq!(calls(&newer), [(ALPHA, Request::Release)]);
    }

    /// The robots of a run of the property test.
    const ROBOTS: [&str; 3] = [ALPHA, BRAVO, "charlie"];

    /// The daemon's book as the property test keeps it, by the rules of
    /// robot_leases.v1: the robots it lists, the lease of each robot, the
    /// halt and the revision, which each change moves on.
    #[derive(Debug)]
    struct Book {
        robots: BTreeSet<String>,
        leases: BTreeMap<String, Lease>,
        halted: bool,
        revision: u64,
    }

    impl Book {
        fn listing(&self) -> Listing {
            Listing {
                revision: self.revision,
                robots: self.robots.clone(),
                leases: self.leases.clone(),
                halted_by: self.halted.then(|| "mcp_inst".to_owned()),
            }
        }

        fn changed(&mut self) {
            self.revision += 1;
        }

        /// A take of `robot` by the hands, as the daemon serves it.
        fn take(&mut self, robot: &str) -> Result<(), String> {
            if self.halted {
                return Err("the stack is halted".to_owned());
            }
            if let Some(lease) = self.leases.get(robot).filter(|lease| lease.holder != me()) {
                return Err(format!("`{robot}` is leased by {}", lease.holder.instance));
            }
            self.leases.insert(robot.to_owned(), lease_of(me(), false));
            self.changed();
            Ok(())
        }

        /// A release of `robot` by the hands, as the daemon serves it.
        fn release(&mut self, robot: &str) -> Result<(), String> {
            match self.leases.get(robot) {
                Some(lease) if lease.holder == me() => {
                    self.leases.remove(robot);
                    self.changed();
                    Ok(())
                }
                _ => Err(format!("the hands hold no lease of {robot}")),
            }
        }

        /// A move check of `robot` by the hands, a lease holder.
        fn check_move(&self, robot: &str) -> Checked {
            let allowed = !self.halted
                && self
                    .leases
                    .get(robot)
                    .is_some_and(|lease| lease.open || lease.holder == me());
            match allowed {
                true => Checked::MayMove {
                    revision: self.revision,
                },
                false => Checked::Refused("not allowed".to_owned()),
            }
        }

        /// Ends every lease of the hands: the robots whose lease ended.
        fn end_leases_of_the_hands(&mut self) -> Vec<String> {
            let mine: Vec<String> = self
                .leases
                .iter()
                .filter(|(_, lease)| lease.holder == me())
                .map(|(robot, _)| robot.clone())
                .collect();
            for robot in &mine {
                self.leases.remove(robot);
                self.changed();
            }
            mine
        }
    }

    /// One run of the property test: the leases, the daemon's book, the
    /// listings of the book that the `changes` goal has yet to deliver, in
    /// order, what the hands want of each robot, the calls and retries in
    /// flight, and the robots whose take or join stopped them since the
    /// hands last wanted them.
    struct World {
        leases: Leases,
        book: Book,
        undelivered: VecDeque<Listing>,
        wanted: BTreeMap<String, Want>,
        in_flight: Vec<(String, Id, Request)>,
        retries: Vec<(String, Id)>,
        stopped: BTreeSet<String>,
        generation: u64,
    }

    impl World {
        /// The hands and the daemon of a stack that lists `robots`.
        fn start(robots: &[&str]) -> World {
            let mut world = World {
                leases: Leases::new(me()),
                book: Book {
                    robots: robots.iter().map(|robot| (*robot).to_owned()).collect(),
                    leases: BTreeMap::new(),
                    halted: false,
                    revision: 0,
                },
                undelivered: VecDeque::new(),
                wanted: BTreeMap::new(),
                in_flight: Vec::new(),
                retries: Vec::new(),
                stopped: BTreeSet::new(),
                generation: 0,
            };
            world.restart_goals();
            world
        }

        fn holds(&self, robot: &str) -> bool {
            self.leases
                .robots
                .get(robot)
                .is_some_and(|kept| kept.hold.is_some())
        }

        fn step(&mut self, event: Event) {
            for effect in self.leases.step(event) {
                match effect {
                    Effect::Ask(Ask::Call {
                        robot,
                        call,
                        request,
                    }) => {
                        assert!(
                            self.in_flight.iter().all(|(r, _, _)| *r != robot),
                            "one call at a time on {robot}"
                        );
                        if request == Request::Release {
                            assert!(!self.holds(&robot), "no release of a held robot");
                        }
                        self.in_flight.push((robot, call, request));
                    }
                    Effect::Ask(Ask::StartRetry { robot, timer }) => {
                        self.retries.push((robot, timer))
                    }
                    Effect::Admit { robot } => {
                        self.check_drivable(&robot, "admitted");
                        self.wanted.insert(robot, Want::Keep);
                    }
                    // A refused join leaves the hold to what drives the robot.
                    Effect::Refuse { robot, .. } if self.holds(&robot) => {
                        self.wanted.insert(robot, Want::Keep);
                    }
                    Effect::Refuse { robot, .. } | Effect::LetGo { robot, .. } => {
                        self.wanted.remove(&robot);
                        self.stopped.remove(&robot);
                    }
                }
            }
        }

        /// The book changed: the `changes` goal delivers its listing in
        /// turn.
        fn book_changed(&mut self) {
            self.undelivered.push_back(self.book.listing());
        }

        /// The goal delivers its oldest listing yet to come, or the newest
        /// listing again when every one came.
        fn deliver(&mut self) {
            let listing = self
                .undelivered
                .pop_front()
                .unwrap_or_else(|| self.book.listing());
            self.step(Event::Listing(listing));
        }

        /// The goals start again: the new `changes` goal delivers the book as
        /// it stands, in turn, and nothing of the goal before it.
        fn restart_goals(&mut self) {
            self.generation += 1;
            self.undelivered.clear();
            self.step(Event::GoalsStarted {
                generation: self.generation,
            });
            self.book_changed();
        }

        fn want(&mut self, robot: &str, want: Option<Want>) {
            match want {
                Some(want) => {
                    self.wanted.insert(robot.to_owned(), want);
                }
                None => {
                    self.stopped.remove(robot);
                    self.wanted.remove(robot);
                }
            }
            self.step(Event::Wanted(self.wanted.clone()));
        }

        /// Answers the call in flight at `index`; `answers` false loses the
        /// answer, and `reaches` says whether a lost call reached the daemon.
        fn answer(&mut self, index: usize, answers: bool, reaches: bool) {
            let (robot, call, request) = self.in_flight.remove(index);
            let lands = answers || reaches;
            let silent = || DAEMON_SILENT.to_owned();
            let revision = self.book.revision;
            let event = match request {
                Request::Take => {
                    let taken = match lands {
                        true => self.book.take(&robot),
                        false => Err(String::new()),
                    };
                    let outcome = match (answers, taken) {
                        (false, _) => Outcome::Unanswered(silent()),
                        (true, Ok(())) => Outcome::Answered,
                        (true, Err(why)) => Outcome::Refused(why),
                    };
                    called(&robot, call, outcome)
                }
                Request::Release => {
                    let released = match lands {
                        true => self.book.release(&robot),
                        false => Err(String::new()),
                    };
                    let outcome = match (answers, released) {
                        (false, _) => Outcome::Unanswered(silent()),
                        (true, Ok(())) => Outcome::Answered,
                        (true, Err(why)) => Outcome::Refused(why),
                    };
                    called(&robot, call, outcome)
                }
                Request::Stop => {
                    let outcome = match answers {
                        true => Outcome::Answered,
                        false => Outcome::Unanswered(format!("{robot} did not answer")),
                    };
                    if answers && self.wanted.contains_key(&robot) {
                        self.stopped.insert(robot.clone());
                    }
                    called(&robot, call, outcome)
                }
                Request::CheckMove => {
                    let outcome = match answers {
                        true => self.book.check_move(&robot),
                        false => Checked::Unanswered(silent()),
                    };
                    checked(&robot, call, outcome)
                }
            };
            if self.book.revision != revision {
                self.book_changed();
            }
            self.step(event);
        }

        /// The director takes, opens, closes or releases its lease of `robot`.
        fn director_acts(&mut self, robot: &str, act: u8) {
            let held_by_director = self
                .book
                .leases
                .get(robot)
                .is_some_and(|lease| lease.holder == director());
            match (act, held_by_director) {
                (0, false) if !self.book.halted && !self.book.leases.contains_key(robot) => {
                    self.book
                        .leases
                        .insert(robot.to_owned(), lease_of(director(), false));
                }
                (1, true) | (2, true) => {
                    let lease = self.book.leases.get_mut(robot).expect("held");
                    lease.open = act == 1;
                }
                (3, true) => {
                    self.book.leases.remove(robot);
                }
                _ => return,
            }
            self.book.changed();
            self.book_changed();
        }

        fn halt(&mut self, halted: bool) {
            if self.book.halted == halted {
                return;
            }
            self.book.halted = halted;
            self.book.changed();
            let ended = match halted {
                true => {
                    let every: Vec<String> = self.book.leases.keys().cloned().collect();
                    self.book.leases.clear();
                    self.book.changed();
                    every
                }
                false => Vec::new(),
            };
            self.book_changed();
            self.lease_ends(ended, "the stack is halted");
        }

        fn lease_ends(&mut self, robots: Vec<String>, why: &str) {
            for robot in robots {
                self.step(Event::LeaseEnded {
                    robot,
                    why: why.to_owned(),
                });
            }
        }

        /// A goal of the fleet ends: the daemon ends every lease of the
        /// hands, and both goals start again.
        fn goals_end(&mut self) {
            self.book.end_leases_of_the_hands();
            self.step(Event::GoalsDown {
                down: Down::Starting,
                why: "the lease goal of the fleet ended".to_owned(),
            });
            self.restart_goals();
        }

        /// The daemon ends the hands' lease of `robot`, as a stack reset does.
        fn reset(&mut self, robot: &str) {
            let held = self
                .book
                .leases
                .get(robot)
                .is_some_and(|lease| lease.holder == me());
            if !held {
                return;
            }
            self.book.leases.remove(robot);
            self.book.changed();
            self.book_changed();
            self.lease_ends(vec![robot.to_owned()], "a stack reset");
        }

        fn fire_retry(&mut self, index: usize) {
            let (robot, timer) = self.retries.remove(index);
            self.step(Event::RetryDue { robot, timer });
        }

        /// What drives `robot` may: the hands want it, its take or join
        /// stopped it since they last wanted it, and, once every listing
        /// came, the daemon's book lets them move it.
        fn check_drivable(&self, robot: &str, how: &str) {
            assert!(self.wanted.contains_key(robot), "{robot} {how} unwanted");
            assert!(self.stopped.contains(robot), "{robot} {how} unstopped");
            if self.undelivered.is_empty() {
                assert!(
                    matches!(self.book.check_move(robot), Checked::MayMove { .. }),
                    "{robot} {how} against the book {:?}",
                    self.book
                );
            }
        }

        /// Each robot that something may join at once is drivable.
        fn check(&self) {
            for robot in &self.book.robots {
                if self.leases.joins_at_once(robot, true) {
                    self.check_drivable(robot, "joined at once");
                }
            }
        }

        /// Nothing wanted, every listing delivered, and every call answered
        /// and every retry run until none is left.
        fn settle(&mut self) {
            self.wanted.clear();
            self.stopped.clear();
            self.step(Event::Wanted(BTreeMap::new()));
            for _ in 0..50 {
                while !self.undelivered.is_empty() {
                    self.deliver();
                }
                if self.in_flight.is_empty() && self.retries.is_empty() {
                    return;
                }
                while !self.in_flight.is_empty() {
                    self.answer(0, true, true);
                }
                while !self.retries.is_empty() {
                    self.fire_retry(0);
                }
                self.deliver();
            }
            panic!("the calls never end: {:?}", self.in_flight);
        }
    }

    /// Whatever the daemon, the director and the hands do, in any order,
    /// with each listing coming late, the hands drive a robot only once its
    /// take or join and its stop answered and while the daemon lets them move
    /// it, run one call at a time per robot, release no robot they hold, and,
    /// once nothing is wanted and every call answers, hold no lease.
    #[hegel::test]
    fn the_hands_drive_only_what_they_took_and_stopped_and_keep_no_lease_after(
        tc: hegel::TestCase,
    ) {
        use hegel::generators as gs;
        let count = tc.draw(gs::integers::<usize>().min_value(1).max_value(ROBOTS.len()));
        let robots = &ROBOTS[..count];
        let mut world = World::start(robots);
        let steps = tc.draw(gs::integers::<usize>().min_value(1).max_value(60));
        for _ in 0..steps {
            let robot = robots[tc.draw(gs::integers::<usize>().max_value(count - 1))];
            match tc.draw(gs::integers::<u8>().max_value(7)) {
                0 => {
                    let want = [None, Some(Want::Keep), Some(Want::Drive)]
                        [tc.draw(gs::integers::<usize>().max_value(2))];
                    world.want(robot, want);
                }
                1 if !world.in_flight.is_empty() => {
                    let index =
                        tc.draw(gs::integers::<usize>().max_value(world.in_flight.len() - 1));
                    let answers = tc.draw(gs::booleans());
                    let reaches = tc.draw(gs::booleans());
                    world.answer(index, answers, reaches);
                }
                2 => world.director_acts(robot, tc.draw(gs::integers::<u8>().max_value(3))),
                3 => world.halt(tc.draw(gs::booleans())),
                4 => world.goals_end(),
                5 => world.reset(robot),
                6 if !world.retries.is_empty() => {
                    let index = tc.draw(gs::integers::<usize>().max_value(world.retries.len() - 1));
                    world.fire_retry(index);
                }
                _ => world.deliver(),
            }
            world.check();
        }
        world.halt(false);
        world.settle();
        let kept: Vec<&String> = world
            .book
            .leases
            .iter()
            .filter(|(_, lease)| lease.holder == me())
            .map(|(robot, _)| robot)
            .collect();
        assert!(kept.is_empty(), "the hands keep the leases of {kept:?}");
    }
}
