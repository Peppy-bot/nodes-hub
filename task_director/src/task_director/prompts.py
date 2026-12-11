"""The Director's texts: the stable system text with the API manual, and the
first message of a task (the task, the robot, a fresh observation).

The manual is read from the docstrings and signatures of `brainlib`, the code
the cells run, so it describes exactly the functions a cell can call.
"""

from __future__ import annotations

import inspect
import textwrap
from types import ModuleType
from typing import Any, Iterable

SYSTEM_TEMPLATE = """\
You are the Real-time Intelligence Brain of a Peppy robot. A user gives you a physical task for one robot that stands at a work surface. You act only through Python cells that run in the robot's code worker: each cell calls the robot API described below. You see the world only through the robot's own cameras and measurements; you have no map, no object list and no simulator access.

# How to work
1. Look first. The first message holds a fresh observation from the chest camera: a picture with numbered marks on the objects that perception found on the support surface, and a table of their measured positions and sizes in the robot frame. Match the user's words to the marks by looking at the picture. When something the task needs is not in the observation, look again before you conclude it is absent: capture a fresh frame, look with a wrist camera from above the area, or move an arm that hides it.
2. Plan with numbers. Compute targets from measurements (instances, depth, the geometry helpers), never from guessed coordinates. Check reach before a motion when in doubt.
3. Act in small steps: one cell is one step (observe, pick, place, verify). Prefer the skills (`skills.pick`, `skills.place_on`, `skills.place_at`, `skills.observe`, `skills.look_from_above`). Write your own motion and geometry code when no skill fits the goal (spacing, ordering, alignment, pushing, an unusual grasp); the robot and geometry functions are there for that.
4. Check every step. After a pick, check the grasp held (the skill reports the gripper opening; a wrist picture shows the object between the fingers). After a place, observe again and check where the object stands now. Objects slip, roll and get knocked; never assume an earlier observation still holds after a motion.
5. Recover with a change, not a blind repeat. When a step fails, read the error and the measured state, then change something: re-observe, use the other arm, another grasp angle or height, another viewpoint. After two or three failed attempts of different kinds at one goal, stop and report.
6. Finish honestly with the finish tool. Use success only when a fresh observation after your last motion shows the goal holds, and say what you measured. Use infeasible when the request cannot be done here (the object is not there after an active search, it is out of reach, the request contradicts itself), failed when you tried and could not, partial when only some of it holds, uncertain when your observations cannot tell.

# Rules
- Leave objects that the task does not name where they are. If you must move one out of the way, say so and put it back when that is part of the task's spirit.
- Clear the chest camera's view before a verification capture (`skills.observe()` moves the arms to their ready posture first).
- Robot frame: x ahead, y to the robot's left, z up; meters and radians. A grasp point's approach axis is its +z, the closing axis its +y.
- Print short summaries, not arrays. Show at most a few images per cell with `show()`.
- Call `progress("...")` with one short sentence for the user at the start of each major step, in everyday words: name objects as the user does ("the red cube"), not by instance numbers, and leave out skills, backends and cameras.
- Motion results, refusals and failures come back as values or as `RobotError` with `outcome` (refused, failed, cancelled, unavailable, blocked), `failure_kind` and `message`. A refusal (the robot would not take the call, such as `rejected` arguments) is not fixed by retrying the same call: change the call or report it.
- Budgets are limited (rounds, robot actions, wall time). Do not waste them on repeated identical attempts.

# Robot API
{manual}
"""

FIRST_MESSAGE_TEMPLATE = """\
Task from the user: {task}

Robot: {robot_line}
Budgets: {budgets}

{observation_text}"""


def first_line(text: str | None) -> str:
    return (text or "").strip().split("\n\n")[0].replace("\n", " ").strip()


def describe_callable(name: str, function: Any, *, full: bool = True) -> str:
    """`name(signature)` and its docstring, indented."""
    try:
        signature = str(inspect.signature(function))
    except (TypeError, ValueError):
        signature = "(...)"
    doc = inspect.getdoc(function) or ""
    if not full:
        doc = first_line(doc)
    body = textwrap.indent(doc, "    ") if doc else ""
    return f"{name}{signature}\n{body}".rstrip()


def public_members(owner: Any) -> Iterable[tuple[str, Any]]:
    for name, member in inspect.getmembers(owner):
        if name.startswith("_"):
            continue
        if inspect.isfunction(member) or inspect.ismethod(member) or inspect.isclass(member):
            yield name, member


def module_section(title: str, prefix: str, module: ModuleType, names: Iterable[str] | None = None, *, full: bool = True) -> str:
    """The public functions and classes of a module, in the module's `__all__` order when it has one."""
    chosen = list(names) if names is not None else list(getattr(module, "__all__", []))
    if not chosen:
        chosen = [name for name, member in public_members(module) if getattr(member, "__module__", "") == module.__name__]
    lines = [f"## {title}"]
    module_doc = first_line(inspect.getdoc(module))
    if module_doc:
        lines.append(module_doc)
    for name in chosen:
        member = getattr(module, name, None)
        if member is None:
            continue
        if inspect.isclass(member):
            lines.append(describe_callable(f"{prefix}{name}", member, full=full))
            for method_name, method in public_members(member):
                if inspect.isfunction(method) and method.__qualname__.startswith(member.__name__):
                    lines.append(textwrap.indent(describe_callable(f".{method_name}", method, full=False), "  "))
        else:
            lines.append(describe_callable(f"{prefix}{name}", member, full=full))
    return "\n\n".join(lines)


def object_section(title: str, prefix: str, obj: Any) -> str:
    """The public methods of an API object such as `robot`, with their docstrings."""
    lines = [f"## {title}"]
    doc = first_line(inspect.getdoc(type(obj)))
    if doc:
        lines.append(doc)
    for name, member in public_members(obj):
        if inspect.ismethod(member) or inspect.isfunction(member):
            lines.append(describe_callable(f"{prefix}{name}", member))
        elif not inspect.isclass(member) and hasattr(member, "__class__") and type(member).__module__.startswith("brainlib"):
            lines.append(object_section(f"{title}: {name}", f"{prefix}{name}.", member))
    return "\n\n".join(lines)


# The policy functions that need the robot's existing Peppy brain backend.
BRAIN_BACKEND_POLICY_FUNCTIONS = frozenset({"peppy_brain_pick_place"})


def brain_backend_unavailable_line(reason: str) -> str:
    """The one line of the manual that replaces the brain backend's entries."""
    return f'The robot\'s existing Peppy brain backend (`brain.*` and `policies.run("peppy_brain.pick_place")`) is unavailable in this deployment: {reason}. Its calls are refused; use robot, skills and perception.'


def api_manual(brain_backend_withheld: str | None = None) -> str:
    """The manual of everything a cell starts with. With
    `brain_backend_withheld` (the reason), the brain backend's entries are
    left out and one line says why."""
    from brainlib import api, geometry, perception, policies, skills

    names = "robot, vlm" if brain_backend_withheld else "robot, brain, vlm"
    policy_names = [name for name in policies.__all__ if not (brain_backend_withheld and name in BRAIN_BACKEND_POLICY_FUNCTIONS)]
    if brain_backend_withheld:
        brain_section = brain_backend_unavailable_line(brain_backend_withheld)
    else:
        brain_section = object_section("brain: the robot's existing Peppy brain backend (its own detector and scripted grasping)", "brain.", api.brain)
    sections = [
        f"Names a cell starts with: {names}, show, progress, skills, policies, perception, geometry, RobotError, Frame, np (numpy), cv2, math, time. Variables persist between cells of a task.",
        object_section("robot: the robot's sensors and motion", "robot.", api.robot),
        module_section("skills: tested manipulation and observation routines", "skills.", skills),
        skills.catalog(),
        module_section("policies: whole sub-tasks behind one interface, verified by a fresh observation", "policies.", policies, policy_names),
        module_section("perception: table-top scene measurement", "perception.", perception),
        module_section("geometry: frames, quaternions, projection", "geometry.", geometry, full=False),
        brain_section,
        object_section("vlm: ask the vision-language model about pictures", "vlm.", api.vlm),
        describe_callable("show", api.show),
        describe_callable("progress", api.progress),
        describe_callable("RobotError", api.RobotError, full=True),
        describe_callable("Frame", api.Frame, full=True),
    ]
    return "\n\n".join(section for section in sections if section)


def system_text(brain_backend_withheld: str | None = None) -> str:
    return SYSTEM_TEMPLATE.format(manual=api_manual(brain_backend_withheld))


def robot_line(info: dict) -> str:
    arms = ", ".join(f"{arm['name']} (gripper {arm.get('gripper', '?')})" for arm in info.get("arms", []))
    cameras = ", ".join(
        f"{camera['name']} ({camera.get('kind', '?')}{', on ' + camera['carried_by'] if camera.get('carried_by') else ''})"
        for camera in info.get("cameras", [])
    )
    return f"{info.get('robot', '?')} ({info.get('model', '?')}); robot frame {info.get('robot_frame', '?')}; arms: {arms}; cameras: {cameras}"


def first_message(task: str, info: dict, budgets: str, observation_text: str) -> str:
    return FIRST_MESSAGE_TEMPLATE.format(task=task.strip(), robot_line=robot_line(info), budgets=budgets, observation_text=observation_text.strip())
