"""The direct-tools mode: the ablation of code-as-policy.

The Director gets a fixed set of tools instead of `python`: observe, pick,
place on an object, place at a point, look from above, release, arms to
ready. Each call becomes a fixed cell that calls the same `brainlib.skills`
routine the code-as-policy mode uses, so the two modes differ only in whether
the model may write its own code. The cell text is built from validated
numbers only: no text of the model reaches the code.
"""

from __future__ import annotations

import math

def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "name": name,
        "description": description,
        "input_schema": {"type": "object", "properties": properties, "required": required, "additionalProperties": False},
        "strict": True,
    }


ARM = {"type": "string", "enum": ["auto", "left_arm", "right_arm"], "description": "The arm, or auto for the arm on the object's side."}

TOOLS = [
    _tool(
        "observe",
        "Move the arms out of the chest camera's view, capture a fresh chest RGB-D frame and measure the table top. "
        "Returns the annotated picture (numbered objects) and a table of each object's measured centre, size, colour "
        "and notes in the robot frame (x ahead, y to the robot's left, z up, meters). The numbers are valid until the next motion.",
        {},
        [],
    ),
    _tool(
        "pick",
        "Pick the object with number `instance` from the LAST observation from above and lift it. Fails when no grasp holds it.",
        {"instance": {"type": "integer", "description": "The object's number in the last observation."}, "arm": ARM},
        ["instance", "arm"],
    ),
    _tool(
        "place_on",
        "Put the held object on or into the object with number `instance` from the LAST observation (a plate, a bowl, a box, another object).",
        {"instance": {"type": "integer"}, "arm": ARM},
        ["instance", "arm"],
    ),
    _tool(
        "place_at",
        "Set the held object down on the table with its centre at robot-frame point (x, y), meters.",
        {"x": {"type": "number"}, "y": {"type": "number"}, "arm": ARM},
        ["x", "y", "arm"],
    ),
    _tool(
        "look_from_above",
        "Move a wrist camera 22 cm above robot-frame point (x, y) on the table, looking down, and return its picture (colour only). "
        "Use it to see what the chest camera cannot.",
        {"x": {"type": "number"}, "y": {"type": "number"}, "arm": ARM},
        ["x", "y", "arm"],
    ),
    _tool("release", "Open the gripper that holds an object, where it is.", {"arm": ARM}, ["arm"]),
    _tool("arms_to_ready", "Move both arms to the ready pose.", {}, []),
]

TOOL_NAMES = {tool["name"] for tool in TOOLS}

PRELUDE = """\
def _direct_instance(number):
    if "obs" not in globals():
        raise RuntimeError("no observation yet: call observe first")
    try:
        return obs.instance(number)
    except KeyError:
        raise RuntimeError(f"the last observation has no object {number}") from None
"""


def _arm(value: object) -> str:
    if value in (None, "auto"):
        return "None"
    if value not in ("left_arm", "right_arm"):
        raise ValueError(f"arm must be auto, left_arm or right_arm, not {value!r}")
    return repr(value)


def _number(value: object, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not low <= number <= high:
        raise ValueError(f"{name} must be between {low} and {high} m, not {number}")
    return number


def _instance(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 999:
        raise ValueError("instance must be an object number from the last observation")
    return value


def translate(name: str, args: dict) -> str:
    """The cell of one tool call (ValueError for a call that does not fit)."""
    if name == "observe":
        return PRELUDE + "obs = skills.observe()\n"
    if name == "pick":
        return PRELUDE + f"_result = skills.pick(_direct_instance({_instance(args.get('instance'))}), arm={_arm(args.get('arm'))})\nprint(_result)\n"
    if name == "place_on":
        return PRELUDE + f"_result = skills.place_on(_direct_instance({_instance(args.get('instance'))}), arm={_arm(args.get('arm'))})\nprint(_result)\n"
    if name == "place_at":
        x = _number(args.get("x"), "x", -1.0, 1.5)
        y = _number(args.get("y"), "y", -1.5, 1.5)
        return (
            PRELUDE
            + "if 'obs' not in globals():\n    raise RuntimeError('no observation yet: call observe first')\n"
            + f"_result = skills.place_at({x!r}, {y!r}, surface_z=obs.scene.plane.z_at({x!r}, {y!r}), arm={_arm(args.get('arm'))})\nprint(_result)\n"
        )
    if name == "look_from_above":
        x = _number(args.get("x"), "x", -1.0, 1.5)
        y = _number(args.get("y"), "y", -1.5, 1.5)
        surface = "obs.scene.plane.height_z if 'obs' in globals() else None"
        return f"_frame = skills.look_from_above({x!r}, {y!r}, arm={_arm(args.get('arm'))}, surface_z={surface})\n"
    if name == "release":
        return f"print(skills.release({_arm(args.get('arm'))}))\n"
    if name == "arms_to_ready":
        return "skills.arms_to_ready(force=True)\nprint('arms at the ready pose')\n"
    raise ValueError(f"unknown tool {name}")


SYSTEM = """\
You are the Real-time Intelligence Brain of a Peppy robot. A user gives you a physical task for one robot that stands at a work surface. You act only through the tools: observe, pick, place_on, place_at, look_from_above, release, arms_to_ready, and finish. You see the world only through the robot's cameras; you have no map and no simulator access.

# How to work
1. The first message holds a fresh observation: a picture with numbered objects and a table of their measured positions and sizes in the robot frame (x ahead, y to the robot's left, z up, meters). Match the user's words to the numbers by looking at the picture. Object numbers are valid only for the last observation: observe again after any motion before you use a number.
2. Act in small steps and check each result. After a place, observe again and check where the object stands.
3. When a step fails, change something (the other arm, observe again, look from above) instead of repeating it. After two or three failed attempts of different kinds, stop and report.
4. Finish with the finish tool. Use success only when an observation after your last motion shows the goal holds. Use infeasible when the request cannot be done here (the object is not there after a search, it is out of reach), failed when you tried and could not, partial when only some of it holds, uncertain when your observations cannot tell.
5. Leave objects that the task does not name where they are.
"""
