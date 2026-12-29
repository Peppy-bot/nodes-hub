# openarm Nodes

[Peppy](https://github.com/Peppy-bot/peppy) nodes for the OpenArm bimanual robot (v1.0 and v2.0). The full stack lets you drive two 7-DOF arms and two grippers from your browser, against the real robot, Isaac Sim, MuJoCo, or Waldo. The nodes and the UI stay the same; only the launcher changes.

| Component | What it does |
|---|---|
| [`robot_initializer`](../robot_initializer) | the node every robot uses: joins a simulation as this robot's model, answers who the robot is on `get_identity`, the URDF and SRDF of its model on `get_description` and the park pose of each arm on `get_guide`, and aggregates per-limb readiness into `is_ready` |
| [`openarm_arm`](./arm) | drives one arm (7 joints), the one its `arm_id` places among its model's arms |
| [`openarm_gripper`](./gripper) | drives one gripper (v1.0 prismatic or v2.0 pinch, by the model the initializer names), the one its `gripper_id` places among its model's grippers |
| [`sim_mujoco`](../sim_mujoco) | MuJoCo simulation: stands any number of robots, of any model it carries, in one composed scene |
| [`sim_isaac`](../sim_isaac) | Isaac Sim simulation: stands any number of robots, of any model it carries, in one scene |
| `waldo` | Waldo simulation: stands any number of robots' limbs in one world, with a Bevy browser viewer; lives in the separate `private-nodes-hub` repository, not in this hub |
| [`openarm_backbone`](./backbone) | the bimanual motion authority: plans, governs and streams the moves of both arms and grippers |
| [`openarm_web_commander`](./web_commander) | browser control panel |
| [`openarm_ker`](./ker) | streams joint setpoints from a real leader arm |
| [`isaac_webviewer`](../isaac_webviewer) | serves the Isaac Sim WebRTC browser viewer |
| [`scene_commander`](../scene_commander) | browser scene/object/physics control for any simulation implementing the `scene_manipulation` and `object_state` contracts (the Isaac Sim simulation and the Waldo simulation): it edits the scene through `scene_manipulation` and reads the spawned objects through `object_state` |

A simulation implements the same `joint_link` and `gripper_link` contracts as the arm and gripper drivers, so the backbone writes to the simulation exactly as it writes to the real drivers and the backbone and the UI never know which simulation is underneath. Every robot joins its simulation through its own `robot_initializer`, which attaches it over the `simulation_robot` contract naming the copy it runs as and the model to stand. A simulation offers each part of each robot as an endpoint, on one slot per kind of part (`arms`, `grippers`, `rgb_cameras`, `rgbd_cameras`), named after the robot and the part: `arms/alpha.left_arm` is the left arm of robot `alpha`. A launcher links the backbone to the part alone (`left_arm: "simulation_inst/arms/left_arm"`), and Peppy puts the copy's name before it. The `simulation_robot` contract also answers whether the robot stands, which is the readiness the initializer reports: a robot is ready as soon as it stands, with a backbone linked to it or without one. An initializer that died and came back attaches the robot it already stands: the engine hands that robot's stay to the new goal, so a copy registering again changes nothing in the scene. `sim_mujoco`, `sim_isaac` and `waldo` each stand any number of robots in one scene, of any model they carry, an OpenArm of either generation beside an SO-101.

The third simulation, `waldo`, is published by the `private-nodes-hub` repository, and the launchers that run it by the `private-launchers-hub` repository. The launchers of [launchers-hub](https://github.com/Peppy-bot/launchers-hub), which this guide follows, run MuJoCo and Isaac Sim.

The [launchers](https://github.com/Peppy-bot/launchers-hub)
run robots as named copies: `simulation` runs one simulation and simulated
robots, `physical` the physical ones. Every simulation
stands as many simulated robots as join it, and physical robots join beside
the simulated ones on wall time.

### Who drives a limb

Each arm and each gripper has one writer at a time, by the write access that Peppy gives for it, and any number of readers. The backbone is the writer of the arm and gripper drivers, or of the simulation's endpoints, and a controller is the writer of the backbone's `leader_*` slots, one per limb: the browser panel and the KER lead with joints, a headset with poses. The backbone's `upstream_mode` names which of the two its arms take, and it refuses a writer of the other kind as it links, with a reason that names the slot to use.

Nothing waits for a writer. The drivers publish their measured states with no backbone, and the backbone starts, reports and runs its own moves with no controller, so a recorder or a panel can read a robot that nothing drives. When a writer's turn ends, the limb holds the last target it was commanded until the first setpoint of the next writer.

## 1. Prerequisites

- Ubuntu 22.04 or 24.04
- [Peppy](https://peppy.bot), installed with `curl -fsSL https://peppy.bot/install.sh | sh`
- Docker, running
- For Isaac only: an NVIDIA GPU with the [Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) configured

Clone this repo together with [contracts-hub](https://github.com/Peppy-bot/contracts-hub) (the contracts) and [launchers-hub](https://github.com/Peppy-bot/launchers-hub) (the stack launchers) so the paths below line up:

```text
ws/
├── contracts-hub/
├── launchers-hub/
└── nodes-hub/
```

## 2. Start the daemon and register the repos

The daemon builds, runs, and connects every node. Registering the repos is what lets it resolve nodes and contracts by name. The launcher depends on this, so don't skip it on a fresh machine.

```sh
peppy service serve &

peppy repo add /path/to/ws/contracts-hub
peppy repo add /path/to/ws/nodes-hub
peppy repo add /path/to/ws/launchers-hub
peppy repo refresh
```

`peppy repo refresh` walks the registered repos and ends with a summary like `Repository refresh complete. N node(s), M contract(s) found.` You can double-check what got registered with `peppy repo list`.

To run a development branch instead of main, register the repositories by git URL with `--ref` (and `--top` to override an existing registration) so peppy does not shadow them with main:

```sh
peppy repo add \
  https://github.com/Peppy-bot/nodes-hub.git \
  --ref feature/isaacsim-6.0.1-clean \
  --top

peppy repo add \
  https://github.com/Peppy-bot/contracts-hub.git \
  --ref modern-jaguar \
  --top

peppy repo add \
  https://github.com/Peppy-bot/launchers-hub.git \
  --ref feature/openarm-isaac-browser-stack \
  --top

peppy repo refresh
```

## 3. Build the nodes

Each `peppy node add <path> -sb` registers the node in the stack, generates its API code from the manifest and contracts, and builds its container. The first simulation build also pulls its base image (about 1 GB for MuJoCo and 7.5 GB for Isaac), so it gets a much larger idle timeout than the rest; without it the daemon kills the build mid-download.

MuJoCo stack:

```sh
peppy node add /path/to/ws/nodes-hub/sim_mujoco -sb --idle-timeout 18000
peppy node add /path/to/ws/nodes-hub/robot_initializer -sb --idle-timeout 1800
peppy node add /path/to/ws/nodes-hub/openarm/backbone -sb --idle-timeout 1800
peppy node add /path/to/ws/nodes-hub/openarm/web_commander -sb --idle-timeout 1800
```

For Isaac, swap the simulation node; the initializer, backbone, and commander are simulation-agnostic and don't need rebuilding:

```sh
peppy node add /path/to/ws/nodes-hub/sim_isaac -sb --idle-timeout 18000
```

The `cameras_sim` launcher option, on any simulation, additionally needs the camera relay nodes [`sim_rgb_camera`](../sim_rgb_camera) and [`sim_rgbd_camera`](../sim_rgbd_camera), which sit at the top of this repository because nothing in them is OpenArm-specific:

```sh
peppy node add /path/to/ws/nodes-hub/sim_rgb_camera -sb --idle-timeout 1800
peppy node add /path/to/ws/nodes-hub/sim_rgbd_camera -sb --idle-timeout 1800
```

Real robot:

```sh
peppy node add /path/to/ws/nodes-hub/robot_initializer -sb --idle-timeout 1800
peppy node add /path/to/ws/nodes-hub/openarm/arm -sb --idle-timeout 1800
peppy node add /path/to/ws/nodes-hub/openarm/gripper -sb --idle-timeout 1800
```

Both hardware generations run the same nodes. The robot's initializer takes the model, `openarm_v1` or `openarm_v2`, as its `model` argument and hands it to every other node of the robot: the backbone, the browser panel and the KER read it from the initializer's `robot_identity`, and each arm and gripper driver opens its CAN interface as it starts, so a missing or down interface fails the launch, then takes the model from the initializer's first `set_model` call, configures for it, and only then enables its motors. A driver whose model it does not drive answers that call with an error naming the models it drives, and stops.

After changing a node's code, rebuild it by re-running the same command with `--force` added.

Now verify everything built:

```sh
peppy stack list
```

Every node you added should show `Stage: Ready`. If one is stuck at an earlier stage, jump to Troubleshooting.

## 4. Launch the stack

The `openarm_simulation` launcher deploys one copy, `alpha`, a v2 with the
web commander, and the simulation is selected at launch; `physical` deploys
none and every robot joins it. These are separate sessions:

```sh
# Physical v2 with the web commander.
peppy stack launch physical
peppy stack join openarm:alpha --with openarm_v2

# Simulated v2 with the web commander; more robots join the same simulation.
peppy stack launch openarm_simulation                 # MuJoCo
peppy stack launch openarm_simulation --with isaac_sim
peppy stack join openarm_sim:bravo --set-arguments commander_inst.http_port=8766
```

Every simulation also stands a v1 (`--with openarm_v1` on the join), each catalogue
carrying both generations. A copy selects its own recorder (`lerobot_recorder`), camera rig
(`cameras_sim` for rendered v2 cameras) and robot commander (`web_commander`,
`ker_commander`, or `none`, which the stack's headset leads when the stack
runs one) with `with:` in the file or `--with` on join. Its ids carry
its name, `alpha_backbone_inst`; the simulation and scene control belong to the
stack. Removing a copy takes its robot out of the scene and leaves the
simulation running; `stack reset` stops everything. Every simulation stands
every robot that joins it, of either generation.
Physical robots join `physical`, each on its own machine:

```sh
peppy stack launch physical
peppy stack join openarm:alpha@jetson-1 --with openarm_v2
peppy stack join openarm:bravo@jetson-2 --with openarm_v1
peppy stack list
peppy stack remove bravo
peppy stack reset --federated
```

---

# Isaac browser stack: WebRTC viewer and Scene Commander

The Isaac stack streams to a plain browser over WebRTC and adds two browser tools on top of the simulation: the **Isaac viewer** (live video at `:8210`) and the **Scene Commander** (scene/object/physics control at `:8766`). This section covers the WebRTC configuration and what each tool does.

## Configure Isaac WebRTC

Isaac finds the address it advertises to the browser on its own. Fix the address only when a browser on another machine cannot reach the one Isaac picks.

Find the LAN IP address of the machine running Isaac Sim:

```bash
hostname -I
```

For example:

```text
192.168.1.120
```

The simulator reads the address and its two ports from the environment of its own instance: `PEPPY_ISAAC_PUBLIC_IP`, `PEPPY_ISAAC_SIGNAL_PORT` (49100 when unset) and `PEPPY_ISAAC_STREAM_PORT` (47998 when unset). A launch gives an instance the `env_vars` its launcher writes for it, no variable of the shell that launches, and only the proxy variables of the daemon's environment, so the address goes in a launcher file. In a checkout of `launchers-hub` on the machine that launches, add the variables to the simulator's instance in `simulation/fragments/isaac_sim.json5`:

```json5
instances: [{
  instance_id: "simulation_inst",
  env_vars: {
    PEPPY_ISAAC_PUBLIC_IP: "192.168.1.120",
    PEPPY_ISAAC_SIGNAL_PORT: "49100",
    PEPPY_ISAAC_STREAM_PORT: "47998",
  },
  arguments: { cameras_enabled: false, state_rate_hz: 60, robot_sender_grace_ms: 10000 },
}],
```

Replace `192.168.1.120` with the actual IP of the Isaac machine, then launch the file of that checkout by its path:

```bash
peppy stack launch /path/to/launchers-hub/openarm_simulation.json5 --with isaac_sim
```

Verify in the simulator's log, which names what it advertises:

```text
WebRTC streaming configuration: publicIp=192.168.1.120 signalPort=49100 streamPort=47998
```

Do not commit the IP address to the repository. The address may change when using DHCP or Wi-Fi.

## Open the Isaac browser viewer

Open:

```text
http://<ISAAC_HOST_IP>:8210
```

For example:

```text
http://192.168.1.120:8210
```

The browser viewer displays the live Isaac Sim stream. WebRTC uses:

```text
8210/TCP     Web viewer
49100/TCP    WebRTC signalling
47998/UDP    WebRTC media stream
```

If the viewer opens but the video does not connect, first verify that the configured public IP is reachable from the browser machine.

## Open Scene Commander

Open one of the URLs the launch prints under `Web pages:` as the `panel` of
`scene_commander_inst` (`peppy stack list` shows them again under `Instance
endpoints`). There is one URL for each address of the Isaac machine, on port
8766 when no other process holds it:

```text
http://<ISAAC_HOST_IP>:8766
```

When working directly on the Isaac machine:

```text
http://127.0.0.1:8766
```

Scene Commander is used to construct and modify the simulated environment while the simulator is running. It drives any simulation implementing the `scene_manipulation` contract and reads what is spawned there through that simulation's `object_state` contract: the Isaac Sim simulation and the Waldo simulation (`peppy stack launch openarm_simulation --with isaac_sim,web_scene_commander`).

### Scene controls

The **Scene** section allows you to:

- Select an Isaac environment
- Set the scene scale
- Load the selected scene, replacing the one currently loaded and removing every spawned object
- Clear the runtime scene

Scene assets are provided by the Isaac-side asset catalogue, so the exact catalogue can evolve without changing the web application. Isaac discovers that catalogue once its stage has loaded, a few minutes after launch, and the page shows a loading state and keeps asking until the catalogue is there.

Examples include warehouse and grid environments.

Runtime scenes are created under:

```text
/World/RuntimeScene
```

## Search and spawn objects

Scene Commander provides an asset search field.

Examples of searchable assets include:

```text
table
can
cracker
drill
block
bottle
```

For a selected object, configure:

```text
X position
Y position
Z position
Scale
Physics
Mass
```

Then press:

```text
Spawn Object
```

Isaac Sim or Waldo names each spawned object after its asset, adding `_2`, `_3` and so on while the name is taken, and assigns it a unique ID. The status line shows both once the object stands:

```text
name=red_block object_id=obj_626b16769f97
```

Isaac Sim creates its runtime objects under:

```text
/World/RuntimeObjects/<object_id>
```

## Object physics modes

Scene Commander supports three physics modes.

### None

```text
Physics = none
```

Use this for assets that should only be placed visually and should not participate in rigid-body physics.

This is useful for:

- initial layout
- visual props
- complex assets during placement testing

### Static

```text
Physics = static
```

Use this for fixed objects such as:

- tables
- shelves
- walls
- fixtures
- work surfaces

Static objects participate in collision but do not move dynamically.

### Dynamic

```text
Physics = dynamic
```

Use this for objects that should:

- fall under gravity
- collide
- be pushed
- be grasped
- be lifted
- receive external forces

Mass is specified in kilograms.

Example:

```text
Physics = dynamic
Mass = 0.5 kg
```

## Runtime Object controls

Every spawned object appears in the **Runtime Objects** section. The list is the simulation's `object_state` snapshot, which Scene Commander reads on demand and again after each edit, so a spawned, moved or removed object shows there once its action completes. A position is where the object was in that snapshot: a dynamic object shows where physics has carried it, not where it was spawned.

The object entry shows information such as:

```text
object_id
asset_id
physics mode
mass
scale
position
```

From this section you can:

```text
Move
Remove
Apply Force        dynamic objects only
```

### Move an object

Change its:

```text
X
Y
Z
```

coordinates and press:

```text
Move
```

This changes the object's runtime position without restarting Isaac Sim.

### Remove an object

Press:

```text
Remove
```

to delete that runtime object.

## Apply force to a dynamic object

Objects spawned with:

```text
Physics = dynamic
```

provide additional force controls.

The Runtime Object card contains:

```text
Force magnitude (N)
Duration (s)

+X    -X
+Y    -Y
+Z    -Z
```

For example:

```text
Mass       = 0.5 kg
Force      = 1.0 N
Duration   = 0.5 s
Direction  = +Y
```

Press:

```text
+Y
```

to apply:

```text
[0.0, 1.0, 0.0] N
```

in the Isaac world frame.

The force is automatically disabled after the selected duration.

For lightweight objects, start with small forces.

For example:

```text
0.1 kg object:
0.2 – 0.5 N

0.5 kg object:
0.5 – 2 N
```

Avoid starting with very large forces such as `20 N` on lightweight objects.

Force control is currently world-frame XYZ force control.

Torque and mouse-based viewport force manipulators are not currently exposed.

## Move the OpenArm robot root

Scene Commander also provides robot-root positioning.

Set:

```text
X
Y
Z
```

and use:

```text
Move Robot
```

to reposition the OpenArm base in the Isaac world.

This is useful when configuring new workcells or positioning the robot relative to tables, shelves and manipulation objects.

## Open openarm_web_commander

Open:

```text
http://<ISAAC_HOST_IP>:8765
```

or locally:

```text
http://127.0.0.1:8765
```

`openarm_web_commander` controls the robot itself.

## Typical workflow

A normal interactive session is:

```text
1. Launch the OpenArm Isaac stack

2. Open Isaac Viewer
   http://<IP>:8210

3. Open Scene Commander
   http://<IP>:8766

4. Load an environment

5. Search for a table or fixture

6. Spawn it as Static

7. Search for manipulation objects

8. Spawn them as Dynamic

9. Set appropriate mass

10. Use Runtime Objects to adjust positions

11. Apply small external forces if required

12. Open openarm_web_commander
    http://<IP>:8765

13. Move the arms and grippers

14. Observe everything live through the Isaac Viewer
```

## Ports summary

| Service | Port | Purpose |
|---|---:|---|
| Isaac Viewer | 8210/TCP | Browser interface |
| `openarm_web_commander` | 8765/TCP (preferred) | Arm and gripper control |
| Scene Commander | 8766/TCP (preferred) | Scene/object/physics control |
| WebRTC Signalling | 49100/TCP | Isaac WebRTC signalling |
| WebRTC Stream | 47998/UDP | Isaac WebRTC media |

## Current architecture

```text
                       Browser
                          |
         +----------------+---------------------+
         |                |                     |
         v                v                     v
   Isaac Viewer     Scene Commander   openarm_web_commander
      :8210              :8766                :8765
         |                |                     |
         |                v                     v
         |        sim_isaac              openarm_backbone
         |                ^                     |
         |                |                     |
         +----------------+---------------------+
                          |
                          v
                      Isaac Sim
```

---

## Troubleshooting

**`repo-node 'X:v1' not found in nodes.json5` when launching**
The repo that provides X was never registered with the daemon. Run the `peppy repo add` lines from step 2 followed by `peppy repo refresh`, then launch again.

**The simulation build dies partway through**
The base image download outlived the daemon's idle timeout. Re-run the add with `--idle-timeout 18000`. The Isaac image is large and the first build genuinely takes a while; later builds reuse the cached image and finish quickly.

**A node won't reach `Stage: Ready`**
Rebuild it and read the build log peppy prints on failure:
```sh
peppy node add /path/to/ws/nodes-hub/openarm/<node> -sb --force --idle-timeout 1800
```

**The stack launches but the arms don't respond**
The sim keeps loading after `Launch complete`, and Isaac can take a minute. Watch its log until the world is up:

```sh
peppy node info sim_mujoco:v1   # or sim_isaac:v1
```

**A move finishes with "reached (target clamped to joint limits)"**
Not an error. The requested angle was beyond that joint's physical range, so the arm went as far as the model allows and reported success there.

**The Isaac stream is a black screen**
Stop the stack, clear the shader cache with `rm -rf ~/.cache/isaac-sim`, and launch again.

**A commander panel is not on 8765 or 8766, or the MuJoCo viewer is not on 23818**
Both commanders and the MuJoCo viewer prefer their configured port and take one
from the operating system when another process holds it, so a second copy on a
host comes up on a port of its own. The URLs the launch printed under
`Web pages:` carry the port each took, and so do `peppy stack list` and
`peppy node info`:

```bash
peppy node info openarm_web_commander:v1     # or scene_commander:v1, sim_mujoco:v1; lists each instance's page URLs
```

## Adding an item to this repository

The [repository README](../README.md#adding-an-item-to-this-repository) covers it.
