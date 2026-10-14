# VR Cube Stacking with Genesis

An interactive dual-arm UR5e demonstration built with the Genesis physics
engine. A user selects red, green, or blue cubes in a 5 x 8 design panel and
places them on table anchors. In live mode, each placement is queued
immediately and executed by the corresponding robot arm.

## Features

- Real-time Tkinter design panel with cursor-following cube previews
- Multiple cubes and vertical stacking on the same anchor
- Red cubes handled directly by the right arm
- Green and blue cubes handled directly by the left arm
- Smooth minimum-jerk joint trajectories
- Sequential placement queue to avoid simultaneous-arm collisions
- Matching grid visualization in the design panel and Genesis
- Headless MP4 export

## Repository layout

```text
.
├── test_ur5e_robotiq_pose.py       # Genesis scene and robot controller
├── stacking_panel.py               # Interactive placement panel
├── vr_json_cube_stacking.py        # VR table-map importer and robot replay
├── cube_stack_layout.py           # Shared Genesis-free V2 map parser
├── cube_stack_stream.py           # Live stream decoder and acceptance queue
├── tests/                         # Parser, real TCP, and live lifecycle checks
├── example_table_data.json         # Example openup.cube_stack.map input
├── table_frame.png                 # VR table-frame convention
├── export_ur5e_robotiq_video.sh    # Headless video-export helper
└── zeus_description/
    ├── ur5e_robotiq_2f85.urdf
    └── meshes/                     # UR5e and Robotiq visual/collision meshes
```

The `outputs/` directory is created automatically when a video is exported.

## Requirements

- Python 3.10+ (live integration tested with Python 3.11)
- A graphical desktop for `--design`
- Tkinter (`python3-tk` on Ubuntu/Debian)
- FFmpeg for MP4 export

Create an environment and install the Python dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

On Ubuntu/Debian, the system packages can be installed with:

```bash
sudo apt-get install python3-tk ffmpeg
```

## Usage

Start the real-time interactive demonstration:

```bash
python3 test_ur5e_robotiq_pose.py --design
```

Select a color, move the virtual cube onto a grid anchor, and click to place
it. The placement enters the robot queue immediately. You can design another
cube while the current move is running. Click **Finish real-time demo** when
the pattern is complete; queued moves finish before the final comparison.

Run the built-in four-cube demonstration without the design panel:

```bash
python3 test_ur5e_robotiq_pose.py
```

Run the built-in demonstration without a viewer:

```bash
python3 test_ur5e_robotiq_pose.py --headless
```

Export a video to the default `outputs/` path:

```bash
./export_ur5e_robotiq_video.sh
```

Or choose the output path and adjust rendering options:

```bash
FPS=30 SPEED=1.5 ./export_ur5e_robotiq_video.sh demo.mp4
```

The Python entry point also accepts `--record [PATH]`, `--fps`, and `--speed`.

## Import a VR table map

Rebuild the included VR example with the dual-arm controller:

```bash
python3 vr_json_cube_stacking.py
```

Pass another compatible map as the positional argument:

```bash
python3 vr_json_cube_stacking.py path/to/table_data.json
```

The importer reads `cube_size`, `table`, `position`, and each flattened
row-major `object_to_table` matrix. It validates that the matrix rotation is
scaled by `cube_size`, then applies this frame conversion:

```text
VR +X (right)       -> Genesis +Y
VR +Y (up)          -> Genesis +Z
VR +Z (down-screen) -> Genesis -X
```

The importer preserves 8 cm cubes at their original size (the example map has
a scale factor of `1.0`). The table and all object translations use the same
scale. Its center is derived from the imported table depth so that its near
edge remains at Genesis `X = 0.06 m`, clear of the robot rack.

By default, the arms perform smooth pick-and-place trajectories while the
cubes follow the tools kinematically and are locked at the transformed JSON
poses. This faithfully replays layouts that the VR editor permits even when
they are not dynamically stable under Genesis contact physics.

Use free rigid bodies instead to test the design's physical stability:

```bash
python3 vr_json_cube_stacking.py --physical
```

The example's overhanging blue stack is expected to tip in physical mode.
Headless execution and video recording are also supported:

```bash
python3 vr_json_cube_stacking.py --headless --speed 3
python3 vr_json_cube_stacking.py --record outputs/vr_json_cube_stacking.mp4
```

## Connect the OpenUp Cube Stack table live

Start the OpenUp table with `/cube_stack/simulation_port` set to `9036`
(the Windows table configuration already sets it). The table sends complete
`CubeStack/Map` snapshots immediately after placements and at least once per
second while connected. Headset events continue on the separate port `9035`.
Then start the Genesis receiver:

```powershell
.\.venv\Scripts\python.exe vr_json_cube_stacking.py --live --host 127.0.0.1 --port 9036 --pool-per-color 30
```

On Linux/macOS with the environment active:

```bash
python3 vr_json_cube_stacking.py --live --host 127.0.0.1 --port 9036 --pool-per-color 30
```

The receiver waits for the first map, including an empty table, builds Genesis
once, and prints `ready` after scene initialization. It prebuilds 30 parked
8 cm cubes for each color before `scene.build()`. Each accepted addition
reserves one pool object and enters the queue in the table's placement order.
Imported positions and rotations remain arbitrary; the VR replay chooses the
arm on the target side of the table. `queued`, `started`, and `completed`
console messages distinguish accepted work from finished robot motion.
Network ingestion continues during trajectories, and only the outer loop
starts a placement.

Use the existing `--headless`, `--speed`, `--record`, `--fps`, and `--physical`
flags with `--live`. For a bounded headless run:

```powershell
.\.venv\Scripts\python.exe vr_json_cube_stacking.py --live --headless --max-cubes 3 --timeout 20
```

`--max-cubes N` stops after N completed placements in live mode; `0` runs
continuously. `--timeout SEC` limits the initial wait for table metadata and
does not interrupt a trajectory. Ctrl+C ends the session. A separate
receive-only diagnostic exercises the same real decoding, validation, pool
reservation, and queue acceptance without importing Genesis:

```powershell
.\.venv\Scripts\python.exe vr_json_cube_stacking.py --receive-only --host 127.0.0.1 --port 9036 --max-cubes 3 --timeout 20
```

Receive-only needs NumPy and Python but does not need Genesis. It exits with
status 0 once N cubes have been accepted, and reports `completed=0` because
no robot ran. Its timeout covers the entire diagnostic. A timeout, malformed
message, pool exhaustion, or rejected map exits with status 1. Omitting both
limits keeps receiving until Ctrl+C.

The wire format is two uint32 little-endian length-prefixed blocks: a JSON
header followed by the UTF-8 V2 `openup.cube_stack.map` payload. The header
uses `stream: CubeStack/Map`, `content_type: application/json`, a matching
`payload_bytes`, and a **string** containing JSON metadata with
`protocol_version: 1` and a per-table-process `session_id`. Each block is
limited to 64 MiB. The original table-local positions and scaled row-major
`object_to_table` matrices use the same parser as offline file replay.

Maps must keep the table metadata and every previously accepted cube record
unchanged. Repeated snapshots and reconnecting to the same table process
never duplicate queued, active, or completed cubes. Transport failures retry
without clearing accepted work. Moving/deleting cubes, changing table
metadata, starting another table process, exceeding a color pool, or an IK
failure produces a visible `HALTED` state and stops further robot commands.
A partial motion is never retried automatically. Begin a fresh simulation
explicitly after resolving the cause. Kinematic replay preserves requested
poses; `--physical` enables free rigid bodies to assess stability separately.

Run the complete test suite from this directory:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -v
```

For the parser/network/lifecycle suite on a machine without Genesis, use
`python -m unittest discover -s tests -v`. These tests use real localhost
sockets; the live motion boundary uses lightweight Genesis doubles. The
original `test_ur5e_robotiq_pose.py` is also an interactive demo and imports
Genesis during full repository discovery.

## Third-party robot assets

The URDF and robot meshes in `zeus_description/` were copied from the local
working assets, whose recorded source repository is
[JuoTungChen/ROS2_pick_and_place_UR5](https://github.com/JuoTungChen/ROS2_pick_and_place_UR5).
The copied asset directory did not contain a license file. Before publishing
this repository, verify the applicable redistribution and attribution terms
from that project and the upstream Universal Robots and Robotiq description
packages. This project does not assign a new license to those third-party
assets.

