"""Simulator-independent live receiver loop shared by every robot backend.

OpenUp Cube Stack publishes ``CubeStack/Map`` snapshots; ``LiveMapQueue`` turns
them into add/move/delete/reset commands, and a backend executes each one. This
module owns the loop that connects the two, so every simulator prints the same
``ready:``, ``started:``, ``completed:`` and ``live complete:`` lines that OpenUp's
``verify_simulation.py`` checks.

A backend (see ``cube_stack_planner.LiveScenePlanner``) provides:

- ``options.pool_per_color``, and ``live_client`` / ``live_queue`` attributes;
- ``place_live_cube``, ``move_live_cube``, ``delete_live_cube`` (each takes a
  ``PiecePlacement``) and ``reset_live_scene()``;
- ``_sample_physical_state(queue)``: record actual poses in ``queue.realized``;
- ``_step()``: advance one simulation step, calling ``pump_and_check``;
- ``_start_recording()`` and ``_stop_recording(settle=False)``;
- ``clear_carried()``;
- ``_initialize_poses()``: home the robot; under protocol 4 ``run_live`` calls it
  once the table grants this controller its inventory;
- optionally ``run_live(queue, client, max_cubes)``, used by ``live_main`` in place
  of this module's ``run_live`` (a backend's version must delegate to it);
- optionally ``idle_sleep`` (seconds to sleep between idle steps);
- optionally ``reports_misplaced``: true for a physics backend that attempts each
  placement once and reports where pieces really came to rest. Such a backend's
  ``TransferUnreachable`` ends only the active command (``unplaced:``), not the
  session.
"""
from dataclasses import replace
import math
import random
import time

import numpy as np

from cube_stack_discovery import DEFAULT_INTERVAL, InventoryDiscovery
from cube_stack_layout import quaternion_to_rotation


class ResetRequested(Exception):
    """Unwind a trajectory at a simulation step for an explicit session reset."""


class TransferUnreachable(RuntimeError):
    """No robot plan reaches a transfer; raised before anything moves."""


GRANT_WAIT = 0.01  # seconds between pumps while a protocol-4 grant is missing


def pump_and_check(client, queue=None):
    """Receive pending maps; stop the current motion if the session halted or reset.

    Under protocol 4 a command runs only while this controller holds the table's
    inventory grant. If the grant is lost mid-command (a disconnect), motion holds
    here until it returns. Returns False when the caller is idle without the grant
    and should not advance its simulation, True otherwise.
    """
    if client is None:
        return True
    queue = queue if queue is not None else client.queue
    while True:
        client.pump()
        if queue.halted:
            raise RuntimeError(f"HALTED: {queue.halt_reason}")
        if queue.reset_pending:
            raise ResetRequested()
        if not getattr(queue, "inventory_limited", False) or queue.command_authorized:
            return True
        if queue.active is None:
            return False
        time.sleep(GRANT_WAIT)


def wait_for_first_map(queue, client, receive_only=False, max_cubes=0, timeout=0):
    """Pump until the first map arrives and, under protocol 4, the inventory grant.

    For receive-only, pump until ``max_cubes`` have been accepted. Returns True
    when a receive-only diagnostic has finished.
    """
    deadline = time.monotonic() + timeout if timeout else None
    while receive_only or not queue.command_authorized:
        client.pump()
        if queue.halted:
            raise RuntimeError(f"HALTED: {queue.halt_reason}")
        if receive_only and queue.layout is not None and max_cubes and queue.accepted_count >= max_cubes:
            print(f"receive-only complete: session={queue.session_id} accepted={queue.accepted_count} completed=0", flush=True)
            return True
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for a live map, inventory grant, or requested cube count")
        if receive_only or not queue.command_authorized:
            time.sleep(0.01)
    return False


def run_live(backend, queue, client, max_cubes=0):
    """Start commands and publish actual state only at outer-loop boundaries.

    ``backend._step`` only receives/enqueues. Under protocol 4 nothing runs
    without the table's inventory grant; the arms are homed and discovery starts
    once the grant is held, and again after each reset. A finite run
    (``max_cubes``) drains its final Inventory and RobotState before returning.
    """
    backend.live_client = client
    backend.live_queue = queue
    backend._start_recording()
    idle_sleep = getattr(backend, "idle_sleep", 0.01)
    limited = getattr(queue, "inventory_limited", False)
    print(f"ready: session={queue.session_id} pool_per_color={backend.options.pool_per_color}", flush=True)
    try:
        while not max_cubes or queue.completed_count < max_cubes:
            client.pump()
            if queue.halted:
                raise RuntimeError(f"HALTED: {queue.halt_reason}")
            if limited:
                if not queue.command_authorized:
                    time.sleep(GRANT_WAIT)
                    continue
                if not queue.reset_pending and not queue.discovery.ready:
                    backend._initialize_poses()
                    queue.mark_inventory_ready()
            if not queue.reset_pending:
                backend._sample_physical_state(queue)
            command = queue.start_next()
            try:
                if command is None:
                    client.publish_robot_state()
                    backend._step()
                    time.sleep(idle_sleep)
                    continue
                if command.kind == "reset":
                    backend.reset_live_scene()
                elif command.kind == "add":
                    backend.place_live_cube(command.placement)
                elif command.kind == "move":
                    backend.move_live_cube(command.placement)
                elif command.kind == "delete":
                    backend.delete_live_cube(command.placement)
                queue.complete_active()
                if command.kind == "reset" and limited:
                    queue.mark_inventory_ready()
                backend._sample_physical_state(queue)
                if max_cubes and queue.completed_count >= max_cubes:
                    break  # the final state is drained below
                client.publish_robot_state()
            except ResetRequested:
                backend.clear_carried()
                queue.cancel_active_for_reset()
            except TransferUnreachable as error:
                # A backend that reports misplaced pieces leaves an unreachable
                # piece where it is and carries on; any other backend halts.
                if not getattr(backend, "reports_misplaced", False):
                    raise
                backend.clear_carried()
                queue.fail_attempt(str(error))
                backend._sample_physical_state(queue)
                client.publish_robot_state()
        if max_cubes:
            client.publish_robot_state(final=True)
    except BaseException as error:
        queue.fail_active(str(error) or type(error).__name__)
        backend.clear_carried()
        raise
    finally:
        # Saving a failed run must not advance the scene or issue commands.
        backend._stop_recording(settle=False)
    print(f"live complete: accepted={queue.accepted_count} completed={queue.completed_count}", flush=True)


def live_main(build_backend, host="127.0.0.1", port=9036, pool_per_color=30, receive_only=False,
              max_cubes=0, timeout=0, discovery_interval=DEFAULT_INTERVAL, discovery_seed=None):
    """Connect to OpenUp, build the backend from the first map, and run it.

    ``build_backend(layout, inventory_limited=...)`` returns a backend; it is
    called only after the first map arrives (and, under protocol 4, the table's
    inventory grant), because table size, staging and the pool depend on that
    map. ``inventory_limited`` tells the backend not to home the robot yet;
    ``run_live`` does that once it holds the grant.

    Every live receiver simulates discovering its ``pool_per_color`` supply
    (``cube_stack_discovery``); the table enables it by choosing protocol 4.
    """
    from cube_stack_stream import LiveMapQueue, LiveStreamClient

    def report(message):
        print(message, flush=True)

    discovery = None if receive_only else InventoryDiscovery(
        pool_per_color, interval=discovery_interval, rng=random.Random(discovery_seed))
    queue = LiveMapQueue(pool_per_color=pool_per_color, report=report,
                         discovery=discovery, receive_only=receive_only)
    client = LiveStreamClient(queue, host=host, port=port, report=report)
    try:
        print(f"waiting: CubeStack/Map at {host}:{port}", flush=True)
        if wait_for_first_map(queue, client, receive_only=receive_only,
                              max_cubes=max_cubes, timeout=timeout):
            return queue
        try:
            backend = build_backend(queue.layout, inventory_limited=queue.inventory_limited)
        except Exception as error:
            queue.fail_active(error)
            raise
        runner = getattr(backend, "run_live", None)
        if callable(runner):
            runner(queue, client, max_cubes=max_cubes)
        else:
            run_live(backend, queue, client, max_cubes=max_cubes)
        return backend
    finally:
        client.close()


def _yaw_and_tilt(rotation):
    """Yaw about +Z and the angle between the body's +Z axis and world +Z."""
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    tilt = math.acos(max(-1.0, min(1.0, float(rotation[2, 2]))))
    return yaw, tilt


POSITION_TOLERANCE = 0.01  # metres
ANGLE_TOLERANCE_DEG = 3.0


def pose_within_tolerance(position, quaternion, target_position, target_quaternion, length=1,
                          position_tolerance=POSITION_TOLERANCE, angle_tolerance_deg=ANGLE_TOLERANCE_DEG):
    """Whether a measured physical pose counts as the target pose.

    Yaw is compared modulo 90 degrees for a single cube, whose footprint repeats
    every quarter turn, and modulo 180 degrees for a glued bar.
    """
    offset = np.asarray(position, dtype=float) - np.asarray(target_position, dtype=float)
    if np.linalg.norm(offset) > position_tolerance:
        return False
    measured_yaw, measured_tilt = _yaw_and_tilt(quaternion_to_rotation(quaternion))
    target_yaw, target_tilt = _yaw_and_tilt(quaternion_to_rotation(target_quaternion))
    period = math.pi / 2 if length == 1 else math.pi
    yaw_error = abs((measured_yaw - target_yaw + period / 2) % period - period / 2)
    limit = math.radians(angle_tolerance_deg)
    return yaw_error <= limit and abs(measured_tilt - target_tilt) <= limit


def snap_to_target(measured, target, position_tolerance=POSITION_TOLERANCE,
                   angle_tolerance_deg=ANGLE_TOLERANCE_DEG):
    """Return ``target``'s pose when a measured physical pose is close enough, else ``measured``.

    Physics engines leave a placed body millimetres from its commanded pose. The
    queue (``placements_share_pose``), the planner and OpenUp all compare poses at
    1e-5, so a backend running real physics reports the exact target for a body
    within tolerance and the measured pose otherwise. A measured pose keeps that
    piece pending in OpenUp and lets the queue issue a corrective move.
    """
    if target is None or not pose_within_tolerance(
            measured.position, measured.quaternion, target.position, target.quaternion,
            getattr(target, "length", 1), position_tolerance, angle_tolerance_deg):
        return measured
    return replace(measured, position=tuple(target.position), quaternion=tuple(target.quaternion))
