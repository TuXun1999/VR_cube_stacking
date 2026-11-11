"""Physics placements attempted once, with misplaced pieces reported where they rest.

Everything here runs without Genesis: ``FakeBody`` stands in for a free rigid
body (pose plus velocity) behind the real ``PhysicalBlock`` adapter, and
``PhysicalFakeBackend`` lets each test decide where a released piece lands.
"""
import contextlib
from dataclasses import replace
import io
import math
from types import SimpleNamespace
import unittest

import numpy as np

from cube_stack_layout import (TARGET_CUBE_SIZE as TARGET, as_piece, parse_table_layout,
                               rotation_matrix_to_quaternion)
from cube_stack_receiver import TransferUnreachable, run_live
from cube_stack_stream import LiveMapQueue
from fake_backend import FakeBackend
from test_live_runner import Entity
from test_live_stream import cube, header, snapshot
from test_receiver_core import ScriptedClient, _ScriptDone
import vr_json_cube_stacking as genesis_backend
from vr_json_cube_stacking import ColorCubeDemo, PhysicalBlock

TIPPED = (math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0)  # 90 degrees about +X


class FakeBody(Entity):
    """A free rigid body: a pose and a six-component velocity."""

    def __init__(self, position):
        super().__init__(position)
        self.velocity = np.zeros(6)

    def get_dofs_velocity(self):
        return self.velocity.copy()

    def rest(self, position, quaternion=(1, 0, 0, 0)):
        self.position = np.array(position, dtype=float)
        self.quaternion = np.array(quaternion, dtype=float)


class PhysicalFakeBackend(FakeBackend):
    """FakeBackend whose pieces are PhysicalBlocks; ``landing`` decides where a release ends."""

    reports_misplaced = True

    def __init__(self, layout, landing=None):
        super().__init__(layout)
        self.options.physical = True
        for item in self.pool_cubes.values():
            item.block = PhysicalBlock(FakeBody(item.block.get_pos()), item.length)
        self.landing = landing or (lambda placement: (placement.position, placement.quaternion))

    def _transfer_block(self, block, placement):
        self.transfers.append((placement.cube_id, tuple(block.get_pos()), tuple(placement.position)))
        block.set_pos(placement.position)
        block.set_quat(placement.quaternion)
        block.entity.rest(*self.landing(placement))
        block.accept(placement.position, placement.quaternion)


def misplaced_map_cube(state_cube):
    """What OpenUp sends back after adopting a reported misplaced cube."""
    return {"id": state_cube["id"], "color": state_cube["color"],
            "position": state_cube["position"], "object_to_table": state_cube["object_to_table"],
            "misplaced": True}


def run(backend_factory, maps, max_cubes=0):
    messages = []
    queue = LiveMapQueue(pool_per_color=4, report=messages.append)
    client = ScriptedClient(queue, maps)
    client.pump()
    backend = backend_factory(queue.layout)
    with contextlib.redirect_stdout(io.StringIO()) as stdout:
        try:
            run_live(backend, queue, client, max_cubes=max_cubes)
        except _ScriptDone:
            pass
    # Running out of scripted maps unwinds run_live like Ctrl+C, which halts the
    # queue; anything else that halted it is a real failure.
    assert queue.halt_reason == "_ScriptDone", queue.halt_reason
    queue.halted, queue.halt_reason = False, None
    return backend, queue, client, messages, stdout.getvalue()


def commands(messages):
    return [line for line in messages if line.startswith("started:")]


# Table-local cube "a" at the centre sits at planner (.54, 0, .04); "b" 0.04 m to
# its right on top has its centre of mass over A's edge (cube_size 0.05, scale 1.6).
A = cube("a")
B_EDGE = cube("b", x=.04, y=.075)
FALLEN_B = ((.54, .14, .04), TIPPED)


def b_falls(placement):
    return FALLEN_B if placement.cube_id == "b" else (placement.position, placement.quaternion)


class LayoutFlagTests(unittest.TestCase):
    def test_flagged_cube_may_be_tipped_and_off_the_table(self):
        tipped = cube("t", x=.7, y=.025, z=-.5)
        tipped["object_to_table"] = [.05, 0, 0, .7, 0, 0, -.05, .025, 0, .05, 0, -.5, 0, 0, 0, 1]
        tipped["misplaced"] = True
        layout = parse_table_layout(snapshot(tipped))
        self.assertTrue(layout.placements[0].misplaced)
        self.assertTrue(layout.pieces[0].misplaced)
        self.assertFalse(parse_table_layout(snapshot(cube("u"))).pieces[0].misplaced)

    def test_flag_must_be_exactly_true_and_pose_sane(self):
        for value in (False, 1, "true", None):
            flagged = dict(cube("x"), misplaced=value)
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "misplaced"):
                parse_table_layout(snapshot(flagged))
        for x, y in ((10.01, .025), (0, -.051)):
            flagged = dict(cube("x", x=x, y=y), misplaced=True)
            with self.subTest(x=x, y=y), self.assertRaisesRegex(ValueError, "out of range"):
                parse_table_layout(snapshot(flagged))
        # The usual table checks do not apply to a flagged cube.
        parse_table_layout(snapshot(dict(cube("x", x=10, y=-.05), misplaced=True)))
        with self.assertRaises(ValueError):
            parse_table_layout(snapshot(cube("x", x=10)))

    def test_glued_piece_flags_all_or_none(self):
        data = snapshot(cube("bar_0", x=0), cube("bar_1", x=.05))
        data["version"] = 3
        for index, entry in enumerate(data["cubes"]):
            entry.update(piece_id="bar", piece_index=index, piece_size=2)
        data["cubes"][0]["misplaced"] = True
        with self.assertRaisesRegex(ValueError, "all or none"):
            parse_table_layout(data)
        data["cubes"][1]["misplaced"] = True
        self.assertTrue(parse_table_layout(data).pieces[0].misplaced)


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.messages = []
        self.queue = LiveMapQueue(report=self.messages.append)

    def accept(self, data):
        return self.queue.accept(header(data), data)

    def add_a_and_land_it(self, position=(.54, .1, .04), quaternion=TIPPED):
        self.accept(snapshot(A))
        command = self.queue.start_next()
        self.queue.complete_active()
        self.queue.realized["a"] = replace(command.placement, position=position, quaternion=quaternion)
        self.assertTrue(self.queue.mark_misplaced("a", "unstable", command.placement))
        return command

    def test_status_is_sticky_and_never_corrected(self):
        self.add_a_and_land_it()
        self.assertIsNone(self.queue.start_next(), "a misplaced piece is attempted only once")
        self.assertEqual(self.queue.pending_count, 0)
        for _ in range(2):  # every heartbeat reports the same thing
            entry, = self.queue.robot_state()["cubes"]
            self.assertEqual((entry["status"], entry["reason"]), ("misplaced", "unstable"))
            np.testing.assert_allclose(entry["position"], [.0625, .025, 0], atol=1e-12)
        self.accept(snapshot(A))  # heartbeat of the same revision
        self.assertIn("a", self.queue.misplaced)
        self.assertIn("misplaced: a (unstable)", self.messages)

    def test_adopted_pose_is_never_moved_and_new_target_is_attempted(self):
        self.add_a_and_land_it()
        adopted = misplaced_map_cube(self.queue.robot_state()["cubes"][0])
        self.assertNotEqual(self.accept(snapshot(adopted, revision=2)), -1)
        self.assertTrue(self.queue.misplaced["a"].adopted)
        self.assertIsNone(self.queue.start_next())
        self.assertEqual(self.queue.robot_state()["cubes"][0]["status"], "misplaced")
        self.assertEqual(self.queue.robot_state()["revision"], 2)
        # The user re-seats it exactly at the original target: a new request.
        self.accept(snapshot(A, revision=3))
        self.assertNotIn("a", self.queue.misplaced)
        self.assertEqual(self.queue.start_next().kind, "move")
        self.assertIsNone(self.queue.robot_state())

    def test_new_target_before_adoption_clears_status(self):
        self.add_a_and_land_it()
        self.accept(snapshot(cube("a", x=.1), revision=2))
        self.assertEqual(self.queue.misplaced, {})
        self.assertEqual(self.queue.start_next().kind, "move")

    def test_delete_and_reset_clear_status(self):
        self.add_a_and_land_it()
        self.accept(snapshot(revision=2))
        self.assertEqual(self.queue.misplaced, {})
        self.assertEqual(self.queue.start_next().kind, "delete")
        self.queue.complete_active()
        self.queue = LiveMapQueue(report=self.messages.append)
        self.add_a_and_land_it()
        self.accept(snapshot(revision=2, generation=1))
        self.assertEqual(self.queue.misplaced, {})

    def test_mark_is_ignored_when_a_newer_target_is_owed(self):
        self.accept(snapshot(A))
        command = self.queue.start_next()
        self.accept(snapshot(cube("a", x=.1), revision=2))
        self.queue.complete_active()
        self.assertFalse(self.queue.mark_misplaced("a", "unstable", command.placement))
        self.assertEqual(self.queue.start_next().kind, "move")
        with self.assertRaises(ValueError):
            self.queue.mark_misplaced("a", "wobbly")

    def test_flag_for_a_piece_this_receiver_never_placed_halts(self):
        flagged = dict(cube("ghost"), misplaced=True)
        self.assertEqual(self.accept(snapshot(flagged)), -1)
        self.assertTrue(self.queue.halted)
        self.assertIn("reset the Cube Stack session", self.queue.halt_reason)

    def test_fail_attempt_reports_unplaced_without_halting(self):
        self.accept(snapshot(A))
        self.queue.start_next()
        self.queue.fail_attempt("No reachable robot transfer for a")
        self.assertFalse(self.queue.halted)
        self.assertIsNone(self.queue.active)
        self.assertEqual(self.queue.misplaced["a"].reason, "unreachable")
        self.assertIn("unplaced: a: No reachable robot transfer for a", self.messages)
        self.assertIsNone(self.queue.start_next())

    def test_kinematic_state_has_no_status_keys(self):
        self.accept(snapshot(A))
        self.queue.start_next()
        self.queue.complete_active()
        self.assertEqual(set(self.queue.robot_state()["cubes"][0]),
                         {"id", "color", "position", "object_to_table"})


class PhysicalBlockTests(unittest.TestCase):
    def setUp(self):
        self.body = FakeBody((0, 0, .04))
        self.block = PhysicalBlock(self.body)

    def test_accept_snaps_within_one_centimetre_and_three_degrees(self):
        target = ((.3, .2, .04), (1, 0, 0, 0))
        self.body.rest((.3, .2091, .0395), (math.cos(math.radians(1.4)), 0, 0, math.sin(math.radians(1.4))))
        self.assertTrue(self.block.accept(*target))
        np.testing.assert_array_equal(self.block.get_pos(), target[0])
        np.testing.assert_array_equal(self.block.get_quat(), target[1])

    def test_accept_outside_tolerance_reports_the_rest_pose_bit_stably(self):
        self.body.rest((.3, .2, .025), TIPPED)
        self.assertFalse(self.block.accept((.3, .2, .12), (1, 0, 0, 0)))
        first = self.block.get_pos()
        self.body.position += (.002, 0, 0)  # contact jitter
        np.testing.assert_array_equal(self.block.get_pos(), first)
        self.assertFalse(self.block.rebase())
        self.body.position += (.02, 0, 0)  # a real second fall
        self.assertTrue(self.block.rebase())
        np.testing.assert_array_equal(self.block.get_pos(), self.body.position)

    def test_tilt_beyond_three_degrees_is_not_the_target(self):
        tilt = math.radians(3.2) / 2
        self.body.rest((.3, .2, .04), (math.cos(tilt), math.sin(tilt), 0, 0))
        self.assertFalse(self.block.accept((.3, .2, .04), (1, 0, 0, 0)))

    def test_rest_thresholds(self):
        for velocity, moving in (((0, 0, .0099, 0, 0, 0), False), ((0, 0, .01, 0, 0, 0), True),
                                 ((0, 0, 0, .099, 0, 0), False), ((0, 0, 0, 0, .1, 0), True)):
            with self.subTest(velocity=velocity):
                self.body.velocity = np.array(velocity, dtype=float)
                self.assertEqual(self.block.moving(), moving)


class SettleTests(unittest.TestCase):
    def demo(self, moving_until):
        demo = ColorCubeDemo.__new__(ColorCubeDemo)
        body = FakeBody((0, 0, .04))
        demo.blocks = {"a": PhysicalBlock(body)}
        demo.pool_cubes = {}
        demo.steps = 0

        def step():
            demo.steps += 1
            body.velocity[:] = (0, 0, -.5, 0, 0, 0) if demo.steps < moving_until else 0

        demo._step = step
        return demo

    def test_waits_minimum_then_ten_quiet_steps(self):
        demo = self.demo(moving_until=0)
        self.assertTrue(demo._settle())
        self.assertEqual(demo.steps, genesis_backend.SETTLE_MIN_STEPS + genesis_backend.SETTLE_QUIET_STEPS - 1)

    def test_motion_restarts_the_quiet_count(self):
        demo = self.demo(moving_until=100)
        self.assertTrue(demo._settle())
        self.assertEqual(demo.steps, 100 + genesis_backend.SETTLE_QUIET_STEPS - 1)

    def test_timeout_gives_up_without_raising(self):
        demo = self.demo(moving_until=10_000)
        self.assertFalse(demo._settle())
        self.assertEqual(demo.steps, genesis_backend.SETTLE_MAX_STEPS)


class PhysicalTransferTests(unittest.TestCase):
    """ColorCubeDemo._transfer_block under --physical with robot motion stubbed out."""

    def setUp(self):
        demo = self.demo = ColorCubeDemo.__new__(ColorCubeDemo)
        demo.options = SimpleNamespace(physical=True, grasp="carry", live=True, speed=100)
        demo.reports_misplaced = True
        demo.layout = parse_table_layout(snapshot())
        demo.blocks, demo.pool_cubes, demo.current_placements = {}, {}, {}
        demo.placed_placements = []
        demo.staging = demo._make_staging()
        demo.clear_carried()
        demo.left_arm = SimpleNamespace(get_dofs_position=lambda: np.zeros(13))
        demo.right_arm = SimpleNamespace(get_dofs_position=lambda: np.zeros(13))
        demo.left_tool, demo.right_tool = Entity((0, 0, .14)), Entity((0, 0, .14))
        demo._solve_tool = lambda robot, tool, position, init_qpos=None, tool_quaternion=None: np.zeros(13)
        self.at_release = []

        def move_joints(robot, target, dofs, steps, settle=30):
            if list(dofs) == list(genesis_backend.GRIPPER_DOF) and target[0] == genesis_backend.GRIPPER_OPEN:
                self.at_release.append((demo.carried_block, demo.carried_hold))

        demo._move_joints = move_joints
        self.body = FakeBody((.3, .5, .04))
        self.block = PhysicalBlock(self.body)
        self.target = as_piece(parse_table_layout(snapshot(cube("t", x=.1, y=.075))).placements[0])
        self.landing = None

        def settle():
            self.body.rest(*self.landing)
            return True

        demo._settle = settle

    def test_release_is_pinned_one_millimetre_above_the_target_then_free(self):
        self.landing = ((np.array(self.target.position) + (.003, -.004, -.001)), self.target.quaternion)
        self.demo._transfer_block(self.block, self.target)
        (carried, (held_block, held_position, held_quaternion)), = self.at_release
        self.assertIsNone(carried, "the tool no longer carries the piece while the gripper opens")
        self.assertIs(held_block, self.block)
        np.testing.assert_allclose(held_position, np.array(self.target.position) + (0, 0, .001))
        self.assertIsNone(self.demo.carried_hold)
        np.testing.assert_array_equal(self.block.get_pos(), self.target.position)

    def test_missed_target_reports_where_it_rests(self):
        self.landing = ((.62, .16, .04), TIPPED)
        self.demo._transfer_block(self.block, self.target)
        np.testing.assert_array_equal(self.block.get_pos(), (.62, .16, .04))
        np.testing.assert_array_equal(self.block.get_quat(), TIPPED)

    def test_unreachable_raises_before_any_motion(self):
        self.demo._solve_tool = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("no IK"))
        with self.assertRaisesRegex(TransferUnreachable, "No reachable robot transfer"):
            self.demo._transfer_block(self.block, self.target)
        self.assertEqual(self.at_release, [])
        np.testing.assert_array_equal(self.body.position, (.3, .5, .04))


class LaggingArm:
    """A position-controlled arm that closes 10 % of its joint error per step."""

    def __init__(self):
        self.q = np.zeros(13)
        self.command = np.zeros(13)

    def get_dofs_position(self):
        return self.q.copy()

    def control_dofs_position(self, target, dofs_idx_local):
        self.command[np.asarray(dofs_idx_local)] = target

    def step(self):
        self.q += .1 * (self.command - self.q)


class PhysicalCarryPathTests(unittest.TestCase):
    """--physical carry: each move ends on its pose, and the lift clears neighbours first."""

    def demo(self, physical, speed=10):
        demo = ColorCubeDemo.__new__(ColorCubeDemo)
        demo.options = SimpleNamespace(physical=physical, grasp="carry", live=True, speed=speed)
        demo.layout = parse_table_layout(snapshot())
        demo.placed_placements = []
        demo.staging = demo._make_staging()
        demo.left_arm = demo.right_arm = self.arm = LaggingArm()
        demo._step = lambda: self.arm.step()
        return demo

    def test_fast_speed_move_ends_on_its_pose_before_the_pin(self):
        target = np.array((.5, -.4, .3, -.2, .1, .6))
        demo = self.demo(physical=True)
        demo._move_joints(self.arm, target, genesis_backend.ARM_DOFS, steps=90)
        self.assertLessEqual(np.max(np.abs(self.arm.q[:6] - target)), genesis_backend.JOINT_TOLERANCE)
        # Kinematic mode keeps its timing (the lag is harmless there).
        demo = self.demo(physical=False)
        demo._move_joints(self.arm, target, genesis_backend.ARM_DOFS, steps=90)
        self.assertGreater(np.max(np.abs(self.arm.q[:6] - target)), genesis_backend.JOINT_TOLERANCE)

    def test_gripper_converges_too_and_a_stuck_arm_gives_up_without_raising(self):
        demo = self.demo(physical=True)
        demo._move_joints(self.arm, [genesis_backend.GRIPPER_CLOSED], genesis_backend.GRIPPER_DOF, steps=60)
        self.assertLessEqual(abs(self.arm.q[6] - genesis_backend.GRIPPER_CLOSED),
                             genesis_backend.GRIPPER_TOLERANCE)
        self.arm.step = lambda: None
        self.assertFalse(demo._converge(self.arm, np.ones(6), genesis_backend.ARM_DOFS))

    def test_lift_reaches_transfer_height_above_the_pick_before_lateral_motion(self):
        target = as_piece(parse_table_layout(snapshot(cube("t", x=-.1))).placements[0])
        pick = (.4, .1, .04)
        waypoints = self.demo(physical=True)._transfer_waypoints(pick, target)
        height = waypoints[4][2]
        np.testing.assert_allclose(waypoints[3], (pick[0], pick[1], height))
        for point in waypoints[:4]:
            np.testing.assert_allclose(point[:2], pick[:2], err_msg="no lateral motion before the lift")
        self.assertEqual(len(self.demo(physical=False)._transfer_waypoints(pick, target)), 7)

    def test_transfer_height_clears_a_bar_standing_on_its_end(self):
        demo = self.demo(physical=True)
        on_end = (math.cos(math.pi / 4), math.sin(math.pi / 4), 0, 0)  # long axis (local Y) vertical
        single = as_piece(parse_table_layout(snapshot(cube("x"))).placements[0])
        bar = replace(single, members=single.members * 2, position=(.4, .3, .08), quaternion=on_end)
        self.assertAlmostEqual(demo._vertical_half_extent(bar), .08)
        demo.placed_placements = [bar]
        tool_height = demo._transfer_height((.4, 0, .04), (.4, -.2, .04))
        carried_bottom = tool_height - genesis_backend.GRASP_OFFSET[2] - TARGET / 2
        self.assertGreater(carried_bottom, .08 + .08)  # above the bar's top

    def test_tipped_bar_is_grasped_by_its_yaw_alone(self):
        demo = self.demo(physical=True)
        yaw = math.radians(30)
        upright = (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
        rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
        on_side = rotation_matrix_to_quaternion(rz @ np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]))
        np.testing.assert_allclose(demo._grasp_quaternion(demo.left_arm, on_side),
                                   demo._grasp_quaternion(demo.left_arm, upright), atol=1e-9)


class PlannerTests(unittest.TestCase):
    def test_edge_placement_is_attempted_once_and_adopted_without_correction(self):
        backend, queue, client, messages, _ = run(
            lambda layout: PhysicalFakeBackend(layout, b_falls), [snapshot(A), snapshot(A, B_EDGE, revision=2)])
        self.assertEqual(commands(messages), ["started: add a", "started: add b"])
        state = client.published[-1]
        a, b = state["cubes"]
        self.assertNotIn("status", a)
        self.assertEqual((b["status"], b["reason"]), ("misplaced", "unstable"))
        self.assertAlmostEqual(b["position"][1], .025)  # fallen to the table, not on A
        # OpenUp adopts the fall pose: no command, the same pose is confirmed again.
        adopted = snapshot(A, misplaced_map_cube(b), revision=3)
        backend2, queue2, client2, messages2, _ = run(
            lambda layout: PhysicalFakeBackend(layout, b_falls),
            [snapshot(A), snapshot(A, B_EDGE, revision=2), adopted])
        self.assertEqual(commands(messages2), ["started: add a", "started: add b"])
        final = client2.published[-1]
        self.assertEqual(final["revision"], 3)
        self.assertEqual(final["cubes"][1], b)

    def test_centred_placement_confirms_exact_target(self):
        def jitter(placement):
            return np.array(placement.position) + (.004, -.003, -.0015), placement.quaternion

        _, queue, client, messages, _ = run(
            lambda layout: PhysicalFakeBackend(layout, jitter), [snapshot(A, cube("b", y=.075))])
        self.assertEqual(queue.misplaced, {})
        b = client.published[-1]["cubes"][1]
        np.testing.assert_allclose(b["position"], [0, .075, 0], atol=1e-12)
        self.assertNotIn("status", b)

    def test_bumped_neighbour_is_reported_disturbed_once_it_rests(self):
        backend, queue, client, _, _ = run(PhysicalFakeBackend, [snapshot(A, cube("c", x=.2))])
        body = backend.blocks["a"].entity
        body.rest((.54, .03, .04))
        body.velocity[:] = (0, .2, 0, 0, 0, 0)
        backend._sample_physical_state(queue)
        self.assertEqual(queue.misplaced, {}, "nothing is judged while a body still moves")
        self.assertNotIn("status", queue.robot_state()["cubes"][0])
        body.velocity[:] = 0
        backend._sample_physical_state(queue)
        self.assertEqual(queue.misplaced["a"].reason, "disturbed")
        a, c = queue.robot_state()["cubes"]
        self.assertEqual(a["status"], "misplaced")
        self.assertNotIn("status", c)
        self.assertIsNone(queue.start_next(), "a disturbed piece is not put back")

    def test_bumped_piece_still_owed_a_move_is_not_marked(self):
        backend, queue, client, _, _ = run(PhysicalFakeBackend, [snapshot(A)])
        queue.accept(header(snapshot(cube("a", x=.1), revision=2)), snapshot(cube("a", x=.1), revision=2))
        backend.blocks["a"].entity.rest((.54, .03, .04))
        backend._sample_physical_state(queue)
        self.assertEqual(queue.misplaced, {})
        self.assertEqual(queue.start_next().kind, "move")

    def test_misplaced_piece_is_never_cleared_as_a_blocker(self):
        def b_slides_off_upright(placement):
            return (((.54, .14, .04), (1, 0, 0, 0)) if placement.cube_id == "b"
                    else (placement.position, placement.quaternion))

        backend, queue, client, messages, _ = run(
            lambda layout: PhysicalFakeBackend(layout, b_slides_off_upright),
            [snapshot(A), snapshot(A, B_EDGE, revision=2), snapshot(A, B_EDGE, cube("c", x=.0875), revision=3)])
        # c's target (planner y=.14, z=.04) overlaps the fallen b; b stays where it lies.
        self.assertEqual(commands(messages), ["started: add a", "started: add b", "started: add c"])
        self.assertEqual([transfer[0] for transfer in backend.transfers if transfer[0] == "b"], ["b"])

    def test_unreachable_target_is_reported_without_halting(self):
        class Unreachable(PhysicalFakeBackend):
            def _transfer_block(self, block, placement):
                if placement.cube_id == "far":
                    raise TransferUnreachable("No reachable robot transfer for far")
                super()._transfer_block(block, placement)

        backend, queue, client, messages, _ = run(
            Unreachable, [snapshot(cube("far", x=.3)), snapshot(cube("far", x=.3), A, revision=2)])
        self.assertFalse(queue.halted)
        self.assertIn("unplaced: far: No reachable robot transfer for far", messages)
        self.assertEqual(commands(messages), ["started: add far", "started: add a"])
        far = next(entry for entry in client.published[-1]["cubes"] if entry["id"] == "far")
        self.assertEqual((far["status"], far["reason"]), ("misplaced", "unreachable"))

    def test_unreachable_still_halts_a_backend_without_misplaced_reports(self):
        class Unreachable(FakeBackend):
            def _transfer_block(self, block, placement):
                raise TransferUnreachable("No reachable robot transfer for a")

        with self.assertRaises(TransferUnreachable):
            run(Unreachable, [snapshot(A)])

    def test_unreachable_return_is_parked_and_deletion_completes(self):
        class NoReturn(PhysicalFakeBackend):
            def _transfer_block(self, block, placement):
                if placement.position[1] > .4:
                    raise TransferUnreachable("No reachable robot transfer for a")
                super()._transfer_block(block, placement)

        backend, queue, client, messages, stdout = run(NoReturn, [snapshot(A), snapshot(revision=2)])
        self.assertIn("recovered: a missed its staging slot", stdout)
        self.assertIn("completed: delete a", messages)
        self.assertNotIn("unplaced", " ".join(messages))
        self.assertEqual(client.published[-1]["cubes"], [])

    def test_missed_return_is_parked_and_deletion_completes(self):
        def return_misses(placement):
            if placement.position[1] > .4:  # a staging slot beside the table
                return (.5, .3, .04), TIPPED
            return placement.position, placement.quaternion

        backend, queue, client, messages, stdout = run(
            lambda layout: PhysicalFakeBackend(layout, return_misses), [snapshot(A), snapshot(revision=2)])
        self.assertIn("recovered: a missed its staging slot", stdout)
        self.assertIn("completed: delete a", messages)
        self.assertFalse(queue.halted)
        self.assertEqual(client.published[-1]["cubes"], [])
        parked = [item for item in backend.pool_cubes.values() if item.color == "red" and item.cube_id is None]
        self.assertTrue(any(np.allclose(item.block.get_pos(), item.parked_position) for item in parked))
        self.assertFalse(any(item.staging_slot for item in parked))


if __name__ == "__main__":
    unittest.main()
