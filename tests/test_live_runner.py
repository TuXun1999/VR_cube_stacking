"""Lifecycle tests with Genesis motion/scene boundaries replaced by simple doubles."""
import socket
import subprocess
import sys
import threading
import unittest
from unittest.mock import patch

import vr_json_cube_stacking as replay
import numpy as np
from cube_stack_layout import parse_table_layout
from cube_stack_stream import LiveMapQueue
from tests.test_live_stream import ROOT, frame, header_for, map_data


class Scene:
    def __init__(self):
        self.steps = 0
        self.entities = []

    def step(self):
        self.steps += 1

    def add_entity(self, morph, **kwargs):
        self.entities.append(morph)
        return Block()


class Block:
    def set_pos(self, position, **kwargs):
        self.position = tuple(position)

    def set_quat(self, quaternion, **kwargs):
        self.quaternion = tuple(quaternion)


def demo_without_genesis(layout, **option_changes):
    demo = replay.ColorCubeDemo.__new__(replay.ColorCubeDemo)
    demo.options = replay.DemoOptions(layout=layout, show_viewer=False, **option_changes)
    demo.layout = layout
    demo.scene = Scene()
    demo.blocks = {placement.cube_id: Block() for placement in layout.placements}
    demo.left_arm, demo.right_arm = object(), object()
    demo.left_tool, demo.right_tool = object(), object()
    demo.placed_placements = []
    demo.carried_block = demo.carried_tool = demo.carried_quaternion = None
    demo.recording_camera = None
    demo.step_count = 0
    demo.render_stride = 1
    demo.live_client = None
    return demo


class LiveRunnerTests(unittest.TestCase):
    def test_nonfinite_ik_solution_or_error_never_reaches_joint_motion(self):
        demo = demo_without_genesis(parse_table_layout(map_data("red")))

        class Robot:
            def get_dofs_position(self):
                return np.zeros(12)

            def inverse_kinematics(self, **kwargs):
                return solution, error

        demo._move_joints = lambda *_args, **_kwargs: self.fail("invalid IK must not issue joint motion")
        for solution, error in ((np.zeros(12), np.array([float("nan"), 0, 0, 0, 0, 0])),
                                (np.full(12, float("nan")), np.zeros(6))):
            with self.assertRaisesRegex(RuntimeError, "IK failed"):
                demo._move_tool(Robot(), object(), [0.4, 0, 0.2], steps=1)

    def test_live_options_accept_empty_map_but_offline_options_reject_it(self):
        layout = parse_table_layout(map_data())
        with self.assertRaises(ValueError):
            replay.DemoOptions(layout).validate()
        replay.DemoOptions(layout, live=True).validate()

    def test_prebuild_pool_has_8cm_cubes_for_each_color_even_with_empty_map(self):
        class FakeGenesis:
            class morphs:
                @staticmethod
                def Plane():
                    return {"plane": True}

                @staticmethod
                def Box(**kwargs):
                    return kwargs

            class materials:
                @staticmethod
                def Rigid(**kwargs):
                    return kwargs

            class surfaces:
                @staticmethod
                def Rough(**kwargs):
                    return kwargs

        demo = demo_without_genesis(parse_table_layout(map_data()), live=True, pool_per_color=2)
        with patch.object(replay, "gs", FakeGenesis):
            blocks = demo._add_blocks()
        self.assertEqual(set(blocks), {"red_1", "red_2", "green_1", "green_2", "blue_1", "blue_2"})
        self.assertEqual(sum(entity.get("size") == (0.08, 0.08, 0.08) for entity in demo.scene.entities), 6)

    def test_motion_pumps_append_then_outer_loop_places_once_in_order(self):
        queue = LiveMapQueue(report=lambda _: None)
        queue.accept(header_for(map_data("red")), map_data("red"))
        demo = demo_without_genesis(parse_table_layout(map_data("red", "blue")), live=True)
        calls = []

        class Client:
            def pump(self):
                queue.accept(header_for(map_data("red", "blue")), map_data("red", "blue"))

        client = Client()

        def motion(robot, tool, block, pick, placement):
            calls.append(placement.cube_id)
            self.assertIs(queue.active, placement)
            demo._step()
            self.assertEqual(len(calls), len(demo.placed_placements) + 1)

        demo._pick_and_place = motion
        demo._park = lambda *_: None
        demo.run_live(queue, client, max_cubes=2)
        self.assertEqual(calls, ["red_1", "blue_1"])
        self.assertEqual(queue.completed_count, 2)
        self.assertEqual([placement.position for placement in demo.placed_placements], [(0.4, -0.16, 0.04), (0.4, -0.08, 0.04)])

    def test_ik_failure_halts_remaining_commands_and_clears_carried_state(self):
        queue = LiveMapQueue(report=lambda _: None)
        data = map_data("red", "blue")
        queue.accept(header_for(data), data)
        demo = demo_without_genesis(parse_table_layout(data), live=True)
        calls = []

        class Client:
            def pump(self):
                pass

        def fail(robot, tool, block, pick, placement):
            calls.append(placement.cube_id)
            demo.carried_block, demo.carried_tool, demo.carried_quaternion = block, tool, placement.quaternion
            raise RuntimeError("IK failed for test target")

        demo._pick_and_place = fail
        demo._park = lambda *_: self.fail("must not park after failure")
        with self.assertRaisesRegex(RuntimeError, "IK failed"):
            demo.run_live(queue, Client(), max_cubes=2)
        self.assertEqual(calls, ["red_1"])
        self.assertTrue(queue.halted)
        self.assertIsNone(queue.active)
        self.assertIsNone(demo.carried_block)
        self.assertIsNone(demo.carried_tool)
        self.assertIsNone(demo.carried_quaternion)
        self.assertEqual(queue.completed_count, 0)
        self.assertEqual(demo.placed_placements, [])

    def test_rejection_during_step_stops_scene_before_next_robot_motion(self):
        queue = LiveMapQueue(report=lambda _: None)
        data = map_data("red")
        queue.accept(header_for(data), data)
        demo = demo_without_genesis(parse_table_layout(data), live=True)

        class Client:
            def pump(self):
                queue.accept(header_for(map_data()), map_data())

        demo.live_client = Client()
        demo.live_client.queue = queue
        with self.assertRaisesRegex(RuntimeError, "HALTED"):
            demo._step()
        self.assertEqual(demo.scene.steps, 0)

    def test_receive_only_cli_uses_real_tcp_and_exits_after_accepted_count(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            listener.settimeout(5)
            errors = []

            def publish():
                try:
                    connection, _ = listener.accept()
                    with connection:
                        connection.sendall(frame(map_data()) + frame(map_data("red", "blue")))
                except Exception as error:
                    errors.append(error)

            server = threading.Thread(target=publish)
            server.start()
            result = subprocess.run([sys.executable, "-c", "import runpy, sys; sys.modules['genesis'] = None; runpy.run_path(sys.argv.pop(1), run_name='__main__')",
                str(ROOT / "vr_json_cube_stacking.py"),
                "--receive-only", "--port", str(listener.getsockname()[1]), "--max-cubes", "2", "--timeout", "3"],
                capture_output=True, text=True, timeout=6)
            server.join(6)
        self.assertEqual(errors, [])
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn("accepted: session=table-a cubes=2", result.stdout)
        self.assertIn("receive-only complete", result.stdout)


if __name__ == "__main__":
    unittest.main()
