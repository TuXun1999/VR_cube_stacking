"""Real parser, acceptance queue, and TCP contract checks (no Genesis needed)."""
import copy
import importlib
import json
from pathlib import Path
import socket
import struct
import subprocess
import sys
import threading
import time
import unittest


ROOT = Path(__file__).resolve().parents[1]


def map_data(*colors):
    cubes = []
    for index, color in enumerate(colors):
        x, y, z = index * 0.08 - 0.16, 0.04, 0.0
        cubes.append({"color": color, "position": [x, y, z], "object_to_table": [
            0.08, 0, 0, x, 0, 0.08, 0, y, 0, 0, 0.08, z, 0, 0, 0, 1]})
    return {"format": "openup.cube_stack.map", "version": 2, "units": "meters",
            "coordinate_space": "table_local", "matrix_layout": "row_major",
            "axes": {"origin": "table_surface_center", "x": "right", "y": "up", "z": "down_screen"},
            "cube_size": 0.08, "table": {"width": 1.2, "depth": 0.68},
            "map_image": "islands.png", "cubes": cubes}


def header_for(data, session="table-a"):
    return {"stream": "CubeStack/Map", "content_type": "application/json",
            "sequence": 1, "timestamp": 1.25, "payload_bytes": len(json.dumps(data).encode()),
            "metadata": json.dumps({"protocol_version": 1, "session_id": session})}


def frame(data, session="table-a", **header_changes):
    payload = json.dumps(data).encode()
    header = header_for(data, session)
    header.update(header_changes)
    encoded = json.dumps(header).encode()
    return struct.pack("<I", len(encoded)) + encoded + struct.pack("<I", len(payload)) + payload


class ParserTests(unittest.TestCase):
    def test_dictionary_parser_matches_file_and_preserves_arbitrary_pose(self):
        parser = importlib.import_module("cube_stack_layout")
        path = ROOT / "example_table_data.json"
        data = json.loads(path.read_text())
        parsed = parser.parse_table_layout(data, source_path=path)
        self.assertEqual(parsed, parser.load_table_layout(path))
        self.assertEqual(parsed.placements[0].cube_id, "blue_1")
        self.assertAlmostEqual(parsed.placements[0].position[1], 0.4405156472444577)
        self.assertAlmostEqual(parsed.placements[0].position[2], 0.04)
        rotated = map_data("red")
        rotated["cubes"][0]["object_to_table"][:12] = [0, -0.08, 0, -0.16, 0.08, 0, 0, 0.04, 0, 0, 0.08, 0]
        placement = parser.parse_table_layout(rotated).placements[0]
        self.assertAlmostEqual(abs(placement.quaternion[0]), 2 ** -0.5)
        self.assertAlmostEqual(abs(placement.quaternion[1]), 2 ** -0.5)

    def test_empty_map_and_strict_metadata_and_bounds_validation(self):
        parser = importlib.import_module("cube_stack_layout")
        self.assertEqual(parser.parse_table_layout(map_data()).placements, ())
        for key, value in (("version", 1), ("coordinate_space", "world"), ("units", "cm")):
            bad = map_data()
            bad[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                parser.parse_table_layout(bad)
        for mutate in (lambda data: data["table"].update(width=float("nan")),
                       lambda data: data["cubes"][0]["position"].__setitem__(0, 9),
                       lambda data: data["cubes"][0]["object_to_table"].__setitem__(0, 0.04)):
            bad = map_data("red")
            mutate(bad)
            with self.assertRaises(ValueError):
                parser.parse_table_layout(bad)

    def test_entry_point_help_and_import_do_not_require_genesis(self):
        command = [sys.executable, "-c", "import runpy, sys; sys.modules['genesis'] = None; runpy.run_path(sys.argv.pop(1), run_name='__main__')",
                   str(ROOT / "vr_json_cube_stacking.py"), "--help"]
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--receive-only", result.stdout)


class FramingTests(unittest.TestCase):
    def decoder(self):
        return importlib.import_module("cube_stack_stream").FrameDecoder()

    def test_partial_and_coalesced_frames(self):
        decoder = self.decoder()
        wire = frame(map_data()) + frame(map_data("blue"))
        output = []
        for byte in wire:
            output.extend(decoder.feed(bytes([byte])))
        self.assertEqual([len(data["cubes"]) for _, data in output], [0, 1])
        self.assertEqual(len(self.decoder().feed(wire)), 2)

    def test_invalid_lengths_metadata_and_utf8_are_rejected(self):
        stream = importlib.import_module("cube_stack_stream")
        for wire in (struct.pack("<I", 64 * 1024 * 1024 + 1),
                     frame(map_data(), payload_bytes=1),
                     frame(map_data(), metadata={"protocol_version": 1, "session_id": "a"}),
                     frame(map_data(), metadata='{"protocol_version":2,"session_id":"a"}'),
                     frame(map_data(), stream="Other"),
                     struct.pack("<I", 1) + b"\xff"):
            with self.subTest(wire=wire[:25]), self.assertRaises(stream.ProtocolError):
                self.decoder().feed(wire)
        encoded = json.dumps(header_for(map_data())).encode()
        with self.assertRaises(stream.ProtocolError):
            self.decoder().feed(struct.pack("<I", len(encoded)) + encoded + struct.pack("<I", 64 * 1024 * 1024 + 1))

    def test_utf16_payload_is_rejected_instead_of_json_auto_detection(self):
        stream = importlib.import_module("cube_stack_stream")
        data = map_data()
        payload = json.dumps(data).encode("utf-16")
        header = header_for(data)
        header["payload_bytes"] = len(payload)
        encoded = json.dumps(header).encode()
        wire = struct.pack("<I", len(encoded)) + encoded + struct.pack("<I", len(payload)) + payload
        with self.assertRaises(stream.ProtocolError):
            self.decoder().feed(wire)


class AcceptanceTests(unittest.TestCase):
    def queue(self, capacity=30):
        return importlib.import_module("cube_stack_stream").LiveMapQueue(pool_per_color=capacity, report=lambda _: None)

    def accept(self, queue, data, session="table-a"):
        return queue.accept(header_for(data, session), data)

    def test_malformed_cube_container_or_item_never_initializes_accepted_state(self):
        for cubes in ({}, "", None, 0, [None], [0], ["red"], [[]]):
            queue = self.queue()
            data = map_data()
            data["cubes"] = cubes
            with self.subTest(cubes=cubes):
                self.assertEqual(self.accept(queue, data), -1)
                self.assertTrue(queue.halted)
                self.assertIsNone(queue.layout)
                self.assertIsNone(queue.session_id)
                self.assertEqual(queue.accepted_count, 0)
                self.assertEqual(queue.pending_count, 0)
                self.assertEqual(queue.reserved, {})

    def test_nonfinite_derived_scale_or_dimensions_never_reserve_pool_state(self):
        for cube_size, width, depth in ((5e-324, 1.2, 0.68), (0.01, 1e308, 0.68),
                                       (0.01, 1.2, 1e308), (1e308, 5e-324, 0.68)):
            queue = self.queue()
            data = map_data()
            data["cube_size"] = cube_size
            data["table"] = {"width": width, "depth": depth}
            with self.subTest(cube_size=cube_size, width=width, depth=depth):
                self.assertEqual(self.accept(queue, data), -1)
                self.assertTrue(queue.halted)
                self.assertIsNone(queue.layout)
                self.assertIsNone(queue.session_id)
                self.assertEqual(queue.accepted_count, 0)
                self.assertEqual(queue.reserved, {})

    def test_overflowing_transformed_cube_position_is_rejected_atomically(self):
        import numpy as np

        queue = self.queue()
        data = map_data("red")
        data["cube_size"] = 0.04
        cube = data["cubes"][0]
        cube["position"][1] = 1e308
        cube["object_to_table"][7] = 1e308
        for diagonal in (0, 5, 10):
            cube["object_to_table"][diagonal] = 0.04
        with np.errstate(over="ignore", invalid="ignore"):
            self.assertEqual(self.accept(queue, data), -1)
        self.assertTrue(queue.halted)
        self.assertIsNone(queue.layout)
        self.assertEqual(queue.pending_count, 0)
        self.assertEqual(queue.reserved, {})

    def test_repeated_snapshots_dedupe_queued_active_and_completed(self):
        queue = self.queue()
        first = map_data("blue", "red")
        self.assertEqual(self.accept(queue, first), 2)
        self.assertEqual(self.accept(queue, first), 0)
        blue = queue.start_next()
        self.assertEqual(blue.cube_id, "blue_1")
        self.assertEqual(self.accept(queue, first), 0)
        self.assertEqual(self.accept(queue, map_data("blue", "red", "blue")), 1)
        queue.complete_active()
        self.assertEqual(self.accept(queue, first), -1)  # a deletion halts even after completion
        self.assertTrue(queue.halted)
        self.assertIsNone(queue.start_next())

    def test_same_session_reconnect_does_not_duplicate_completed_work(self):
        queue = self.queue()
        data = map_data("red")
        self.accept(queue, data)
        queue.start_next()
        queue.complete_active()
        self.assertEqual(self.accept(queue, copy.deepcopy(data)), 0)
        self.assertEqual(queue.completed_count, 1)
        self.assertIsNone(queue.start_next())

    def test_empty_heartbeats_do_not_repeat_acceptance_or_status_messages(self):
        stream = importlib.import_module("cube_stack_stream")
        messages = []
        queue = stream.LiveMapQueue(report=messages.append)
        self.accept(queue, map_data())
        initial_messages = list(messages)
        self.accept(queue, map_data())
        self.assertEqual(messages, initial_messages)

    def test_prefix_edits_metadata_and_new_session_halt_without_accepting(self):
        for kind in ("position", "matrix", "color", "table", "map_image", "session"):
            queue = self.queue()
            self.accept(queue, map_data("blue"))
            bad = map_data("blue", "red")
            if kind == "position":
                bad["cubes"][0]["position"][0] += 0.01
                bad["cubes"][0]["object_to_table"][3] += 0.01
            elif kind == "matrix":
                bad["cubes"][0]["object_to_table"][:12] = [0, -0.08, 0, -0.16, 0.08, 0, 0, 0.04, 0, 0, 0.08, 0]
            elif kind == "color":
                bad["cubes"][0]["color"] = "green"
            elif kind == "table":
                bad["table"]["width"] = 1.3
            elif kind == "map_image":
                bad["map_image"] = "different.png"
            with self.subTest(kind=kind):
                self.assertEqual(self.accept(queue, bad, "other" if kind == "session" else "table-a"), -1)
                self.assertEqual(queue.accepted_count, 1)
                self.assertTrue(queue.halted)

    def test_pool_reservation_is_atomic_and_full_parse_precedes_enqueue(self):
        queue = self.queue(1)
        self.accept(queue, map_data("blue"))
        self.assertEqual(self.accept(queue, map_data("blue", "red", "blue")), -1)
        self.assertEqual(queue.accepted_count, 1)
        self.assertEqual(queue.reserved, {"blue": 1})
        queue = self.queue()
        bad = map_data("red", "blue")
        bad["cubes"][1]["object_to_table"][0] = 0.2
        self.assertEqual(self.accept(queue, bad), -1)
        self.assertEqual(queue.accepted_count, 0)
        self.assertEqual(queue.pending_count, 0)

    def test_empty_initial_map_initializes_and_failed_command_blocks_next(self):
        queue = self.queue()
        self.assertEqual(self.accept(queue, map_data()), 0)
        self.assertIsNotNone(queue.layout)
        self.accept(queue, map_data("red", "blue"))
        queue.start_next()
        queue.fail_active("IK failed")
        self.assertTrue(queue.halted)
        self.assertIsNone(queue.active)
        self.assertIsNone(queue.start_next())
        self.assertEqual(queue.completed_count, 0)
        self.assertIn("IK failed", queue.halt_reason)


class SocketTests(unittest.TestCase):
    def test_real_tcp_disconnect_partial_frame_and_reconnect_preserves_queue(self):
        stream = importlib.import_module("cube_stack_stream")
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(3)
        errors = []

        def publish():
            try:
                with listener:
                    first, _ = listener.accept()
                    with first:
                        wire = frame(map_data("red"))
                        first.sendall(wire + wire[:11])
                    second, _ = listener.accept()
                    with second:
                        second.sendall(frame(map_data("red")) + frame(map_data("red", "blue")))
            except Exception as error:
                errors.append(error)

        server = threading.Thread(target=publish)
        server.start()
        queue = stream.LiveMapQueue(report=lambda _: None)
        client = stream.LiveStreamClient(queue, port=listener.getsockname()[1], retry_interval=0.01, report=lambda _: None)
        deadline = time.monotonic() + 3
        try:
            while queue.accepted_count < 2 and time.monotonic() < deadline:
                client.pump()
                time.sleep(0.002)
        finally:
            client.close()
            server.join(4)
        self.assertEqual(errors, [])
        self.assertFalse(server.is_alive())
        self.assertFalse(queue.halted, queue.halt_reason)
        self.assertEqual(queue.accepted_count, 2)
        self.assertEqual(queue.start_next().cube_id, "red_1")
        queue.complete_active()
        self.assertEqual(queue.start_next().cube_id, "blue_1")

    def test_malformed_network_frame_halts_visible_state(self):
        stream = importlib.import_module("cube_stack_stream")
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            listener.settimeout(2)
            queue = stream.LiveMapQueue(report=lambda _: None)
            client = stream.LiveStreamClient(queue, port=listener.getsockname()[1], report=lambda _: None)
            try:
                client.pump()
                connection, _ = listener.accept()
                with connection:
                    connection.sendall(frame(map_data(), payload_bytes=9))
                    deadline = time.monotonic() + 1
                    while not queue.halted and time.monotonic() < deadline:
                        client.pump()
                        time.sleep(0.001)
                self.assertTrue(queue.halted)
                self.assertIn("payload", queue.halt_reason.lower())
            finally:
                client.close()


if __name__ == "__main__":
    unittest.main()
