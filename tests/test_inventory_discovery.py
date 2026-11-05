"""Protocol 4 admission, discovery timing, and producer output framing."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import random
import struct
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from cube_stack_discovery import InventoryDiscovery
from cube_stack_stream import FrameDecoder, LiveMapQueue, LiveStreamClient, ProtocolError
from test_live_stream import header
from test_piece_stream import piece_map
from vr_json_cube_stacking import ColorCubeDemo, live_main, parse_args


FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "inventory_v1.json").read_text())
PRODUCER = FIXTURE["registration"]["producer_id"]
TABLE = FIXTURE["registration"]["session_id"]


def inventory_map(*pieces, revision=0, generation=0):
    result = piece_map(revision=revision, generation=generation)
    result["cubes"] = [dict(member, color=color)
                       for name, color, length in pieces
                       for member in piece_map(length, piece_id=name)["cubes"]]
    return result


def map_header(data, owner=None):
    result = header(data, protocol=4, session=TABLE)
    result["metadata"] = json.dumps(dict(protocol_version=4, session_id=TABLE,
                                         inventory_producer_id=owner))
    return result


def wire_map(data, owner=None):
    body = json.dumps(data).encode()
    encoded = json.dumps(map_header(data, owner)).encode()
    return struct.pack("<I", len(encoded)) + encoded + struct.pack("<I", len(body)) + body


class Clock:
    now = 0.

    def __call__(self):
        return self.now


class RedSingles:
    def choice(self, options):
        return ("red", 1) if ("red", 1) in options else options[0]


class WireSocket:
    """In-memory transport with controlled short writes and would-block."""

    def __init__(self):
        self.incoming = b""
        self.outgoing = bytearray()
        self.quota = None

    def recv(self, limit):
        if not self.incoming:
            raise BlockingIOError()
        chunk, self.incoming = self.incoming[:limit], self.incoming[limit:]
        return chunk

    def send(self, data):
        if self.quota == 0:
            raise BlockingIOError()
        chunk = data[:self.quota]
        self.outgoing.extend(chunk)
        if self.quota is not None:
            self.quota -= len(chunk)
        return len(chunk)

    def close(self):
        pass

    def frames(self):
        remaining = bytes(self.outgoing)
        result = []
        while remaining:
            header_len, = struct.unpack_from("<I", remaining)
            offset = 4 + header_len
            message = json.loads(remaining[4:offset])
            payload_len, = struct.unpack_from("<I", remaining, offset)
            end = offset + 4 + payload_len
            self.assert_frame_size(message, payload_len, remaining, end)
            result.append((message, json.loads(remaining[offset + 4:end])))
            remaining = remaining[end:]
        self.outgoing.clear()
        return result

    @staticmethod
    def assert_frame_size(message, payload_len, remaining, end):
        if len(remaining) < end or message["payload_bytes"] != payload_len:
            raise AssertionError("Incomplete or incorrectly framed output")


class DiscoveryTests(unittest.TestCase):
    def test_no_catch_up_and_pause_preserves_time_to_next_piece(self):
        clock = Clock()
        discovery = InventoryDiscovery(30, clock=clock, rng=RedSingles())
        self.assertFalse(discovery.tick())
        discovery.mark_ready()
        clock.now = 1.5
        self.assertFalse(discovery.tick())
        self.assertFalse(discovery.tick(enabled=False))
        clock.now = 20.
        self.assertFalse(discovery.tick(enabled=False))
        self.assertFalse(discovery.tick())
        clock.now = 20.5
        self.assertTrue(discovery.tick())
        clock.now = 100.
        self.assertTrue(discovery.tick())
        self.assertFalse(discovery.tick())
        self.assertEqual(discovery.counts()["red"], [2, 0, 0])

    def test_seeded_scheduler_consumes_exact_weighted_capacity_in_every_color(self):
        clock = Clock()
        discovery = InventoryDiscovery(12, interval=.5, clock=clock, rng=random.Random(14))
        discovery.mark_ready()
        for index in range(1, 60):
            clock.now = index * .5
            discovery.tick()
        self.assertEqual(discovery.counts(), {"red": [1, 4, 1], "green": [2, 5, 0],
                                              "blue": [2, 2, 2]})
        self.assertFalse(discovery.tick())

    def test_cli_rejects_nonpositive_or_nonfinite_interval(self):
        for value in ("0", "-1", "nan", "inf"):
            with self.subTest(value=value), patch("sys.stderr"), self.assertRaises(SystemExit):
                parse_args(["--live", "--discovery-interval", value])
        options = parse_args(["--live", "--discovery-interval", ".25", "--discovery-seed", "10"])
        self.assertEqual((options.discovery_interval, options.discovery_seed), (.25, 10))


class InventoryStreamTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.discovery = InventoryDiscovery(30, clock=self.clock, rng=RedSingles())
        self.queue = LiveMapQueue(discovery=self.discovery, producer_id=PRODUCER,
                                  report=lambda _: None)
        self.client = LiveStreamClient(self.queue, report=lambda _: None, clock=self.clock)
        self.socket = WireSocket()
        self.client.socket = self.socket

    def send_map(self, data=None, owner=None):
        self.socket.incoming += wire_map(data if data is not None else inventory_map(), owner)
        self.client.pump()

    def claim(self):
        self.send_map()
        self.socket.frames()
        self.send_map(owner=PRODUCER)
        self.queue.mark_inventory_ready()
        self.client.pump()
        self.socket.frames()

    def test_fixture_registration_and_same_revision_grant(self):
        self.send_map()
        [(message, payload)] = self.socket.frames()
        self.assertEqual(message["stream"], "CubeStack/Inventory")
        self.assertEqual(json.loads(message["metadata"]), {"protocol_version": 4,
                                                           "session_id": TABLE})
        self.assertEqual(payload, FIXTURE["registration"])
        self.assertFalse(self.queue.command_authorized)
        self.assertIsNone(self.queue.start_next())
        self.send_map(owner=PRODUCER)
        self.assertEqual(self.queue.revision, 0)
        self.assertTrue(self.queue.command_authorized)
        self.queue.mark_inventory_ready()
        self.client.pump()
        self.assertEqual(self.socket.frames()[0][1], FIXTURE["ready"])
        self.clock.now = 2.
        self.client.pump()
        self.clock.now = 4.
        self.client.pump()
        self.assertEqual(self.socket.frames()[-1][1],
                         dict(FIXTURE["two_red_singles"], inventory_revision=3))
        self.client.publish_robot_state()
        self.assertEqual(self.socket.frames()[0][1], FIXTURE["empty_robot_state"])

    def test_grant_producer_id_matches_table_utf8_byte_limit_and_control_rules(self):
        for owner in (None, "a" * 128, "é" * 64):
            with self.subTest(owner=owner):
                self.assertEqual(len(FrameDecoder().feed(wire_map(inventory_map(), owner))), 1)
        for owner in ("", "é" * 65, "\ud800", "a\x00b", "\x1f", "\x7f", "\x85"):
            with self.subTest(owner=owner), self.assertRaises(ProtocolError):
                FrameDecoder().feed(wire_map(inventory_map(), owner))

    def test_standby_ignores_other_producers_stock_then_registers_new_generation(self):
        self.discovery = InventoryDiscovery(2, clock=self.clock, rng=RedSingles())
        self.queue = LiveMapQueue(pool_per_color=2, discovery=self.discovery, producer_id=PRODUCER,
                                  report=lambda _: None)
        self.client.queue = self.queue
        self.send_map(inventory_map(("other", "blue", 3)), owner="someone-else")
        self.assertFalse(self.queue.halted)
        self.assertFalse(self.queue.command_authorized)
        self.assertIsNone(self.queue.start_next())
        self.client.publish_robot_state()
        self.assertEqual(self.socket.frames(), [])
        self.send_map(inventory_map(revision=1, generation=1))
        self.assertEqual(self.socket.frames()[0][1], dict(FIXTURE["registration"], reset_generation=1))
        self.assertIsNone(self.queue.start_next(), "Reset waits for a new grant")
        self.send_map(inventory_map(revision=1, generation=1), owner=PRODUCER)
        self.assertEqual(self.queue.start_next().kind, "reset")
        self.assertIsNone(self.queue.robot_state())
        self.queue.complete_active()
        self.queue.mark_inventory_ready()
        self.client.pump()
        self.assertEqual(self.socket.frames()[0][1], dict(FIXTURE["ready"], reset_generation=1))

    def test_discovered_budget_counts_requested_and_active_piece_ids_once(self):
        self.claim()
        self.clock.now = 2.
        self.client.pump()
        self.send_map(inventory_map(("old", "red", 1), revision=1), PRODUCER)
        active = self.queue.start_next()
        self.assertEqual(active.cube_id, "old")
        self.send_map(inventory_map(("old", "red", 1), revision=2), PRODUCER)
        self.assertFalse(self.queue.halted, "Active and desired refer to the same piece")
        self.send_map(inventory_map(("replacement", "red", 1), revision=3), PRODUCER)
        self.assertTrue(self.queue.halted, "An unreturned piece still occupies its bin")
        self.assertEqual(self.queue.revision, 2)
        self.assertIs(self.queue.active, active)

    def test_realized_piece_occupies_bin_until_return_completes(self):
        self.claim()
        self.clock.now = 2.
        self.client.pump()
        self.send_map(inventory_map(("old", "red", 1), revision=1), PRODUCER)
        self.queue.start_next()
        self.queue.complete_active()
        self.send_map(inventory_map(revision=2), PRODUCER)
        self.assertEqual(self.queue.start_next().kind, "delete")
        self.queue.complete_active()
        self.send_map(inventory_map(("replacement", "red", 1), revision=3), PRODUCER)
        self.assertEqual(self.queue.start_next().cube_id, "replacement")
        self.assertEqual(self.discovery.counts()["red"], [1, 0, 0])

    def test_stock_from_wrong_bin_never_authorizes_a_target(self):
        self.claim()
        self.clock.now = 2.
        self.client.pump()
        self.send_map(inventory_map(("wrong-size", "red", 2), revision=1), PRODUCER)
        self.assertTrue(self.queue.halted)
        self.assertEqual(self.queue.revision, 0)

    def test_reconnect_replays_current_stock_and_heartbeats_without_map_changes(self):
        self.claim()
        self.clock.now = 2.
        self.client.pump()
        [(first, stock)] = self.socket.frames()
        self.clock.now = 2.49
        self.client.pump()
        self.assertEqual(self.socket.frames(), [])
        self.clock.now = 2.5
        self.client.pump()
        [(heartbeat, repeated)] = self.socket.frames()
        self.assertEqual(repeated, stock)
        self.assertGreater(heartbeat["sequence"], first["sequence"])
        self.client.close()
        self.assertFalse(self.queue.command_authorized)
        self.socket = WireSocket()
        self.client.socket = self.socket
        self.send_map(owner=PRODUCER)
        [(reconnect, current)] = self.socket.frames()
        self.assertEqual(current, stock)
        self.assertGreater(reconnect["sequence"], heartbeat["sequence"])

    def test_partial_inventory_finishes_and_newest_waiting_frames_coalesce(self):
        self.claim()
        self.socket.quota = 13
        self.clock.now = 2.
        self.client.pump()
        self.client.publish_robot_state()
        self.clock.now = 4.
        self.send_map(inventory_map(("next", "red", 1), revision=1), PRODUCER)
        self.queue.start_next()
        self.queue.complete_active()
        self.client.publish_robot_state()
        self.clock.now = 6.
        self.client.pump()
        self.socket.quota = None
        self.client.pump()
        frames = self.socket.frames()
        self.assertEqual([m["stream"] for m, _ in frames],
                         ["CubeStack/Inventory", "CubeStack/RobotState", "CubeStack/Inventory"])
        self.assertEqual(frames[0][1]["discovered"]["red"], [1, 0, 0])
        self.assertEqual(frames[1][1]["revision"], 1)
        self.assertEqual(frames[1][1]["cubes"][0]["piece_size"], 1)
        self.assertEqual(frames[2][1]["discovered"]["red"], [3, 0, 0])

    def test_reset_discards_unsent_old_generation_but_finishes_partial_frame(self):
        self.claim()
        self.socket.quota = 13
        self.clock.now = 2.
        self.client.pump()
        self.client.publish_robot_state()
        self.clock.now = 4.
        self.client.pump()
        self.socket.quota = None
        self.send_map(inventory_map(revision=1, generation=1))
        frames = self.socket.frames()
        self.assertEqual([m["stream"] for m, _ in frames], ["CubeStack/Inventory"] * 2)
        self.assertEqual(frames[0][1]["discovered"]["red"], [1, 0, 0])
        self.assertEqual(frames[1][1], dict(FIXTURE["registration"], reset_generation=1))
        self.assertFalse(self.queue.command_authorized)

    def finite_demo(self):
        self.claim()
        self.clock.now = 2.
        self.client.pump()
        self.socket.frames()
        self.send_map(inventory_map(("last", "red", 1), revision=1), PRODUCER)
        demo = ColorCubeDemo.__new__(ColorCubeDemo)
        demo.options = SimpleNamespace(pool_per_color=30)
        demo._start_recording = lambda: None
        demo._stop_recording = lambda settle=False: None
        demo._sample_physical_state = lambda queue: None
        demo._step = lambda: self.fail("Shutdown advanced the scene")

        def place(placement):
            self.assertEqual(placement.cube_id, "last")
            self.clock.now = 2.5  # An Inventory heartbeat is due at completion.
            self.socket.quota = 13

        demo.place_live_cube = place
        return demo

    def test_finite_run_drains_partial_inventory_and_final_robot_state_in_order(self):
        demo = self.finite_demo()
        console = io.StringIO()

        def wait_for_write(readable, writable, exceptional, timeout):
            self.assertEqual(len(self.socket.outgoing), 13)
            self.assertNotIn("live complete", console.getvalue())
            self.assertGreater(timeout, 0)
            self.socket.quota = None
            return [], [self.socket], []

        with redirect_stdout(console), patch("cube_stack_stream.select.select",
                                             side_effect=wait_for_write), patch.object(
                self.client, "pump", wraps=self.client.pump) as pump:
            demo.run_live(self.queue, self.client, max_cubes=1)
        self.assertGreater(len(self.socket.outgoing), 13, "Final output stayed partial")
        frames = self.socket.frames()
        self.assertEqual([header["stream"] for header, _ in frames],
                         ["CubeStack/Inventory", "CubeStack/RobotState"])
        self.assertEqual(frames[1][1]["cubes"][0]["piece_id"], "last")
        self.assertIn("live complete", console.getvalue())
        self.assertEqual(pump.call_count, 1, "Shutdown must not pump again")

    def test_finite_run_fails_when_final_output_cannot_be_flushed_in_time(self):
        demo = self.finite_demo()
        console = io.StringIO()
        with redirect_stdout(console), patch("cube_stack_stream.select.select",
                                             return_value=([], [], [])):
            with self.assertRaises(TimeoutError):
                demo.run_live(self.queue, self.client, max_cubes=1)
        self.assertNotIn("live complete", console.getvalue())

    def test_finite_run_fails_when_connection_breaks_during_final_output(self):
        demo = self.finite_demo()
        console = io.StringIO()

        def disconnect(readable, writable, exceptional, timeout):
            self.socket.send = lambda data: 0
            return [], [self.socket], []

        with redirect_stdout(console), patch("cube_stack_stream.select.select",
                                             side_effect=disconnect):
            with self.assertRaises(OSError):
                demo.run_live(self.queue, self.client, max_cubes=1)
        self.assertNotIn("live complete", console.getvalue())

    def test_receive_only_has_no_protocol_four_output_even_with_other_owner(self):
        self.queue = LiveMapQueue(receive_only=True, report=lambda _: None)
        self.client = LiveStreamClient(self.queue, report=lambda _: None, clock=self.clock)
        self.client.socket = self.socket
        self.send_map(inventory_map(("a", "red", 3)), owner=PRODUCER)
        self.client.publish_robot_state()
        self.assertEqual(self.queue.accepted_count, 3)
        self.assertIsNone(self.queue.start_next())
        self.assertEqual(self.socket.frames(), [])

    def test_live_startup_waits_for_grant_before_constructing_scene(self):
        map_data = inventory_map()
        original_client = LiveStreamClient
        clock = self.clock
        socket = self.socket

        class BootstrapClient(original_client):
            def __init__(self, queue, **kwargs):
                super().__init__(queue, **kwargs, clock=clock)
                self.socket = socket
                socket.incoming = wire_map(map_data)

            def pump(self):
                super().pump()
                if socket.outgoing and not self.queue.command_authorized:
                    socket.incoming = wire_map(map_data, self.queue.producer_id)

        def build_scene(options):
            [(_, registration)] = socket.frames()
            self.assertFalse(registration["ready"])
            return SimpleNamespace(run_live=lambda queue, client, **_: self.assertTrue(
                queue.command_authorized))

        with patch("cube_stack_stream.LiveStreamClient", BootstrapClient), patch(
                "vr_json_cube_stacking.ColorCubeDemo", side_effect=build_scene):
            live_main(show_viewer=False, timeout=.5)

    def test_reset_in_flight_releases_old_command_but_waits_for_new_grant(self):
        self.claim()
        self.clock.now = 2.
        self.client.pump()
        self.send_map(inventory_map(("a", "red", 1), revision=1), PRODUCER)
        demo = ColorCubeDemo.__new__(ColorCubeDemo)
        demo.options = SimpleNamespace(pool_per_color=30)
        demo._start_recording = lambda: None
        demo._stop_recording = lambda settle=False: None
        demo._sample_physical_state = lambda queue: None
        operations = []

        def place(placement):
            operations.append(placement.cube_id)
            self.socket.incoming += wire_map(inventory_map(revision=2, generation=1))
            demo._step()

        def reset():
            operations.append("reset")
            self.assertTrue(self.queue.command_authorized)

        demo.place_live_cube = place
        demo.reset_live_scene = reset
        real_pump = self.client.pump

        def pump():
            real_pump()
            if self.queue.reset_pending and self.queue.active is None and not self.queue.command_authorized:
                self.assertEqual(operations, ["a"])
                self.socket.incoming += wire_map(inventory_map(revision=2, generation=1), PRODUCER)
            if operations == ["a", "reset"] and not self.queue.reset_pending:
                raise KeyboardInterrupt()

        self.client.pump = pump
        with self.assertRaises(KeyboardInterrupt):
            demo.run_live(self.queue, self.client)
        self.assertEqual(operations, ["a", "reset"])
        self.assertFalse(self.queue.reset_pending)
        self.assertTrue(self.discovery.ready)
