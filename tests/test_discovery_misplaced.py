"""Discovered inventory (protocol 4) together with --physical misplaced reports.

The physics stand-in is ``test_misplaced.PhysicalFakeBackend``; the table side is
the real ``LiveStreamClient`` on the in-memory ``WireSocket`` of
``test_inventory_discovery``, so every assertion reads actual output frames.
"""
import contextlib
import io
import sys
import types
import unittest
from unittest.mock import patch

from cube_stack_discovery import InventoryDiscovery
from cube_stack_receiver import TransferUnreachable, run_live
from cube_stack_stream import LiveMapQueue, LiveStreamClient
from test_inventory_discovery import PRODUCER, Clock, RedSingles, WireSocket, wire_map
from test_live_stream import cube, snapshot
from test_misplaced import PhysicalFakeBackend, b_falls


def single(cube_id, color="red", **position):
    """A version-3 single-cube piece."""
    entry = cube(cube_id, color=color, **position)
    entry.update(piece_id=cube_id, piece_index=0, piece_size=1)
    return entry


def v3(*cubes, revision=1, generation=0):
    data = snapshot(*cubes, revision=revision, generation=generation)
    data["version"] = 3
    return data


A = single("a")
B_EDGE = single("b", x=.04, y=.075)  # centre of mass over A's edge: it falls


def adopted(state_cube):
    """What OpenUp echoes after adopting a reported misplaced cube (keys unchanged)."""
    return {key: state_cube[key] for key in ("id", "color", "position", "object_to_table",
                                             "piece_id", "piece_index", "piece_size")} | {
        "misplaced": True}


class DiscoveryWithMisplacedTests(unittest.TestCase):
    def setUp(self):
        self.messages = []
        self.clock = Clock()
        self.discovery = InventoryDiscovery(4, clock=self.clock, rng=RedSingles())
        self.queue = LiveMapQueue(pool_per_color=4, discovery=self.discovery, producer_id=PRODUCER,
                                  report=self.messages.append)
        self.client = LiveStreamClient(self.queue, report=self.messages.append, clock=self.clock)
        self.socket = WireSocket()
        self.client.socket = self.socket
        self.revision = 0

    # -- helpers ------------------------------------------------------------------------

    def send(self, data, owner=PRODUCER):
        self.socket.incoming += wire_map(data, owner)
        self.client.pump()

    def claim_and_discover(self, red_singles):
        """Register, take the grant, report ready and discover ``red_singles`` red cubes."""
        self.send(v3(revision=0), owner=None)
        self.send(v3(revision=0))
        self.queue.mark_inventory_ready()
        self.client.pump()
        for index in range(1, red_singles + 1):
            self.clock.now = 2. * index
            self.client.pump()
        self.assertEqual(self.discovery.counts()["red"], [red_singles, 0, 0])
        self.socket.frames()

    def run_until(self, backend, max_cubes):
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            run_live(backend, self.queue, self.client, max_cubes=max_cubes)
        return stdout.getvalue()

    def frames(self, stream):
        return [payload for message, payload in self.socket.frames()
                if message["stream"] == f"CubeStack/{stream}"]

    def place_a_then_falling_b(self):
        self.claim_and_discover(2)
        self.send(v3(A, B_EDGE, revision=1))
        backend = PhysicalFakeBackend(self.queue.layout, b_falls)
        self.run_until(backend, max_cubes=2)
        return backend

    # -- tests --------------------------------------------------------------------------

    def test_physical_session_reports_misplaced_status_alongside_producer_id(self):
        self.place_a_then_falling_b()
        state = self.frames("RobotState")[-1]
        self.assertEqual(state["producer_id"], PRODUCER)
        self.assertEqual(state["revision"], 1)
        a, b = state["cubes"]
        self.assertNotIn("status", a)
        self.assertEqual((b["status"], b["reason"]), ("misplaced", "unstable"))
        self.assertEqual(b["piece_id"], "b")
        self.assertIn("misplaced: b (unstable)", self.messages)
        self.assertEqual([line for line in self.messages if line.startswith("started:")],
                         ["started: add a", "started: add b"], "no corrective move")

    def test_physical_backend_is_homed_after_the_grant_before_reporting_ready(self):
        self.send(v3(revision=0), owner=None)
        backend = PhysicalFakeBackend(self.queue.layout)
        self.send(v3(revision=0))
        self.socket.frames()
        seen = []

        def pump():
            LiveStreamClient.pump(self.client)
            if self.discovery.ready:
                raise KeyboardInterrupt

        def home():
            seen.append(self.discovery.ready)

        backend._initialize_poses = home
        self.client.pump = pump
        with self.assertRaises(KeyboardInterrupt), contextlib.redirect_stdout(io.StringIO()):
            run_live(backend, self.queue, self.client)
        self.assertEqual(seen, [False], "homed once, before readiness")
        self.assertTrue(self.frames("Inventory")[-1]["ready"])

    def test_adopted_misplaced_piece_gets_no_command_and_holds_its_discovered_body(self):
        backend = self.place_a_then_falling_b()
        b_state = self.queue.robot_state()["cubes"][1]
        b_body = backend.blocks["b"]
        fallen = tuple(b_body.get_pos())
        self.send(v3(A, adopted(b_state), revision=2))
        self.assertFalse(self.queue.halted, self.queue.halt_reason)
        self.assertTrue(self.queue.misplaced["b"].adopted)
        self.assertIsNone(self.queue.start_next(), "a flagged piece is never moved")
        self.assertEqual(self.queue.robot_state()["cubes"][1]["status"], "misplaced")
        # A third red single only fits once a third one has been discovered.
        self.clock.now = 6.
        self.client.pump()
        self.assertEqual(self.discovery.counts()["red"], [3, 0, 0])
        self.send(v3(A, adopted(b_state), single("c", x=-.2), revision=3))
        self.assertFalse(self.queue.halted, self.queue.halt_reason)
        self.run_until(backend, max_cubes=3)
        self.assertEqual(backend._pool_cube("c").key, "red_L1_3", "b keeps the second body")
        self.assertIs(backend.blocks["b"], b_body)
        self.assertEqual(tuple(b_body.get_pos()), fallen, "b stays where it lies")
        self.assertEqual([line for line in self.messages if line.startswith("started:")],
                         ["started: add a", "started: add b", "started: add c"])
        state = self.frames("RobotState")[-1]
        self.assertEqual(state["producer_id"], PRODUCER)
        self.assertEqual([(entry["id"], entry.get("status")) for entry in state["cubes"]],
                         [("a", None), ("b", "misplaced"), ("c", None)])

    def test_misplaced_piece_counts_against_budget_and_refusal_is_not_unplaced(self):
        self.place_a_then_falling_b()
        b_state = self.queue.robot_state()["cubes"][1]
        self.send(v3(A, adopted(b_state), revision=2))
        # Two red singles were discovered and both are in use (one of them misplaced).
        self.send(v3(A, adopted(b_state), single("c", x=-.2), revision=3))
        self.assertTrue(self.queue.halted)
        self.assertIn("red length 1 discovered stock exhausted: needs 3, discovered 2",
                      self.queue.halt_reason)
        self.assertEqual(self.queue.revision, 2, "the refused map changed nothing")
        self.assertNotIn("c", self.queue.misplaced)
        self.assertFalse(any(line.startswith("unplaced:") for line in self.messages))
        self.assertTrue(any(line.startswith("rejected: HALTED:") for line in self.messages))

    def test_deleting_a_misplaced_piece_frees_its_bin_only_after_the_return(self):
        backend = self.place_a_then_falling_b()
        self.send(v3(A, revision=2))
        self.assertEqual(self.queue.misplaced, {})
        command = self.queue.start_next()
        self.assertEqual((command.kind, command.cube_id), ("delete", "b"))
        # Until the return completes, b still occupies one of the two red singles.
        self.send(v3(A, single("c", x=-.2), revision=3))
        self.assertTrue(self.queue.halted)
        self.assertIn("discovered stock exhausted", self.queue.halt_reason)
        self.assertIsNotNone(backend)

    def test_reused_bin_after_misplaced_return(self):
        backend = self.place_a_then_falling_b()
        self.send(v3(A, revision=2))

        def pump():
            LiveStreamClient.pump(self.client)
            if "completed: delete b" in self.messages:
                raise KeyboardInterrupt  # Ctrl+C once the return is done

        self.client.pump = pump
        with self.assertRaises(KeyboardInterrupt), contextlib.redirect_stdout(io.StringIO()):
            run_live(backend, self.queue, self.client)
        del self.client.pump
        self.queue.halted, self.queue.halt_reason = False, None  # undo the Ctrl+C stand-in
        self.assertNotIn("b", self.queue.realized)
        self.assertTrue(all(item.cube_id != "b" for item in backend.pool_cubes.values()))
        self.send(v3(A, single("c", x=-.2), revision=3))
        self.assertFalse(self.queue.halted, self.queue.halt_reason)
        self.assertEqual(self.queue.start_next().kind, "add")

    def test_unreachable_add_is_unplaced_and_still_counts_against_budget(self):
        class Unreachable(PhysicalFakeBackend):
            def _transfer_block(self, block, placement):
                if placement.cube_id == "far":
                    raise TransferUnreachable("No reachable robot transfer for far")
                super()._transfer_block(block, placement)

        self.claim_and_discover(1)
        self.send(v3(single("far", x=.3), revision=1))
        backend = Unreachable(self.queue.layout)

        def stop_after_report():
            if any(line.startswith("unplaced:") for line in self.messages):
                raise KeyboardInterrupt
            backend.steps += 1

        backend._step = stop_after_report
        with self.assertRaises(KeyboardInterrupt), contextlib.redirect_stdout(io.StringIO()):
            run_live(backend, self.queue, self.client)
        self.assertIn("unplaced: far: No reachable robot transfer for far", self.messages)
        state = self.frames("RobotState")[-1]
        self.assertEqual(state["producer_id"], PRODUCER)
        far, = state["cubes"]
        self.assertEqual((far["status"], far["reason"]), ("misplaced", "unreachable"))
        # The piece the robot could not place still uses the only discovered red single.
        self.queue.halted, self.queue.halt_reason = False, None  # undo the Ctrl+C stand-in
        self.send(v3(single("far", x=.3), single("x", x=-.2), revision=2))
        self.assertTrue(self.queue.halted)
        self.assertIn("discovered stock exhausted", self.queue.halt_reason)

    def test_reset_clears_misplaced_records_and_discovery_together(self):
        self.place_a_then_falling_b()
        self.assertIn("b", self.queue.misplaced)
        # The table clears ownership and stock on reset.
        self.send(v3(revision=2, generation=1), owner=None)
        self.assertEqual(self.queue.misplaced, {})
        self.assertFalse(self.discovery.ready)
        self.assertEqual(self.discovery.counts()["red"], [0, 0, 0])
        registration, = self.frames("Inventory")
        self.assertEqual((registration["reset_generation"], registration["ready"],
                          registration["inventory_revision"]), (1, False, 0))
        self.assertIsNone(self.queue.robot_state())
        self.assertIsNone(self.queue.start_next(), "the reset waits for a new grant")
        self.send(v3(revision=2, generation=1))
        self.assertEqual(self.queue.start_next().kind, "reset")
        self.queue.complete_active()
        self.queue.mark_inventory_ready()
        self.assertEqual(self.queue.misplaced, {})
        state = self.queue.robot_state()
        self.assertEqual((state["producer_id"], state["reset_generation"], state["cubes"]),
                         (PRODUCER, 1, []))
        # A flag for a piece of the previous generation is not trusted.
        stale = v3(dict(A, misplaced=True), revision=3, generation=1)
        self.send(stale)
        self.assertTrue(self.queue.halted)
        self.assertIn("reset the Cube Stack session", self.queue.halt_reason)

    def test_reset_during_a_physical_session_rehomes_and_rediscovers(self):
        backend = self.place_a_then_falling_b()
        self.send(v3(revision=2, generation=1), owner=None)
        homed = backend.homed
        operations = []

        def pump():
            LiveStreamClient.pump(self.client)
            if not self.queue.command_authorized and self.queue.reset_pending:
                self.socket.incoming += wire_map(v3(revision=2, generation=1), PRODUCER)
            if operations and not self.queue.reset_pending:
                raise KeyboardInterrupt

        original_reset = backend.reset_live_scene
        backend.reset_live_scene = lambda: (operations.append("reset"), original_reset())
        self.client.pump = pump
        with self.assertRaises(KeyboardInterrupt), contextlib.redirect_stdout(io.StringIO()):
            run_live(backend, self.queue, self.client)
        self.assertEqual(operations, ["reset"])
        self.assertGreater(backend.homed, homed)
        self.assertTrue(self.discovery.ready)
        self.assertEqual(self.queue.misplaced, {})
        self.assertTrue(all(item.cube_id is None for item in backend.pool_cubes.values()))

    def test_standby_controller_does_not_judge_another_producers_flags(self):
        self.send(v3(dict(A, misplaced=True), revision=1), owner="someone-else")
        self.assertFalse(self.queue.halted, self.queue.halt_reason)
        self.assertFalse(self.queue.command_authorized)
        self.assertIsNone(self.queue.start_next())

    def test_protocol_three_flag_rules_are_unchanged(self):
        queue = LiveMapQueue(report=lambda _: None)
        from test_live_stream import header
        data = v3(dict(A, misplaced=True))
        self.assertEqual(queue.accept(header(data, protocol=3), data), -1)
        self.assertIn("reset the Cube Stack session", queue.halt_reason)


class LauncherDiscoveryTests(unittest.TestCase):
    def test_every_simulator_accepts_discovery_flags(self):
        import robot_receiver
        for sim in ("genesis", "toyblocks"):
            with self.subTest(sim=sim):
                args, _ = robot_receiver.parse_args(
                    ["--sim", sim, "--live", "--discovery-interval", ".5", "--discovery-seed", "3"])
                self.assertEqual((args.discovery_interval, args.discovery_seed), (.5, 3))
        for value in ("0", "-1", "nan", "inf"):
            with self.subTest(value=value), patch("sys.stderr"), self.assertRaises(SystemExit):
                robot_receiver.parse_args(["--live", "--discovery-interval", value])

    def test_builder_tells_the_backend_whether_inventory_is_limited(self):
        import robot_receiver
        seen = []
        module = types.SimpleNamespace(build_backend=lambda layout, args: seen.append(
            (layout, args.inventory_limited, args.pool_per_color)))
        args, _ = robot_receiver.parse_args(["--sim", "genesis", "--live", "--pool-per-color", "4"])
        build = robot_receiver._builder(module, args)
        build("layout")
        build("layout", inventory_limited=True)
        self.assertEqual(seen, [("layout", False, 4), ("layout", True, 4)])
        self.assertFalse(hasattr(args, "inventory_limited"), "the parsed arguments stay untouched")
        self.assertNotIn("genesis", sys.modules)


if __name__ == "__main__":
    unittest.main()
