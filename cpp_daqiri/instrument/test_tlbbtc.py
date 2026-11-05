"""Tests of the supplied big-endian TLBBTC protocol and simulated mask controls."""

import socket
import struct
import time
import unittest

from stem_instrument_readonly import ReadOnlyInstrumentService, create_service
from stem_tlbbtc import (
    MISSING_REGISTER, REG_BOARD, REG_FIFO_EMPTY, REG_MASK, REG_READOUT,
    REG_RX_VALID, REG_SYNC, TlbbtcClient, decode_status,
)
from stem_tlbbtc_emulator import TlbbtcEmulator


def config():
    return {
        "mode": "emulated_readonly", "enabled": True,
        "emulator": {"module_count": 1, "camera_delay_ms": 0, "fpga_delay_ms": 0,
                     "read_timeout_seconds": .05,
                     "slow_control": {"enabled": True, "sync_active_high": True}},
    }


class TlbbtcTest(unittest.TestCase):
    def setUp(self):
        self.service = create_service(config())
        self.model = self.service.slow_control

    def tearDown(self):
        self.service.close()

    def run_command(self, command, **fields):
        result = self.service.handle(dict(command=command, **fields))
        self.assertTrue(result.get("accepted"), result)
        self.service.tasks.join()
        return self.service.snapshot()

    def fault(self, scenario, board_id=0, input_index=6):
        result = self.service.handle({"command": "emulator.set_slow_control_fault",
                                      "scenario": scenario, "board_id": board_id,
                                      "input_index": input_index})
        self.assertTrue(result["ok"], result)

    def test_big_endian_wire_protocol_and_verified_mask_per_board(self):
        packets = []
        original = self.model.response

        def observe(board, packet):
            packets.append(packet)
            return original(board, packet)

        self.model.response = observe
        state = self.run_command("detector.read_slow_control", board_id=0)
        self.assertEqual(packets[0], bytes(16) + struct.pack(">II", 0x80000420, 0))
        board = state["slow_control"]["boards"][0]
        self.assertEqual(board["data"]["role"], "master")
        self.assertEqual(len(board["data"]["inputs"]), 8)
        self.assertTrue(board["data"]["sync_active_high"])
        state = self.run_command("detector.set_input_mask", board_id=0, disable_mask=0xC0)
        self.assertIn(bytes(16) + struct.pack(">II", 0x420, 0xC0), packets)
        top = state["slow_control"]["boards"][0]
        self.assertTrue(top["mask_verified"])
        self.assertEqual(top["data"]["disable_mask"], 0xC0)
        self.assertFalse(top["data"]["inputs"][6]["enabled"])
        self.assertFalse(top["data"]["inputs"][7]["enabled"])
        state = self.run_command("detector.read_slow_control", board_id=1)
        bottom = state["slow_control"]["boards"][1]
        self.assertEqual(bottom["data"]["disable_mask"], 0)
        self.assertEqual(bottom["data"]["role"], "slave")

    def test_disabled_input_bypasses_stall_without_repairing_link(self):
        self.fault("stalled")
        data = self.run_command("detector.read_slow_control", board_id=0)["slow_control"]["boards"][0]["data"]
        self.assertTrue(data["stalled"])
        self.assertEqual(data["blocking_mask"], 0x40)
        state = self.run_command("detector.set_input_mask", board_id=0, disable_mask=0x40)
        data = state["slow_control"]["boards"][0]["data"]
        self.assertFalse(data["stalled"])
        self.assertEqual(data["blocking_mask"], 0)
        self.assertFalse(data["inputs"][6]["synchronized"])
        self.assertFalse(data["inputs"][6]["enabled"])
        state = self.run_command("detector.set_input_mask", board_id=0, disable_mask=0)
        self.assertTrue(state["slow_control"]["boards"][0]["data"]["stalled"])

    def test_failed_readbacks_are_stale_and_never_report_success(self):
        before = self.run_command("detector.read_slow_control", board_id=0)
        timestamp = before["slow_control"]["boards"][0]["read"]["sampled_at"]
        for scenario in ("timeout", "malformed_reply", "missing_firmware"):
            with self.subTest(scenario=scenario):
                self.fault(scenario)
                started = time.monotonic()
                state = self.run_command("detector.read_slow_control", board_id=0)
                self.assertLess(time.monotonic() - started, 1)
                self.assertEqual(state["operation"]["state"], "failed")
                record = state["slow_control"]["boards"][0]["read"]
                self.assertTrue(record["stale"])
                self.assertEqual(record["sampled_at"], timestamp)
        self.fault("readback_mismatch")
        state = self.run_command("detector.set_input_mask", board_id=0, disable_mask=0x80)
        self.assertEqual(state["operation"]["state"], "failed")
        board = state["slow_control"]["boards"][0]
        self.assertEqual(board["requested_disable_mask"], 0x80)
        self.assertEqual(board["data"]["disable_mask"], 0)
        self.assertFalse(board["mask_verified"])
        self.assertIn("readback mismatch", board["read"]["error"])
        self.fault("healthy")
        state = self.run_command("detector.set_input_mask", board_id=0, disable_mask=0x80)
        self.assertTrue(state["slow_control"]["boards"][0]["mask_verified"])

    def test_unsupported_firmware_is_checked_before_write(self):
        self.fault("missing_firmware")
        state = self.run_command("detector.set_input_mask", board_id=0, disable_mask=1)
        self.assertEqual(state["operation"]["state"], "failed")
        self.assertEqual(self.model.snapshot()["activity"]["0"]["writes"], 0)

    def test_validation_no_poll_io_and_real_hardware_guard(self):
        before = self.model.snapshot()["activity"]
        self.service.handle({"command": "get_state"})
        self.assertEqual(before, self.model.snapshot()["activity"])
        for mask in (-1, 256, True, 1.5, "0xC0"):
            result = self.service.handle({"command": "detector.set_input_mask", "board_id": 0,
                                          "disable_mask": mask})
            self.assertFalse(result["ok"], result)
        for fields in ({"board_id": True}, {"board_id": 2}, {"board_id": 0, "host": "elsewhere"}):
            self.assertFalse(self.service.handle(dict(command="detector.read_slow_control", **fields))["ok"])
        with self.assertRaises(ValueError):
            TlbbtcClient("192.168.1.128", 21315)
        live = ReadOnlyInstrumentService({"mode": "hardware_readonly"})
        try:
            for command in ("detector.read_slow_control", "detector.set_input_mask"):
                self.assertFalse(live.handle({"command": command, "board_id": 0, "disable_mask": 0})["ok"])
        finally:
            live.close()

    def test_udp_rejects_unapproved_writes(self):
        endpoint = self.model.boards[0]
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as connection:
            connection.settimeout(.03)
            for address, value in ((REG_SYNC, 0), (REG_MASK, 0x100)):
                connection.sendto(bytes(16) + struct.pack(">II", address, value),
                                  (endpoint["host"], endpoint["port"]))
                with self.assertRaises(TimeoutError):
                    connection.recv(1024)
        self.assertEqual(self.model.snapshot()["activity"]["0"]["rejected"], 2)


class DecodingTest(unittest.TestCase):
    def test_polarity_raw_flags_and_optional_board_register(self):
        registers = {REG_MASK: 0x80, REG_RX_VALID: 0x7F, REG_FIFO_EMPTY: 0x80,
                     REG_SYNC: 0xFF, REG_READOUT: 0xABCD0001, REG_BOARD: MISSING_REGISTER}
        data = decode_status(registers)
        self.assertEqual(data["frame_number"], 0xABCD)
        self.assertEqual(data["role"], "unknown")
        self.assertEqual(data["blocking_mask"], 0)
        self.assertTrue(data["inputs"][0]["synchronized"])
        registers[REG_SYNC] = 0
        self.assertTrue(decode_status(registers, False)["inputs"][0]["synchronized"])

    def test_frame_counter_stops_and_resumes(self):
        now = [100.0]
        model = TlbbtcEmulator(clock=lambda: now[0])
        try:
            now[0] += 1
            initial = model.clients[0].read_status()["frame_number"]
            self.assertGreater(initial, 0)
            model.set_fault(0, "stalled")
            now[0] += 1
            self.assertEqual(model.clients[0].read_status()["frame_number"], initial)
            model.clients[0].set_mask(0x40)
            now[0] += 1
            self.assertGreater(model.clients[0].read_status()["frame_number"], initial)
        finally:
            model.close()


if __name__ == "__main__":
    unittest.main()
