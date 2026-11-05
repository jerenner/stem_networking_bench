"""Two independent eight-input TLBBTC register banks, served only on loopback."""

import copy
import socketserver
import struct
import threading
import time

from stem_tlbbtc import (
    FAULTS, INPUT_COUNT, INPUT_MASK, MAGIC, MISSING_REGISTER, READ_BIT,
    REG_BOARD, REG_FIFO_EMPTY, REG_MASK, REG_READOUT, REG_RX_VALID, REG_SYNC,
    TlbbtcClient, disable_mask,
)


class RegisterHandler(socketserver.BaseRequestHandler):
    def handle(self):
        packet, connection = self.request
        response = self.server.model.response(self.server.board_id, packet)
        if response is not None:
            try:
                connection.sendto(response, self.client_address)
            except OSError:
                pass


class TlbbtcEmulator:
    def __init__(self, config=None, timeout=.2, clock=time.monotonic):
        config = config or {}
        self.clock = clock
        self.active_high = config.get("sync_active_high", True)
        if type(self.active_high) is not bool:
            raise ValueError("slow_control.sync_active_high must be boolean")
        self.lock = threading.Lock()
        self.servers = []
        self.threads = []
        self.boards = []
        self.banks = {}
        self.clients = {}
        try:
            for board_id, label, role in ((0, "Top", "master"), (1, "Bottom", "slave")):
                server = socketserver.UDPServer(("127.0.0.1", 0), RegisterHandler)
                server.model = self
                server.board_id = board_id
                self.banks[board_id] = {
                    "mask": 0, "scenario": "healthy", "input_index": 6, "frame": 0,
                    "tick": self.clock(), "requests": 0, "writes": 0, "rejected": 0,
                }
                self.boards.append({"board_id": board_id, "label": label,
                                    "configured_role": role, "host": "127.0.0.1",
                                    "port": server.server_address[1]})
                self.clients[board_id] = TlbbtcClient("127.0.0.1", server.server_address[1],
                                                     timeout=timeout, sync_active_high=self.active_high)
                thread = threading.Thread(target=server.serve_forever,
                                          kwargs={"poll_interval": .05}, daemon=True,
                                          name="tlbbtc-emulator")
                thread.start()
                self.servers.append(server)
                self.threads.append(thread)
        except BaseException:
            self.close()
            raise

    def set_fault(self, board_id, scenario, input_index=6):
        if type(board_id) is not int or board_id not in self.banks:
            raise ValueError("board_id must be 0 (Top) or 1 (Bottom)")
        if scenario not in FAULTS:
            raise ValueError("unknown slow-control scenario; choose " + ", ".join(FAULTS))
        if type(input_index) is not int or not 0 <= input_index < INPUT_COUNT:
            raise ValueError("input_index must be an integer in [0,7]")
        with self.lock:
            self.banks[board_id].update(scenario=scenario, input_index=input_index, tick=self.clock())

    def snapshot(self):
        with self.lock:
            return {"enabled": True, "protocol": "tlbbtc", "input_count": INPUT_COUNT,
                    "sync_active_high": self.active_high, "sync_polarity_assumed": True,
                    "boards": copy.deepcopy(self.boards), "scenarios": list(FAULTS),
                    "activity": {str(key): {name: bank[name] for name in (
                        "scenario", "input_index", "requests", "writes", "rejected")}
                                 for key, bank in self.banks.items()}}

    def response(self, board_id, packet):
        with self.lock:
            bank = self.banks[board_id]
            bank["requests"] += 1
            if len(packet) != 24:
                bank["rejected"] += 1
                return None
            address, data = struct.unpack(">II", packet[16:24])
            read = bool(address & READ_BIT)
            register = address & ~READ_BIT
            if not read and (register != REG_MASK or data & ~INPUT_MASK):
                bank["rejected"] += 1
                return None
            scenario = bank["scenario"]
            if scenario == "timeout":
                return None
            if scenario == "missing_firmware":
                value = MISSING_REGISTER
            else:
                if not read:
                    bank["writes"] += 1
                    if scenario != "readback_mismatch":
                        bank["mask"] = disable_mask(data)
                bit = 1 << bank["input_index"]
                bad = bit if scenario in ("stalled", "unsynchronized") else 0
                valid = INPUT_MASK & ~bad
                empty = bit if scenario == "stalled" else 0
                sync = INPUT_MASK & ~bad
                if not self.active_high:
                    sync = ~sync & INPUT_MASK
                stalled = bool(empty & ~bank["mask"] & INPUT_MASK)
                ticks = int((self.clock() - bank["tick"]) * 20)
                if ticks > 0:
                    if not stalled:
                        bank["frame"] = (bank["frame"] + ticks) & 0xFFFF
                    bank["tick"] = self.clock()
                values = {
                    0: int.from_bytes(b">SC<", "big"),
                    REG_MASK: bank["mask"], REG_RX_VALID: valid, REG_FIFO_EMPTY: empty,
                    REG_SYNC: sync, REG_READOUT: (bank["frame"] << 16) | int(stalled),
                    REG_BOARD: (0x100 if board_id == 1 else 0) | 0x12,
                }
                value = values.get(register, MISSING_REGISTER)
                if not read:
                    value = data  # Echoing a write is not proof of successful readback.
            magic = b"BADREPLY" if scenario == "malformed_reply" else MAGIC
            return magic + bytes(8) + struct.pack(">II", address, value)

    def close(self):
        for server in self.servers:
            server.shutdown()
            server.server_close()
        for thread in self.threads:
            thread.join(timeout=2)
        self.servers.clear()
        self.threads.clear()
