"""TLBBTC register framing/decoding, currently enabled for loopback tests only."""

import ipaddress
import socket
import struct
import time


REG_MASK = 0x0420
REG_RX_VALID = 0x0421
REG_FIFO_EMPTY = 0x0422
REG_SYNC = 0x0423
REG_READOUT = 0x0424
REG_BOARD = 0x0425
MISSING_REGISTER = 0xDEADF00D
INPUT_COUNT = 8
INPUT_MASK = (1 << INPUT_COUNT) - 1
READ_BIT = 0x80000000
MAGIC = b">TLBBTC<"
REGISTERS = (REG_MASK, REG_RX_VALID, REG_FIFO_EMPTY, REG_SYNC, REG_READOUT, REG_BOARD)
FAULTS = ("healthy", "stalled", "unsynchronized", "timeout", "malformed_reply",
          "missing_firmware", "readback_mismatch")


def disable_mask(value):
    if type(value) is not int or not 0 <= value <= INPUT_MASK:
        raise ValueError("disable_mask must be an integer in [0,255]; set bit i to 1 to disable input i")
    return value


def decode_status(registers, sync_active_high=True):
    for address in REGISTERS[:-1]:
        if registers[address] == MISSING_REGISTER:
            raise RuntimeError("TLBBTC register 0x{:04x} is not implemented by this firmware".format(address))
    mask = disable_mask(registers[REG_MASK])
    valid = registers[REG_RX_VALID] & INPUT_MASK
    empty = registers[REG_FIFO_EMPTY] & INPUT_MASK
    raw_sync = registers[REG_SYNC] & INPUT_MASK
    synced = raw_sync if sync_active_high else (~raw_sync & INPUT_MASK)
    blocking = empty & ~mask & INPUT_MASK
    board = registers[REG_BOARD]
    board_supported = board != MISSING_REGISTER
    return {
        "disable_mask": mask, "rx_valid_mask": valid, "fifo_empty_mask": empty,
        "jesd_sync_raw": raw_sync, "synchronized_mask": synced,
        "sync_active_high": sync_active_high, "sync_polarity_assumed": True,
        "blocking_mask": blocking, "stalled": bool(registers[REG_READOUT] & 1),
        "frame_number": (registers[REG_READOUT] >> 16) & 0xFFFF,
        "role": ("slave" if board & 0x100 else "master") if board_supported else "unknown",
        "user_switches": (board & 0xFF) if board_supported else None,
        "registers": {"0x{:04x}".format(address): value for address, value in registers.items()},
        "inputs": [
            {"index": index, "enabled": not bool(mask & (1 << index)),
             "rx_valid": bool(valid & (1 << index)), "fifo_empty": bool(empty & (1 << index)),
             "sync_raw": bool(raw_sync & (1 << index)),
             "synchronized": bool(synced & (1 << index)), "blocking": bool(blocking & (1 << index))}
            for index in range(INPUT_COUNT)
        ],
    }


class MaskVerificationError(RuntimeError):
    def __init__(self, expected, observed):
        super().__init__("mask readback mismatch: requested 0x{:02x}, observed 0x{:02x}".format(
            expected, observed["disable_mask"]))
        self.observed = observed


class TlbbtcClient:
    def __init__(self, host, port, timeout=.2, attempts=2, sync_active_high=True):
        # Live TLBBTC writes are deliberately not exposed in this implementation.
        ip = ipaddress.ip_address(host)
        if ip.version != 4 or not ip.is_loopback:
            raise ValueError("TLBBTC testing currently permits only numeric loopback targets")
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("invalid TLBBTC UDP port")
        if not 0 < timeout <= 2 or type(attempts) is not int or not 1 <= attempts <= 10:
            raise ValueError("invalid TLBBTC timeout/attempt count")
        self.address = (host, port)
        self.timeout = timeout
        self.attempts = attempts
        self.sync_active_high = sync_active_high

    def _access(self, address, data=None):
        if address not in REGISTERS:
            raise ValueError("register is not in the TLBBTC slow-control allowlist")
        if data is not None and address != REG_MASK:
            raise ValueError("only the simulated disable-mask register is writable")
        wire_address = address | READ_BIT if data is None else address
        packet = bytes(16) + struct.pack(">II", wire_address, 0 if data is None else disable_mask(data))
        last_error = "no reply"
        for _ in range(self.attempts):
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as connection:
                    connection.connect(self.address)
                    connection.send(packet)
                    deadline = time.monotonic() + self.timeout
                    while True:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise TimeoutError("response deadline expired")
                        connection.settimeout(remaining)
                        response = connection.recv(1024)
                        if len(response) >= 24 and response[:8] == MAGIC:
                            returned_address, value = struct.unpack(">II", response[16:24])
                            if returned_address == wire_address:
                                return value
                        last_error = "malformed or mismatched TLBBTC reply"
            except OSError as error:
                last_error = str(error) or type(error).__name__
        raise RuntimeError("TLBBTC {} 0x{:04x} failed after {} attempts: {}".format(
            "read" if data is None else "write", address, self.attempts, last_error))

    def read_status(self):
        registers = {}
        for address in REGISTERS:
            registers[address] = self._access(address)
            if address != REG_BOARD and registers[address] == MISSING_REGISTER:
                raise RuntimeError("TLBBTC register 0x{:04x} is not implemented by this firmware".format(address))
        return decode_status(registers, self.sync_active_high)

    def set_mask(self, mask):
        mask = disable_mask(mask)
        self.read_status()  # Do not write when the required firmware registers are absent.
        self._access(REG_MASK, mask)
        observed = self.read_status()
        if observed["disable_mask"] != mask:
            raise MaskVerificationError(mask, observed)
        return observed
