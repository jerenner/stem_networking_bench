#!/usr/bin/env python3
"""Keep the receiver's expected tiles consistent with the FPGA tile masks (stdlib only).

The HTG-940 boards ignore tile i when bit i of their disable mask (0x0420) is set. The receiver
(stem_rx.expected_tile_ids) must expect exactly the tiles that can still send packets, otherwise every
frame is "incomplete" (it waits for packets of masked tiles). Tile IDs on the wire: master tile i = i,
slave tile i = 128 + i. A tile occupies FPGA_TILES_PER_LINK packet slots of a frame.

Tiles that are masked are simply absent from the frame: the receiver clears each frame buffer to zero,
so their area stays zero. A dark taken with the same tiles masked is zero there too (take the dark AFTER
this sync); a dark taken with a different mask is not.
"""

from __future__ import annotations

import time
from typing import Callable

LINKS_PER_BOARD = 30
ALL_TILES = (1 << LINKS_PER_BOARD) - 1
SLAVE_ID_BASE = 128
FPGA_TILES_PER_LINK = 16  # packets per link and frame (stem::FPGA_TILES_PER_LINK)


def expected_tile_ids(master_mask: int, slave_mask: int) -> list[int]:
    """Receiver tile IDs that are NOT masked on the boards (bit set = tile ignored)."""
    master = [t for t in range(LINKS_PER_BOARD) if not (master_mask >> t) & 1]
    slave = [SLAVE_ID_BASE + t for t in range(LINKS_PER_BOARD) if not (slave_mask >> t) & 1]
    return master + slave


def masks_from_ids(ids) -> tuple[int, int]:
    """Inverse of expected_tile_ids: the (master, slave) disable masks that expect exactly `ids`."""
    ids = list(ids)
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate tile IDs")
    master_on = slave_on = 0
    for i in ids:
        if 0 <= i < LINKS_PER_BOARD:
            master_on |= 1 << i
        elif SLAVE_ID_BASE <= i < SLAVE_ID_BASE + LINKS_PER_BOARD:
            slave_on |= 1 << (i - SLAVE_ID_BASE)
        else:
            raise ValueError(f"tile ID {i} is not in 0..29 or 128..157")
    return ALL_TILES & ~master_on, ALL_TILES & ~slave_on


def unlocked_mask(mask: int, rx_valid: int) -> int:
    """`mask` plus every enabled tile that has no JESD lock (rx_valid=0): the automatic mask."""
    return (mask | (~rx_valid & ALL_TILES)) & ALL_TILES


def discover_masks(base_mask: int, rx_valid_by_board: dict[str, int]) -> dict[str, int]:
    """Per-board disable masks for the automatic mask: `base_mask` (tiles always disabled) plus every
    tile that is still not locked (rx_valid = 0) on THAT board, i.e. missing fibre / ADC card / JESD that
    will not sync. Refuses to mask a board whose enabled tiles are all unlocked: that is a camera that is
    off or a cable that is out, not a few absent tiles, and masking it all would hide the real problem.
    """
    base_mask &= ALL_TILES
    enabled = ~base_mask & ALL_TILES
    masks = {}
    for board, rx_valid in rx_valid_by_board.items():
        if enabled and not (enabled & rx_valid):
            raise RuntimeError(
                f"{board}: none of the {bin(enabled).count('1')} enabled tiles locked (rx_valid={rx_valid:#010x}); "
                "camera powered up and fibres connected? Not masking anything automatically."
            )
        masks[board] = unlocked_mask(base_mask, rx_valid)
    return masks


def sync_receiver_tiles(
    read_mask: Callable[[str], int],
    control_call: Callable[[dict], dict],
    log: Callable[[str], None],
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.monotonic,
    timeout: float = 90.0,
    boards: tuple[str, ...] = ("master", "slave"),
    burst_stage: str | None = "raw",
) -> list[int]:
    """Read both boards' masks, stage the matching expected_tile_ids on the receiver and restart it.

    read_mask(board) -> current 0x0420 of "master" / "slave"; control_call(request) -> reply of the
    supervisor control endpoint (5557). Does nothing (returns []) if no acquisition is running, because
    the staged config lives in the running receiver. Raises RuntimeError on any rejection and then
    discards what it staged. Returns the IDs now expected.
    """
    # a board that is not in use sends nothing: all its tiles count as masked
    masks = {board: (read_mask(board) & ALL_TILES) if board in boards else ALL_TILES for board in ("master", "slave")}
    ids = expected_tile_ids(masks["master"], masks["slave"])
    log(f"FPGA masks: master {masks['master']:#010x}, slave {masks['slave']:#010x}"
        + ("" if len(boards) == 2 else f" (only {', '.join(boards)} in use)") + f" -> {len(ids)} tiles")
    if not ids:
        raise RuntimeError("every tile is masked on both boards: nothing for the receiver to expect")
    state = control_call({"command": "get_state"})
    if not state.get("ok"):
        raise RuntimeError(f"receiver control: {state.get('error', 'no state')}")
    if not state.get("acquisition", {}).get("running"):
        log("acquisition is not running: receiver NOT updated (start acquisition, then sync the receiver tiles)")
        return []
    updates = {"stem_rx": {"expected_tile_ids": ids}}
    if burst_stage:
        # The burst output type (raw integer vs float32) is fixed at receiver start and Align frames / Take dark need
        # integer bursts: never restart into a float burst stage by accident.
        updates["burst_writer"] = {"processing_stage": burst_stage}
    staged = control_call({"command": "stage_restart", "updates": updates})
    if not staged.get("ok"):
        raise RuntimeError(f"receiver rejected the tile list: {staged.get('error')}")
    log(f"staged expected_tile_ids ({len(ids)} tiles, {len(ids) * FPGA_TILES_PER_LINK} packets/frame)"
        + (f" and burst stage {burst_stage}" if burst_stage else "") + "; restarting receiver")
    try:
        restarted = control_call({"command": "restart"})
        if not restarted.get("ok"):
            raise RuntimeError(f"receiver rejected the restart: {restarted.get('error')}")
        sleep(5.0)  # let the old child exit before looking at the state again
        deadline = now() + timeout
        while True:
            try:
                state = control_call({"command": "get_state"})
            except Exception:  # control endpoint is down while the supervisor relaunches the receiver
                state = {}
            acquisition = state.get("acquisition", {})
            if state.get("ok") and acquisition.get("running") and not acquisition.get("restart_requested"):
                break
            if now() > deadline:
                raise RuntimeError(f"receiver did not come back within {timeout:.0f} s")
            sleep(2.0)
    except Exception:
        try:
            control_call({"command": "discard_restart"})
        except Exception:
            pass
        raise
    log("receiver restarted with the new tile list; retake the dark (a dark with another mask is not zero in the masked area)")
    return ids
