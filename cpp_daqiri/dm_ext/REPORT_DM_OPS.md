# DM version of the control GUI — autonomous work report (2026-11-02 evening)

Branch `claude/dm-ops` (off `claude/take-dark` d59b12b). Everything is NEW files in `cpp_daqiri/dm_ext/`.
**Untouched:** `cpp_daqiri/gui/*` (Qt GUI), `cpp_daqiri/dm/*` (Josh's original), `scripts/*`, the receivers, the instrument service, the boards.
Nothing was run against hardware by this work (all tests use fakes; the only live access was a read-only board status read for the flash check).

## What it is
`dm_ext/` = a clone of Josh's DM prototype plus three additions:

1. **`stem_ops_sidecar.py`** — a small plain-Python process on the Mac (not inside DM). It serves REQ/REP JSON on `tcp://127.0.0.1:15600`
   and runs multi-step operations with the same helpers as the Qt GUI (`receiver_ops`, `tile_ids`, `site_ops`, `tlbbtc_full_bringup.py`)
   against ONE OR MORE receivers (default `rx`=igx-daq2 via 15557, `aux`=igx-daq via 15567). DM only queues commands and shows progress.
   - read only: `ops.status` (per-receiver state; cached by a 2 s background refresh so a dead receiver can't stall the palette), `ops.plan_masks`
   - writing (refused unless started with `--allow-write`): `ops.set_stage`, `ops.apply_dark`, `ops.sync_tiles`, `ops.bringup`; `ops.abort`
   - one operation at a time, runs in a worker thread, receivers are handled one after the other (never both restarting), stops at the first failure.
2. **Viewer** (`stem_dm_viewer.py`): subscribes to several receivers (`EXTRA_STREAM_ENDPOINTS`, windows are keyed by receiver_id), shows frames in
   physical order with the same column map as the Qt GUI (`COLUMN_MAP = "10c"`, `stem_column_map.py`, reads the same `sensor_column_map.json`,
   verified identical to the GUI function on random data), and routes `ops.*` to the sidecar (`ENABLE_OPS`).
3. **Palette** (`stem_dm_controls.s`): new **Ops** tab: sidecar mode, per-receiver state, operation/step/error, Refresh/Abort, tile mask + "Plan automatic mask"
   (read only) + "Full bring-up", dark path + "Apply dark on all receivers", stage + "Set stage on all receivers", "Sync receiver tiles".
   Buttons that restart something ask OK/Cancel first.

## Try it (Mac)
1. SSH forwards: receiver 1 control/stream -> 15557/15556 (as for Josh's version), receiver 2 -> 15567/15566.
2. Sidecar, read-only first: `cd cpp_daqiri/dm_ext && ../../../.venv/bin/python stem_ops_sidecar.py --site ../../site/lbl_bench.json`
   (add `--allow-write` when you want the buttons to act).
3. In the Windows VM: install the module path as in README.md (point it at `dm_ext`), run `stem_dm_viewer.py` in DM (background script).
   The VM must reach the Mac's forwarded ports: bind the forwards to an address the VM can see and change the endpoints at the top of the viewer;
   the sidecar `--listen` likewise. (Josh's default assumes everything on 127.0.0.1 of the DM machine.)

## Tests
`cd cpp_daqiri/dm_ext && PYTHONDONTWRITEBYTECODE=1 QT_QPA_PLATFORM=offscreen ../../../.venv/bin/python -m unittest test_dm_ext test_dm_control test_dm_viewer`
-> 46 tests, all pass (Josh's originals unchanged + new ones in test_dm_ext.py): column map (incl. equality with the Qt GUI), ops read-only refusal,
write paths against fake receivers (dark on both, stop at first failure, tile sync, bring-up runner, abort, one-at-a-time), bridge routing
(ops vs receiver, dead sidecar, no sidecar), palette consistency (every identifier/handler/command exists), real-ZMQ loopback, viewer with map + 2 receivers.
Not testable here (no DM): the `.s` script actually compiling/rendering in GMS, `OKCancelDialog`, window behaviour. The `.s` additions copy Josh's patterns
and are brace/identifier-checked, but treat the first run in DM as the real test.

## Choices I made (best guesses) — please confirm or redirect
1. Orchestration lives in a Mac-side sidecar, not in DM and not (yet) in the IGX instrument service: zero risk for the IGXs, DM stays thin. Moving it
   into the instrument service later keeps the same `ops.*` protocol.
2. Writes are opt-in (`--allow-write`) and OK/Cancel-confirmed in the palette.
3. `ops.bringup` reuses `tlbbtc_full_bringup.py` as a subprocess (mask default 0x03f00000); it does NOT do frame alignment (needs bursts, Qt GUI "Align frames").
4. Dark: the palette field takes either a container path (`/data/darks/...h5`, file must already be on each receiver) or a bare archive name `dark_<stamp>.h5`, which the sidecar first copies (md5-checked) to every receiver host and then applies. `ops.latest_dark` reports the newest archive dark. TAKING a dark is not in DM yet (use the Qt GUI).
5. Both receivers get the same dark path; each needs the file in its own `/data/darks`.
6. Display shows every receiver in its own window; no tile-merge of the two receivers (each receiver already gets all tiles).

## Critical questions
- Network: what addresses can the Windows VM reach on the Mac (bridged vs NAT)? Determines endpoints/forwards.
- Does GMS's Python have pyzmq + numpy (Josh says it is needed; his simple version started in your VM, so likely yes)?
- Should "Take dark" move into the sidecar too (needs a burst capture + copy to both IGXs)? Should alignment?
- Dockable palette vs floating (dockable needs a compiled plugin).
- Is the 2 Hz display limit enough for the electron-microscope workflow?

## Not done / next
Take dark + alignment in the sidecar; the camera/scan tabs use the first receiver's instrument service only; a long operation log is only the last step in the palette
(full log: sidecar `ops.status`); no DM-side tests of the `.s`.
