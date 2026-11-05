# TLBBTC slow-control emulation

This extends the persistent `emulated_readonly` instrument service with the
big-endian protocol supplied in `slow_control/jesd_regs.py`. The original camera
text and legacy six-lane register-420 emulator remain available independently.
The new responder has **two independent banks, each with eight input-mask
bits**: board 0 is labeled Top/master and board 1 Bottom/slave for this demo.
Those positions are explicit demo labels, not a verified wiring map.

## Scope and assumptions

- One mask bit refers to one JESD input in that board's register bank, not an
  Ethernet output interface, receiver index, image-packet tile, or pixel mask.
- Bit `i=1` in the disable mask ignores input `i`. Checked **enabled** boxes
  therefore produce a zero mask bit. `0xC0` disables inputs 6 and 7 on one board.
- JESD sync is interpreted as active-high by default, explicitly labeled
  **assumed**. Raw sync bits remain visible. `sync_active_high: false` reverses
  the interpretation without changing the protocol.
- Masking an unavailable input bypasses it in the simulated readout gate; it
  does not repair its data link. Its receive/sync flags may remain low while
  readout is no longer stalled. FIFO-empty status alone is not declared a
  failure: the separate readout-stalled flag and blocking mask provide context.
- The assumed relationship of Ethernet interfaces to top/bottom boards and
  receiver streams is not used to derive channel identities. No update is made
  to `expected_source_mask`, `expected_tile_ids`, frame geometry, or processing.
- This is a control/status model, not detector-frame generation. Changing the
  simulated mask does not alter data arriving from actual FPGA streams or from
  DAQIRI's synthetic/HDF5 sources.

`hardware_readonly` stays read-only and rejects the new slow-control commands.
This step does not add physical TLBBTC access, writes, Ethernet FEC control,
CMAC reset, or JESD resynchronization. The general read-only capability remains
true for camera/legacy actions; a separate `simulated_mask_write` capability
permits the one mask operation only on the loopback emulator.

## Enable on the IGX

Pull the code and rebuild the existing RX/ZeroMQ Docker image. No new Python
packages, network privileges, or forwarded ports are required by this extension.
Under your existing `instrument.emulator` settings, add:

```yaml
instrument:
  # Keep enabled, mode: emulated_readonly, endpoint, and service_binary unchanged.
  emulator:
    # Keep your existing camera and legacy module settings here too.
    slow_control:
      enabled: true
      sync_active_high: true  # Assumed polarity until confirmed on hardware.
```

Merge this into the existing block, rather than introducing duplicate YAML
keys or replacing the other fields. Restart the supervisor/container with your
usual run command. The installed `configs/stem_instrument_emulated.yaml` already
includes these settings for an instrument-only run with acquisition stopped.
The separate legacy `module_count` setting does not change the new two-board,
eight-input-per-board layout. Omitting `slow_control.enabled` leaves the
extension disabled and preserves the previous emulator behavior.

Update the local Qt/DM checkout as well. Both GUIs communicate through the same
public supervisor control port, normally 5557; they never open an FPGA socket.

## Interactive test

In Qt, open **Camera / detector -> Input masks / JESD**. The page uses the
existing vertical scroll area so all controls remain reachable on small screens.

1. Select Top / board 0 and click **Read selected board status**. Initially all
   eight inputs are enabled, mask `0x00`, and the assumed active-high sync bits
   are set. Requested and actual masks are displayed separately.
2. Select condition **stalled**, affected input **6**, then **Set simulated
   condition**. Read status again. It should show stalled readout, blocking mask
   `0x40`, FIFO empty for input 6, and low RX/sync flags for that input.
3. Uncheck **Input 6 enabled**, then **Apply simulated mask and verify**. Actual
   readback becomes `0x40`; readout is no longer stalled. Input 6 is disabled,
   but its sync remains low: the link was bypassed, not repaired.
4. Re-enable input 6 and apply: the stall returns. Switch to Bottom / board 1
   and read its status to verify that the other board's mask was not changed.
5. Return to Top, select **healthy**, set that condition, and read again. Mask
   values are preserved across condition changes; set the desired enabled
   inputs explicitly to restore the original mask.

Readbacks are cached and timestamped. Ordinary GUI polling sends no additional
slow-control transactions. A changed condition makes the selected board's old
sample stale. Mask editing/apply is enabled only after a fresh status read.
Pending Qt checkbox edits are not overwritten by ordinary status polls;
selecting another board reloads its own actual mask and discards unsent edits.

In DigitalMicrograph, open **Links -> Input mask**. Select the board, **Read
selected board status**, **Refresh displayed readings**, then **Load actual
mask** before changing checkboxes and applying. A loaded draft is tied to its
board to avoid accidentally applying another board's settings. The adjacent
**JESD status** sub-tab displays that selected board, per-input flags, and
simulated fault controls. These are DM-script/Python bridge additions; native
GMS layout/execution still requires validation on the Windows DM installation.

## Fault cases and automated validation

Conditions can be selected independently for each board:

| Condition | Effect |
| --- | --- |
| `healthy` | Valid receive/sync inputs; no empty-FIFO blocking |
| `stalled` | Selected input loses RX/sync and is FIFO-empty; readout stalls unless masked |
| `unsynchronized` | Selected sync/RX flags low, without a simulated FIFO stall |
| `timeout` | Replies dropped |
| `malformed_reply` | Incorrect reply magic; client rejects it |
| `missing_firmware` | Registers return `0xDEADF00D`; no mask write is attempted |
| `readback_mismatch` | Write acknowledged but mask unchanged; a different requested mask fails verification |

Failed reads remain explicitly stale/error rather than turning into zero-valued
healthy samples. A mask write is never declared successful merely because its
UDP echo arrived: actual mask readback must match. After failed verification,
the GUI retains the requested mask and the observed actual mask separately.
Successful transport of a status containing a stall or bad sync is a completed
read, not a declaration that the board is healthy.

With the supervisor already running, use the installed validation client:

```bash
# Replace the container name if your run command uses a different one.
sudo docker exec stem-instrument-demo python3 \
  /opt/stem_daqiri/bin/validate_tlbbtc_emulator.py --exercise-failures
```

Alternatively run from a host checkout with `pyzmq` installed:

```bash
python cpp_daqiri/scripts/validate_tlbbtc_emulator.py \
  --endpoint tcp://127.0.0.1:15557 --exercise-failures
```

The client checks the backend/capability before doing anything other than
`get_state`. It tests both masks, exercises stall/bypass and error cases,
restores the original masks, and finishes with healthy simulated conditions.
It refuses a real-hardware or old mock backend.

## Protocol and implementation details

Each request is 24 bytes: 16 ignored header bytes followed by a big-endian
32-bit address and 32-bit data word. Address bit 31 is **1 for read**, **0 for
write**. Replies begin with the eight-byte magic `>TLBBTC<`, followed by eight
header bytes and the echoed address/data pair. Register meanings are:

| Address | Meaning |
| --- | --- |
| `0x0420` | Disable mask, low eight bits, read/write |
| `0x0421` | RX-valid input bits |
| `0x0422` | FIFO-almost-empty input bits |
| `0x0423` | Raw JESD sync bits |
| `0x0424` | Bit 0 stalled; bits 31:16 wrapping frame counter |
| `0x0425` | Low eight bits DIP switches; bit 8 slave role |

The derived blocking mask is `fifo_empty & ~disable_mask & 0xff`. A missing
required register fails the read; `0x0425` can independently be absent on older
firmware, in which case board role is unknown, not decoded from the sentinel.
The simulated frame counter advances at a nominal 20 Hz when readout is not
stalled. This is illustrative, not a timing model of the detector or scan.

This protocol is separate from the old little-endian **decimal register 420**
protocol on port 42000. New address `0x0420` is decimal 1056. The new class uses
only numeric IPv4 loopback destinations, with a fresh connected UDP socket per
attempt, peer filtering, address/magic/length checks, and a total response
deadline that unrelated packets cannot prolong. Its allowlist permits only the
status registers and writes to the mask; mask values outside `[0,255]` are
rejected rather than truncated. Required firmware registers are read before a
write, then the status is read again to verify it.

The emulator binds ephemeral loopback ports and replies to the client's source
port. Payload framing is exercised, but this does not test physical board
addresses, fixed-port-21315 routing/binding, network configuration, or firmware
behavior. No real FPGA address is accepted by this test adapter.

New intents are `detector.read_slow_control` (`board_id`),
`detector.set_input_mask` (`board_id`, `disable_mask`), and
`emulator.set_slow_control_fault` (`board_id`, `scenario`, `input_index`). The
first two run on the existing serialized instrument worker, return operation
IDs promptly, and publish cached data under `instrument.slow_control.boards`.
No raw register, host, or port can be selected by a remote request.

For hardware-free tests, run the instrument suite documented in
[`README.md`](README.md#hardware-free-verification), including `test_tlbbtc.py`.
With `STEM_TEST_SUPERVISOR_BIN` set, the native supervisor integration also runs
the new end-to-end validation client. GUI/DM tests cover mask polarity,
independent drafts, stale/write guards, and the displayed active-high assumption.
