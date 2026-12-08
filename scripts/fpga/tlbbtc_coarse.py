#!/usr/bin/env python3
"""Coarse-shift one or both HTG-940 boards and resync the master/slave frame link (any host of the site).

usage:
  tlbbtc_coarse.py master 16          # drop 16 samples on the master (CORE 1 row, ZLP 4 rows)
  tlbbtc_coarse.py slave --rows 2     # 2 CORE rows = 32 samples on the slave
  tlbbtc_coarse.py both --rows -1     # move back 1 CORE row on both (8192 - 16 samples)
  tlbbtc_coarse.py status             # no change: coarse / restarts / frame link of both boards

Units: 1 sample = 1 pixel step of every ADC channel. CORE: 16 samples per row, 512 rows = 8192 samples (whole frame).
ZLP: 4 samples per row, 512 rows = 2048 samples (one of 4 passes per frame). Multiples of 16 keep both on whole rows.
Coarse is RELATIVE (each call shifts again) and restarts the board's frame numbering, so the slave always reloads the
master frame number afterwards and both link counters are cleared. Dropping N samples moves content N samples earlier
(toward row 0 in readout order). Any shift invalidates the dark.

Slow control goes to the host on each board's 1G cable (site file, see scripts/doeels_site.py; locally when this
script runs there, else over SSH), using board_ctl.py piped over stdin. Every shift is appended to
<site logs.liveness_dir>/../coarse_log.txt with the running sum since the board's last FIFO restart (0x0429 only holds
the last value written). Site file: --site, else $DOEELS_SITE, else site/lbl_bench.json.
"""
import argparse
import os
import sys
import time

import site_ops

BOARDS = ("master", "slave")
SITE = None  # set in main() (or by an importing script via use_site)
LOG = ""


def use_site(path=None, master_only=False):
    """Load the site; BOARDS becomes the boards in use (site 'boards_in_use', or master only)."""
    global SITE, LOG, BOARDS
    SITE = site_ops.doeels_site.load(path)
    BOARDS = ("master",) if master_only else SITE.boards_in_use
    logs = os.path.expanduser(SITE.data.get("logs", {}).get("liveness_dir", "~/claude_work/liveness"))
    LOG = os.path.join(os.path.dirname(logs.rstrip("/")), "coarse_log.txt")
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    return SITE


def ops(board, *operations):
    try:
        return site_ops.board_ops(SITE or use_site(), board, *operations)
    except RuntimeError as error:
        sys.exit(str(error))


def running_sum(board, restarts):
    """Sum of logged shifts on this board since its restart counter was last seen at this value."""
    total = 0
    try:
        for line in open(LOG):
            f = line.split()
            if len(f) >= 4 and f[2] == board and f[3] == "RESET":  # power cycle / bring-up: coarse back to 0
                total = 0
            elif len(f) >= 5 and f[2] == board and int(f[3]) == restarts:
                total += int(f[4])
    except FileNotFoundError:
        pass
    return total % 8192


def show(label):
    print(f"-- {label}")
    for board in BOARDS:
        r = {int(k, 16): v for k, v in ops(board, "status")[0].items()}
        align, link, cnt, err = r[0x0426], r[0x042A], r[0x042D], r[0x042E] & 0xFFFF
        restarts = align >> 16
        s = running_sum(board, restarts)
        if board == "master":
            lk = "link tx " + ("ON, driving" if link >> 6 & 1 else "OFF")
        else:
            lk = (f"link {'IN SYNC' if link >> 3 & 1 else 'NOT in sync'}  alive={link >> 1 & 1} "
                  f"mismatch(sticky)={link >> 4 & 1}")
        print(f"   {board:6s} frame={r[0x042C]:<11d} restarts={restarts} coarse_done={align >> 11 & 1} "
              f"last_coarse={r[0x0429] & 0x1FFF:<5d} sum_since_restart={s} (CORE {s / 16:g} rows, ZLP {s % 2048 / 4:g} rows"
              f" + {s // 2048} passes)  {lk}  packets={cnt & 0xFFFF} mismatches={cnt >> 16} errors={err}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("board", choices=["master", "slave", "both", "status"])
    ap.add_argument("samples", nargs="?", type=int, help="samples to drop, 0-8191 (or use --rows)")
    ap.add_argument("--rows", type=int, help="CORE rows (x16 samples); negative = move back (8192 - 16*|rows|)")
    ap.add_argument("--site", help="site file (default $DOEELS_SITE or site/lbl_bench.json)")
    ap.add_argument("--master-only", action="store_true", help="slave HTG not in use: skip it everywhere")
    o = ap.parse_args()
    use_site(o.site, o.master_only)
    if o.board in ("slave", "both") and "slave" not in BOARDS:
        ap.error("the slave is not in use (master only)")
    if o.board == "status":
        show("status")
        return
    if (o.samples is None) == (o.rows is None):
        ap.error("give the samples or --rows (one of them)")
    n = (o.rows * 16) % 8192 if o.rows is not None else o.samples
    if not 0 < n <= 8191:
        ap.error("shift must be 1-8191 samples")
    if n % 16:
        print(f"note: {n} is not a multiple of 16: CORE pixels also rotate within each 16-column channel group"
              + ("" if n % 4 == 0 else ", ZLP within each 4-column group"))
    targets = list(BOARDS) if o.board == "both" else [o.board]
    show("before")
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    for board in targets:
        c = ops(board, f"coarse:{n}")[0]
        with open(LOG, "a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {board} {c >> 16} {n}\n")
        print(f"   {board}: dropped {n} samples (CORE {n / 16:g} rows, ZLP {n % 2048 / 4:g} rows + {n // 2048} passes)")
    # master must drive the frame link; then the slave reloads the master frame number; clear both counters
    if not ops("master", "read:0x042A")[0] & 1:
        ops("master", "link:on")
        print("   master: frame link tx was off -> on")
    time.sleep(0.5)
    if "slave" in BOARDS:
        ops("slave", "link:sync")
    time.sleep(1.0)
    for board in BOARDS:
        ops(board, "link:clear")
    print("   " + ("slave reloaded the master frame number; " if "slave" in BOARDS else "") + "link counters cleared")
    time.sleep(2.0)
    show("after (2 s)")


if __name__ == "__main__":
    main()
