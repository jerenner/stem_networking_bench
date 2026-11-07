#!/usr/bin/env python3
"""Make the candidate-pixel mask for the receiver's bad-pixel filter (HDF5, dataset /bad_pixel_candidates, uint8 [1024, 3840]).

The quantized "dot" words (raw = 128k-4, see BitError / HANDOFF_dot_findings) occur only on RTL-decoded ADC channels 3 and 7
(measured 2026-11-06: 51.6% / 48.3%, 0% on the other six). This marks every pixel of the chosen channels (default 3 and 7,
25% of the sensor) as a candidate; the receiver then replaces only pixels that also carry the dot word pattern AND deviate from
their half-column neighbours.

Geometry = the receiver's layout version 2 (stem_frame_rows.h row permutation, tile placement of stem_fpga_tiles.h as used by
analysis/ramp_check.py): CORE links 6-29 = 32 rows x 128 cols tiles, 1:16 split (col = 16*ch + k); ZLP links 0-5 = 128 x 32 tiles,
1:4 split. Regenerate the mask if the tile placement ("provisional" in the receiver README) or the row layout ever changes.
usage: python make_bad_pixel_mask.py out.h5 [--channels 3,7] [--zlp-slot-order read_then_row|row_then_read]
       python make_bad_pixel_mask.py --selftest"""
import argparse
import sys

import numpy as np

H, W, HALF, REF_ROWS = 1024, 3840, 512, 32
LAYOUT_VERSION = 2


def orient_row(row):
    """Receiver stream row -> stored row (layout version 2, stem_frame_rows.h orient_detector_row)."""
    if REF_ROWS <= row < HALF:
        return REF_ROWS + HALF - 1 - row
    if HALF <= row < H:
        if row < HALF + REF_ROWS:
            return H + HALF - 1 - row
        return row - REF_ROWS
    return row


ORIENT = np.array([orient_row(r) for r in range(H)], dtype=np.int64)


def tile_geometry(half, link, slot, zlp_order="read_then_row"):
    """(stream_rows[32,128], cols[32,128]) of the tile's samples in packet order."""
    if link >= 6:
        r0, c0 = half * HALF + slot * 32, 768 + (link - 6) * 128
        rr, cc = np.meshgrid(np.arange(32), np.arange(128), indexing="ij")
        return r0 + rr, c0 + cc
    read, vt = (slot // 4, slot % 4) if zlp_order == "read_then_row" else (slot % 4, slot // 4)
    r0, c0 = half * HALF + vt * 128, read * 192 + link * 32
    rr, cc = np.meshgrid(np.arange(128), np.arange(32), indexing="ij")
    return (r0 + rr).reshape(32, 128), (c0 + cc).reshape(32, 128)


def to_channels(p, link):
    """p[..., 32, 128] packet -> [..., 8 channels, 512 time-ordered samples]."""
    lead = p.shape[:-2]
    if link >= 6:
        q = np.moveaxis(p.reshape(lead + (32, 8, 16)), -2, -3)
    else:
        q = np.moveaxis(p.reshape(lead + (32, 4, 8, 4)), -2, -4)
    return q.reshape(lead + (8, 512))


def channel_map(zlp_order="read_then_row"):
    """uint8 [H, W]: ADC channel (0..7) of every stored pixel; asserts the pixel -> (tile, channel, t) map is a bijection."""
    ch = np.full((H, W), 255, np.uint8)
    seen = np.zeros((H, W), np.int8)
    for half in (0, 1):
        for link in range(30):
            for slot in range(16):
                rows, cols = tile_geometry(half, link, slot, zlp_order)
                r = ORIENT[to_channels(rows[None], link)[0]]
                c = to_channels(cols[None], link)[0]
                ch[r, c] = np.arange(8, dtype=np.uint8)[:, None]
                np.add.at(seen, (r, c), 1)
    if not (seen == 1).all():
        raise RuntimeError("pixel -> channel map is not a bijection")
    return ch


def build_mask(channels, zlp_order="read_then_row"):
    return np.isin(channel_map(zlp_order), list(channels)).astype(np.uint8)


def selftest():
    m = build_mask((3, 7))
    frac = float(m.mean())
    assert abs(frac - 0.25) < 1e-9, frac
    core = m[:, 768:]
    assert abs(float(core.mean()) - 0.25) < 1e-9
    # CORE tiles: channel = (col within the 128-col tile) // 16; channels 3, 7 = cols 48-63 and 112-127 of every tile
    cols = np.nonzero(core[100])[0]
    assert set((cols % 128) // 16) == {3, 7}, set((cols % 128) // 16)
    # orientation permutation is a bijection and keeps the reference rows at the detector edges
    assert sorted(ORIENT.tolist()) == list(range(H))
    print(f"selftest ok: {int(m.sum())} candidate pixels = {100 * frac:.1f}% of {H}x{W}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("output", nargs="?")
    ap.add_argument("--channels", default="3,7")
    ap.add_argument("--zlp-slot-order", default="read_then_row", choices=["read_then_row", "row_then_read"])
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.output:
        sys.exit("output .h5 path required (or --selftest)")
    import h5py
    chans = tuple(int(c) for c in a.channels.split(","))
    m = build_mask(chans, a.zlp_slot_order)
    with h5py.File(a.output, "w") as f:
        d = f.create_dataset("bad_pixel_candidates", data=m, compression="gzip")
        d.attrs["channels"] = np.array(chans, dtype=np.int32)
        d.attrs["row_layout_version"] = LAYOUT_VERSION
        # the receiver's correction-file loader insists on the row-orientation attributes (same names as dark frames / bursts)
        d.attrs["flip_top_imaging_rows"] = np.int32(1)
        d.attrs["flip_bottom_reference_rows"] = np.int32(1)
        d.attrs["detector_row_layout_version"] = np.int32(LAYOUT_VERSION)
        d.attrs["zlp_slot_order"] = a.zlp_slot_order
        d.attrs["note"] = "ADC-channel candidates for the quantized-dot bad-pixel filter; see scripts/make_bad_pixel_mask.py"
    print(f"wrote {a.output}: {int(m.sum())} candidate pixels ({100 * float(m.mean()):.1f}%), channels {chans}")


if __name__ == "__main__":
    main()
