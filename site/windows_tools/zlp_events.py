"""READ-ONLY (runs ON igx-daq2): single-electron-event analysis of the ZLP block of float bursts (dark_subtracted / dark_blr / corrected).

For each burst the 4 read passes are treated as 4 images (480 imaging rows x 192 display columns, H5 ZLP permutation; master-only data sit in
rows 32-511 of the native bursts). Per burst it reduces to (all small):
  M1, V, K3 [4,192]   per display column: mean over rows of the per-pixel temporal mean / unbiased variance / third cumulant (k-statistic, 128 frames).
                      For events of random amplitude a arriving at random: V - s0^2 = lambda<a^2>, M1 = lambda<a>, K3 = lambda<a^3> (Gaussian noise has K3 = 0),
                      so A2 = (V - s0^2)/M1 and A3 = K3/(V - s0^2) are event-amplitude gains per column without detecting single events.
  hist [4,192,NBIN]   histogram of the pixel values per display column (bin = 1 count from -30 to 250): the pulse-height spectrum incl. the noise core.
  seed counts / group histograms: local maxima above T_hi = 5 s0 (3x3 maximum) with their 3x3 cluster sum and number of pixels above T_lo = 3 s0,
                      in the column blocks below; isolated = no other pixel of the 3x3 above T_lo.
s0 (read noise) is estimated from the control columns (display 120-180) of the same burst by a robust MAD of the pixel values.
usage: python zlp_events.py BURSTDIR OUT.npz [--bursts 133,134,135,136] [--rx 0]
"""
import argparse
import glob
import os
import time

import h5py
import numpy as np

COLUMNS = np.array([12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3, 28, 29, 30, 31, 24, 25, 26, 27, 20, 21, 22, 23, 16, 17, 18, 19, 44, 45, 46, 47, 40, 41, 42, 43, 36, 37, 38, 39, 32, 33, 34, 35, 60, 61, 62, 63, 56, 57, 58, 59, 52, 53, 54, 55, 48, 49, 50, 51, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 108, 109, 110, 111, 104, 105, 106, 107, 100, 101, 102, 103, 96, 97, 98, 99, 124, 125, 126, 127, 120, 121, 122, 123, 116, 117, 118, 119, 112, 113, 114, 115, 140, 141, 142, 143, 136, 137, 138, 139, 132, 133, 134, 135, 128, 129, 130, 131, 156, 157, 158, 159, 152, 153, 154, 155, 148, 149, 150, 151, 144, 145, 146, 147, 172, 173, 174, 175, 168, 169, 170, 171, 164, 165, 166, 167, 160, 161, 162, 163, 188, 189, 190, 191, 184, 185, 186, 187, 180, 181, 182, 183, 176, 177, 178, 179])
NAT = np.stack([p * 192 + COLUMNS for p in range(4)])            # [4,192] native column of (pass, display column)
ROWS = slice(32, 512)
NBIN, LO = 280, -30                                              # value histogram: -30 .. 250
GROUPS = {"c48_63": (48, 64), "c64_79": (64, 80), "c80_95": (80, 96), "c96_111": (96, 112), "ctrl_0_47": (0, 48), "ctrl_112_191": (112, 192)}
SBIN, SMAX = 250, 250                                            # seed peak histogram 0..250 (1 count)
CBIN, CMAX = 200, 400                                            # 3x3 sum histogram 0..400 (2 counts)


def stats_from_moments(S1, S2, S3, n):
    m = S1 / n
    var = (S2 - n * m * m) / (n - 1)
    mu3 = S3 / n - 3 * m * S2 / n + 2 * m ** 3
    k3 = mu3 * n * n / ((n - 1) * (n - 2))
    return m, var, k3


def neighbours(img):
    """9 shifted views of img [R,P,C] along rows and columns (edge pixels get -inf neighbours)."""
    pad = np.full((img.shape[0] + 2, img.shape[1], img.shape[2] + 2), -np.inf, dtype=img.dtype)
    pad[1:-1, :, 1:-1] = img
    return [pad[1 + dr:1 + dr + img.shape[0], :, 1 + dc:1 + dc + img.shape[2]] for dr in (-1, 0, 1) for dc in (-1, 0, 1)]


def process(path, rx_label):
    with h5py.File(path, "r") as f:
        ds = f["frames"] if "frames" in f else f[next(iter(f.keys()))]
        n = ds.shape[0]
        S1 = np.zeros((480, 4, 192)); S2 = np.zeros_like(S1); S3 = np.zeros_like(S1)
        hist = np.zeros((4 * 192, NBIN + 2), dtype=np.int64)
        # pass 1: sums and the value histogram
        frames = []
        for i in range(n):
            img = ds[i][ROWS][:, NAT].astype(np.float64)            # [480,4,192]
            frames.append(img.astype(np.float32))
            S1 += img; S2 += img * img; S3 += img ** 3
            idx = np.clip(np.floor(img - LO).astype(np.int64), -1, NBIN) + 1          # 0 = underflow, NBIN+1 = overflow
            col = (np.arange(4)[None, :, None] * 192 + np.arange(192)[None, None, :]) * np.ones((480, 1, 1), dtype=np.int64)
            hist += np.bincount((col * (NBIN + 2) + idx).ravel(), minlength=4 * 192 * (NBIN + 2)).reshape(4 * 192, NBIN + 2)
    m, var, k3 = stats_from_moments(S1, S2, S3, n)
    # read noise from the control columns
    ctrl = np.concatenate([fr[:, :, 120:181].ravel() for fr in frames[::8]])
    med = np.median(ctrl)
    s0 = 1.4826 * np.median(np.abs(ctrl - med))
    T_hi, T_lo = 5 * s0, 3 * s0
    seed_cnt = np.zeros((4, 192), dtype=np.int64)
    pix_hi = np.zeros((4, 192), dtype=np.int64)
    col_sum = np.zeros((192, CBIN), np.int64)       # per display column: 3x3 cluster-sum spectrum of the events (passes pooled)
    col_peak = np.zeros((192, SBIN), np.int64)      # per display column: peak-pixel spectrum of the events
    col_iso = np.zeros((192, SBIN), np.int64)       # per display column: peak spectrum of the isolated (single-pixel) events
    gh = {g: {"peak": np.zeros(SBIN, np.int64), "sum": np.zeros(CBIN, np.int64), "size": np.zeros(10, np.int64), "iso_peak": np.zeros(SBIN, np.int64)} for g in GROUPS}
    interior = np.zeros((480, 4, 192), dtype=bool)
    interior[1:-1, :, 1:-1] = True
    for img in frames:
        nb = neighbours(img)
        centre = nb[4]
        is_max = interior & (centre > T_hi)
        for k, other in enumerate(nb):
            if k != 4:
                is_max &= centre >= other
        pix_hi += (interior & (centre > T_hi)).sum(axis=0)
        rr, pp, cc = np.nonzero(is_max)
        if len(rr) == 0:
            continue
        nsum = sum(np.where(np.isfinite(o), o, 0.0)[rr, pp, cc] for o in nb)
        nabove = sum((np.where(np.isfinite(o), o, -1e9)[rr, pp, cc] > T_lo).astype(int) for o in nb)
        seed_cnt += np.bincount(pp * 192 + cc, minlength=4 * 192).reshape(4, 192)
        pk = np.clip(centre[rr, pp, cc], 0, SMAX - 1).astype(int)
        sm = np.clip(nsum / (CMAX / CBIN), 0, CBIN - 1).astype(int)
        col_sum += np.bincount(cc * CBIN + sm, minlength=192 * CBIN).reshape(192, CBIN)
        col_peak += np.bincount(cc * SBIN + pk, minlength=192 * SBIN).reshape(192, SBIN)
        isel = nabove == 1
        if isel.any():
            col_iso += np.bincount(cc[isel] * SBIN + pk[isel], minlength=192 * SBIN).reshape(192, SBIN)
        for g, (a, b) in GROUPS.items():
            sel = (cc >= a) & (cc < b)
            if sel.any():
                gh[g]["peak"] += np.bincount(pk[sel], minlength=SBIN)
                gh[g]["sum"] += np.bincount(sm[sel], minlength=CBIN)
                gh[g]["size"] += np.bincount(np.clip(nabove[sel], 0, 9), minlength=10)
                iso = sel & (nabove == 1)
                if iso.any():
                    gh[g]["iso_peak"] += np.bincount(pk[iso], minlength=SBIN)
    out = {
        "M1": m.mean(axis=0), "V": var.mean(axis=0), "K3": k3.mean(axis=0), "hist": hist.reshape(4, 192, NBIN + 2),
        "seed_cnt": seed_cnt, "pix_hi": pix_hi, "n_frames": np.array(n), "s0": np.array(s0), "T_hi": np.array(T_hi), "T_lo": np.array(T_lo),
        "mean_img_rowsum": m.mean(axis=2),                                  # [480,4] mean over display columns per row and pass
        "col_sum": col_sum, "col_peak": col_peak, "col_iso": col_iso,
    }
    for g in GROUPS:
        for k, v in gh[g].items():
            out[f"{g}__{k}"] = v
    return out, s0, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("burstdir"); ap.add_argument("out")
    ap.add_argument("--bursts", default="133,134,135,136")
    ap.add_argument("--rx", type=int, default=0)
    o = ap.parse_args()
    print("zlp_events.py version 2 (per-column spectra: col_sum, col_peak, col_iso)", flush=True)
    result = {"version": np.array(2)}
    t0 = time.time()
    for number in [int(x) for x in o.bursts.split(",")]:
        hits = sorted(glob.glob(os.path.join(o.burstdir, f"stem_burst_rx{o.rx}_{number}_*.h5")))
        if not hits:
            print(f"burst {number} rx{o.rx}: MISSING"); continue
        out, s0, n = process(hits[0], o.rx)
        stage = os.path.basename(hits[0]).split("_", 4)[-1][:-3]
        for k, v in out.items():
            result[f"b{number}__{k}"] = v
        result[f"b{number}__stage"] = np.array(stage)
        nseed = out["seed_cnt"][:, 64:96].sum()
        print(f"burst {number} ({stage}): {n} frames, read noise s0 {s0:.2f}, T_hi {5 * s0:.1f}; seeds in display cols 64-95: {int(nseed):,} "
              f"({nseed / (n * 4 * 480 * 32):.4f} per pixel and frame); control cols 120-180: {int(out['seed_cnt'][:, 120:181].sum()):,}   [{time.time() - t0:.0f} s]", flush=True)
    np.savez_compressed(o.out, **result)
    print("wrote", o.out, f"{os.path.getsize(o.out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
