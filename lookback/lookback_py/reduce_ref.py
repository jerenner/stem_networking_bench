"""NumPy reference of the GPU per-frame reduction (frame -> spectrum -> projections).

Mirrors cpp/lookback_kernels.cu operation by operation:
  1. x = raw - dark (float32).
  2. X-ray veto (core-loss imaging pixels only): s3 = 3x3 sum of x, neighbours
     outside the core imaging block count as 0, added in row-major order in
     float32 (bit-identical to the GPU). Pixels with s3 > threshold are hot;
     every core imaging pixel within the veto radius (Chebyshev distance) of a
     hot pixel is dropped.
  3. BLR: per frame, half and column group (4 ZLP / 16 core columns), the mean
     of x over that half's BLR rows (float64, summed sequentially over rows, then
     over the group's columns, then rounded to float32) is subtracted from its
     imaging rows: v = x - blr.
  4. Core columns: add min(v, cap) where v > threshold; a dropped pixel instead
     adds its row's beam-profile weight to the column's dropped fraction, and the
     column sum is divided by (1 - dropped fraction). ZLP columns: analog sum of v, or, with the
     plan's zlp_threshold_adu > 0, the sum of the values above that threshold (measured data: the
     analog sum of a nearly empty lane is mostly baseline noise).
     Column sums are float64, sequential over the rows of each half, top + bottom.
     Steps 1-6 are bit-identical on the GPU; the projections agree to ~1e-15.
  5. Divide by ADU per electron (core or ZLP value).
  6. Fold the four ZLP lanes and append the core columns -> stitched spectrum.
  7. Projections (float64): the non-aligned windows first (ZLP and its
     energy-weighted sum), the frame's ZLP centroid delta = zlp_E / zlp, then
     the aligned windows shifted by delta. Column s covers [E_s - d/2, E_s + d/2]
     with E_s = (s - zlp_column) * d; its weight is the fraction of that bin
     inside the window, times (E_s - delta) when the window is energy-weighted.
"""
from __future__ import annotations

import numpy as np


def _shift_or(mask: np.ndarray, radius: int, axis: int) -> np.ndarray:
    out = mask.copy()
    n = mask.shape[axis]
    for d in range(1, radius + 1):
        src_hi = [slice(None)] * mask.ndim
        dst_lo = [slice(None)] * mask.ndim
        src_hi[axis] = slice(d, n)
        dst_lo[axis] = slice(0, n - d)
        out[tuple(dst_lo)] |= mask[tuple(src_hi)]
        out[tuple(src_hi)] |= mask[tuple(dst_lo)]
    return out


class Reducer:
    def __init__(self, plan: dict, pedestal: np.ndarray, row_weight: np.ndarray | None = None):
        g = plan["geometry"]
        self.h, self.w = g["height"], g["width"]
        self.zw = g["zlp_width"]
        self.lanes, self.lw = g["zlp_lanes"], g["zlp_lane_width"]
        self.zg, self.cg = g["zlp_group_columns"], g["core_group_columns"]
        self.img_top = tuple(g["imaging_top"])
        self.img_bot = tuple(g["imaging_bottom"])
        self.blr_top = tuple(g["blr_top"])
        self.blr_bot = tuple(g["blr_bottom"])
        assert self.img_top[1] == self.img_bot[0], "imaging rows must be contiguous"
        self.r0, self.r1 = self.img_top[0], self.img_bot[1]
        r = plan["reduction"]
        self.thr = np.float32(r["core_threshold_adu"])
        self.cap = np.float32(r["core_cap_adu"])
        self.scale_core = np.float32(r["adu_per_electron_core"])
        self.scale_zlp = np.float32(r["adu_per_electron_zlp"])
        self.xray_thr = np.float32(r["xray_sum3x3_threshold_adu"])
        self.zlp_thr = np.float32(r.get("zlp_threshold_adu", 0.0))
        self.veto_radius = int(r["xray_veto_radius"])
        self.ped = np.asarray(pedestal, dtype=np.float32).reshape(self.h, self.w)
        nrows = self.r1 - self.r0
        if row_weight is None:
            row_weight = np.full(nrows, 1.0 / nrows)
        self.row_weight = np.asarray(row_weight, dtype=np.float32).reshape(nrows)
        self.n_zlp_groups = self.zw // self.zg
        c = np.arange(self.w)
        self.group_of_col = np.where(c < self.zw, c // self.zg, self.n_zlp_groups + (c - self.zw) // self.cg)

        sp = plan["spectrum"]
        self.disp = float(sp["dispersion_eV"])
        self.zlp_col = float(sp["zlp_column"])
        self.ncols = int(sp["columns"])
        assert self.ncols == self.lw + self.w - self.zw
        self.centers = (np.arange(self.ncols, dtype=np.float64) - self.zlp_col) * self.disp
        self.projections = plan["projections"]
        self.features = plan.get("features", [])
        self.templates = None  # [rows, columns] float32, set by the caller when the plan has template features
        a = plan["alignment"]
        self.align_num, self.align_den = int(a["num_index"]), int(a["den_index"])
        self.min_den = float(plan["cusum"]["min_denominator"])
        self.last_hot_per_frame = np.zeros(0, dtype=np.int64)

    # -- raw frame -> per-column sums -------------------------------------------------
    def xray_veto(self, x: np.ndarray) -> np.ndarray:
        """Dropped-pixel mask [F, imaging rows, core columns]."""
        core = x[:, self.r0:self.r1, self.zw:]
        f, nr, nc = core.shape
        pad = np.zeros((f, nr + 2, nc + 2), dtype=np.float32)
        pad[:, 1:-1, 1:-1] = core
        s3 = np.zeros_like(core)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                s3 += pad[:, 1 + dr:1 + dr + nr, 1 + dc:1 + dc + nc]
        hot = s3 > self.xray_thr
        self.last_hot_per_frame = hot.sum(axis=(1, 2)).astype(np.int64)
        if not self.last_hot_per_frame.any():
            return hot
        return _shift_or(_shift_or(hot, self.veto_radius, 1), self.veto_radius, 2)

    @staticmethod
    def _seq_mean(a: np.ndarray, axis: int) -> np.ndarray:
        """Mean with an explicit sequential float64 summation order (the GPU uses the same order)."""
        a = np.moveaxis(a, axis, 0)
        acc = a[0].astype(np.float64)
        for j in range(1, a.shape[0]):
            acc += a[j]
        return acc / a.shape[0]

    def _blr(self, x: np.ndarray, rows: tuple[int, int]) -> np.ndarray:
        band = self._seq_mean(x[:, rows[0]:rows[1], :], 1)                         # [F, W] float64
        zlp = self._seq_mean(band[:, :self.zw].reshape(band.shape[0], -1, self.zg), 2)
        core = self._seq_mean(band[:, self.zw:].reshape(band.shape[0], -1, self.cg), 2)
        groups = np.concatenate([zlp, core], axis=1).astype(np.float32)          # [F, groups]
        return groups[:, self.group_of_col]                                       # [F, W]

    def column_sums_adu(self, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(veto-corrected ADU sum per raw column float64 [F, W], dropped fraction [F, core W])."""
        x = frames.astype(np.float32) - self.ped[None]
        veto = self.xray_veto(x)
        out = np.zeros((x.shape[0], self.w), dtype=np.float64)
        for img, blr_rows in ((self.img_top, self.blr_top), (self.img_bot, self.blr_bot)):
            v = x[:, img[0]:img[1], :] - self._blr(x, blr_rows)[:, None, :]
            lane = v[:, :, :self.zw]
            if self.zlp_thr > 0:
                lane = np.where(lane > self.zlp_thr, lane, np.float32(0))
            out[:, :self.zw] += lane.sum(axis=1, dtype=np.float64)
            core = v[:, :, self.zw:]
            core = np.where(core > self.thr, np.minimum(core, self.cap), np.float32(0))
            core[veto[:, img[0] - self.r0:img[1] - self.r0, :]] = 0
            out[:, self.zw:] += core.sum(axis=1, dtype=np.float64)
        dropped = (veto * self.row_weight[None, :, None].astype(np.float64)).sum(axis=1)
        out[:, self.zw:] /= (1.0 - dropped)
        return out, dropped

    def column_sums(self, frames: np.ndarray) -> np.ndarray:
        """Electron-equivalent sum per raw column, float32 [F, W]."""
        out, _ = self.column_sums_adu(frames)
        out[:, :self.zw] /= self.scale_zlp
        out[:, self.zw:] /= self.scale_core
        return out.astype(np.float32)

    def stitch(self, cols: np.ndarray) -> np.ndarray:
        s = np.zeros((cols.shape[0], self.ncols), dtype=np.float32)
        for lane in range(self.lanes):
            s[:, :self.lw] += cols[:, lane * self.lw:(lane + 1) * self.lw]
        s[:, self.lw:] = cols[:, self.zw:]
        return s

    # -- spectrum -> projections -----------------------------------------------------
    def weights(self, proj: dict, delta: np.ndarray) -> np.ndarray:
        """[F, S] window weights for per-frame alignment offsets delta [F] (eV)."""
        lo, hi = proj["window_eV"]
        a = self.centers[None, :] - 0.5 * self.disp - delta[:, None]
        b = a + self.disp
        ov = np.maximum(np.minimum(b, hi) - np.maximum(a, lo), 0.0) / self.disp
        if proj.get("weight", "flat") == "energy":
            ov = ov * (self.centers[None, :] - delta[:, None])
        return ov

    def project(self, spectra: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s = spectra.astype(np.float64)
        n = s.shape[0]
        out = np.zeros((n, len(self.projections)), dtype=np.float64)
        zero = np.zeros(n)
        for k, p in enumerate(self.projections):
            if not p.get("align", True):
                out[:, k] = (s * self.weights(p, zero)).sum(axis=1)
        den = out[:, self.align_den]
        delta = np.where(den >= self.min_den, out[:, self.align_num] / np.where(den == 0, 1.0, den), 0.0)
        for k, p in enumerate(self.projections):
            if p.get("align", True):
                out[:, k] = (s * self.weights(p, delta)).sum(axis=1)
        return out, delta

    def extra_features(self, spectra: np.ndarray, delta: np.ndarray) -> np.ndarray:
        """The plan's extra features [F, E] float64 (cpp/kernels.cu: extra_features_kernel).

        bin: the spectrum times the fractional overlap of each column with [lo, hi] shifted by the frame's
        ZLP offset delta. template: the spectrum times the template weights, read at the aligned column
        position s - delta / dispersion by linear interpolation (zero outside the columns).
        """
        s = spectra.astype(np.float64)
        n = s.shape[0]
        out = np.zeros((n, len(self.features)), dtype=np.float64)
        cols = np.arange(self.ncols, dtype=np.float64)
        for j, ft in enumerate(self.features):
            if ft["type"] == "bin":  # only the columns the shifted window can touch
                lo, hi = ft["window_eV"]
                c0 = max(0, int(np.floor((lo + delta.min()) / self.disp + self.zlp_col)) - 2)
                c1 = min(self.ncols, int(np.ceil((hi + delta.max()) / self.disp + self.zlp_col)) + 3)
                a = self.centers[None, c0:c1] - 0.5 * self.disp - delta[:, None]
                ov = np.maximum(np.minimum(a + self.disp, hi) - np.maximum(a, lo), 0.0) / self.disp
                out[:, j] = (s[:, c0:c1] * ov).sum(axis=1)
                continue
            w = np.concatenate([[0.0], self.templates[ft["row"]].astype(np.float64), [0.0]])  # index + 1
            u = cols[None, :] - delta[:, None] / self.disp
            i0 = np.floor(u)
            fr = u - i0
            a = np.clip(i0.astype(np.int64) + 1, 0, self.ncols + 1)
            b = np.clip(i0.astype(np.int64) + 2, 0, self.ncols + 1)
            out[:, j] = (s * ((1.0 - fr) * w[a] + fr * w[b])).sum(axis=1)
        return out

    def feature_weights(self) -> np.ndarray:
        """[projections + extra features, columns] weights at zero ZLP offset: feature = weights @ spectrum."""
        zero = np.zeros(1)
        rows = [self.weights(p, zero)[0] for p in self.projections]
        for ft in self.features:
            if ft["type"] == "bin":
                rows.append(self.weights({"window_eV": ft["window_eV"]}, zero)[0])
            else:
                rows.append(self.templates[ft["row"]].astype(np.float64))
        return np.array(rows)

    def reduce(self, frames: np.ndarray):
        """(spectra float32 [F, S], projections float64 [F, K], delta [F], hot pixels per frame [F])."""
        spectra = self.stitch(self.column_sums(frames))
        proj, delta = self.project(spectra)
        return spectra, proj, delta, self.last_hot_per_frame.copy()
