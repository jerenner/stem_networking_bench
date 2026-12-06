"""Raw-frame renderer: expected electrons per raw column -> uint16 DoEELS frame.

Per frame:
  1. Poisson electrons per imaging pixel from (beam row profile) x (expected
     electrons per raw column).
  2. Each electron deposits charge drawn from the 1000-event 200 keV Geant4
     library (mean 663 e-h pairs, Landau-like tail); 3x3 charge sharing uses
     that library's mean spatial fractions.
  3. Optional X-ray / cosmic hits: large Gaussian charge blobs.
  4. Gain (ZLP pixels have 2.8x lower conversion gain), calibrated pedestal
     and per-pixel read noise, global, per-output-group and per-row common
     mode, then 12-bit ADC rounding and clipping.
Reference rows (pattern, meta, BLR) receive no signal; BLR rows share the
group common mode so the reduction's BLR step can remove it.
"""
from __future__ import annotations

import numpy as np

from .model import Geometry, resolve_path


class FrameRenderer:
    def __init__(self, cfg: dict, geom: Geometry):
        det = cfg["detector"]
        assets = np.load(resolve_path(det["assets"]))
        self.geom = geom
        self.ped = assets["pedestal_adu"].astype(np.float32)
        self.noise = assets["read_noise_adu"].astype(np.float32)
        self.pairs = assets["pairs_per_electron"].astype(np.float32)
        self.sharing = assets["sharing_3x3"].astype(np.float32)
        if self.ped.shape != (geom.height, geom.width):
            raise ValueError(f"detector assets {self.ped.shape} do not match geometry")

        w = geom.width
        gain = np.full(w, float(det["gain_adu_per_pair_core"]), dtype=np.float32)
        gain[:geom.zlp_width] /= float(det["zlp_gain_ratio"])
        self.gain = gain

        rows = geom.imaging_rows
        if not np.array_equal(rows, np.arange(rows[0], rows[-1] + 1)):
            raise ValueError("renderer assumes one contiguous imaging block")
        self.r0, self.r1 = int(rows[0]), int(rows[-1]) + 1
        beam = cfg["beam"]
        sigma = float(beam["profile_sigma_rows"])
        prof = np.exp(-0.5 * ((rows - float(beam["profile_center_row"])) / sigma) ** 2)
        # Normalised over the whole plane: electrons outside the imaging rows are lost.
        self.profile = (prof / (sigma * np.sqrt(2 * np.pi))).astype(np.float64)

        self.half_of_row = (np.arange(geom.height) >= geom.half_rows).astype(np.int64)
        self.cm_cols = int(det["group_common_mode_columns"])
        self.cm_group_of_col = np.arange(w) // self.cm_cols
        self.cm_rms = float(det["group_common_mode_rms_adu"])
        self.row_rms = float(det["row_common_mode_rms_adu"])
        self.global_rms = float(det["global_offset_rms_adu"])
        self.adc_max = float(det["adc_max"])
        self.pattern_levels = np.asarray(det["pattern_levels_adu"], dtype=np.float32)
        self.meta_levels = np.asarray(det["meta_levels_adu"], dtype=np.float32)
        self.xray_rate = float(det.get("xray_rate_per_frame", 0.0))
        self.xray_pairs = tuple(float(v) for v in det["xray_pairs_range"])
        self.xray_sigma = tuple(float(v) for v in det["xray_sigma_px_range"])

    # ------------------------------------------------------------------
    def _share(self, charge: np.ndarray) -> np.ndarray:
        rows, cols = charge.shape
        out = np.zeros_like(charge)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                k = self.sharing[dr + 1, dc + 1]
                if k == 0:
                    continue
                dst_r = slice(max(dr, 0), rows + min(dr, 0))
                src_r = slice(max(-dr, 0), rows + min(-dr, 0))
                dst_c = slice(max(dc, 0), cols + min(dc, 0))
                src_c = slice(max(-dc, 0), cols + min(-dc, 0))
                out[dst_r, dst_c] += k * charge[src_r, src_c]
        return out

    def _add_xrays(self, charge: np.ndarray, rng: np.random.Generator) -> list[tuple]:
        hits = []
        count = rng.poisson(self.xray_rate) if self.xray_rate > 0 else 0
        rows, cols = charge.shape
        for _ in range(count):
            r = rng.uniform(0, rows)
            c = rng.uniform(0, cols)
            lo, hi = np.log(self.xray_pairs[0]), np.log(self.xray_pairs[1])
            total = float(np.exp(rng.uniform(lo, hi)))
            sigma = float(rng.uniform(*self.xray_sigma))
            rr = np.arange(int(r) - 4, int(r) + 5)
            cc = np.arange(int(c) - 4, int(c) + 5)
            rr = rr[(rr >= 0) & (rr < rows)]
            cc = cc[(cc >= 0) & (cc < cols)]
            blob = np.exp(-0.5 * (((rr[:, None] + 0.5 - r) ** 2 + (cc[None, :] + 0.5 - c) ** 2) / sigma ** 2))
            blob *= total / max(blob.sum(), 1e-12)
            charge[np.ix_(rr, cc)] += blob.astype(np.float32)
            hits.append((int(r) + self.r0, int(c), total))
        return hits

    def render(self, raw_expected: np.ndarray, rng: np.random.Generator):
        """Return (frame uint16 [H, W], electrons per raw column int32 [W], x-ray hits)."""
        g = self.geom
        lam = self.profile[:, None] * np.asarray(raw_expected, dtype=np.float64)[None, :]
        n = rng.poisson(lam)
        flat = n.ravel()
        nz = np.flatnonzero(flat)
        counts = flat[nz]
        total = int(counts.sum())
        charge = np.zeros(flat.size, dtype=np.float32)
        if total:
            draws = self.pairs[rng.integers(0, self.pairs.size, size=total)]
            starts = np.zeros(counts.size, dtype=np.int64)
            np.cumsum(counts[:-1], out=starts[1:])
            charge[nz] = np.add.reduceat(draws, starts)
        charge = charge.reshape(n.shape)
        hits = self._add_xrays(charge, rng)
        signal = self._share(charge) * self.gain[None, :]

        frame = self.ped + self.noise * rng.standard_normal(self.ped.shape, dtype=np.float32)
        frame += np.float32(self.global_rms * rng.standard_normal())
        cm = (self.cm_rms * rng.standard_normal((2, self.cm_group_of_col.max() + 1))).astype(np.float32)
        frame += cm[self.half_of_row[:, None], self.cm_group_of_col[None, :]]
        frame += (self.row_rms * rng.standard_normal(g.height)).astype(np.float32)[:, None]
        frame[self.r0:self.r1] += signal

        # Pattern (outermost) and meta rows carry fixed reference levels.
        col_phase = (np.arange(g.width) // 4) % 2
        for row in (0, g.height - 1):
            frame[row] = self.pattern_levels[col_phase] + self.noise[row] * rng.standard_normal(g.width, dtype=np.float32)
        for row in (1, g.height - 2):
            frame[row] = self.meta_levels[col_phase] + self.noise[row] * rng.standard_normal(g.width, dtype=np.float32)

        np.rint(frame, out=frame)
        np.clip(frame, 0.0, self.adc_max, out=frame)
        return frame.astype(np.uint16), n.sum(axis=0).astype(np.int32), hits
