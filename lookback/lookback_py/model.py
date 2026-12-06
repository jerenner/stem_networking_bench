"""Configuration, detector geometry, spectrum model and scenario timeline.

The spectrum model turns a specimen *state* (thickness, edge scale factors,
white-line parameters) into the expected probability of an electron landing in
each stitched spectral column. It reuses the project's LMTO DFT-GOS spectral
library (``simulation/spectral_libraries/lmto_gosh_200keV.h5``):

    loss(E) = [ (1 - P_core) delta(E) + sum_k p_k D_k(E) ]       (at most one core event)
              (x) sum_n Poisson(n; t/lambda) L^{*n}(E)             (plural low loss)
              (x) Gaussian zero-loss peak

Edge probabilities scale linearly with thickness. Mn and Ti L2,3 edges get
phenomenological Lorentzian white lines so that valence-like changes have sharp
features; these are not FEFF ELNES calculations.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ELECTRON_CHARGE_C = 1.602176634e-19


def load_config(path: str | Path) -> dict:
    path = Path(path)
    cfg = json.loads(path.read_text())
    cfg["_path"] = str(path.resolve())
    return cfg


def resolve_path(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Geometry:
    height: int
    width: int
    half_rows: int
    reference_rows_per_half: int
    blr_row_offset: int
    blr_rows_per_half: int
    zlp_width: int
    zlp_lanes: int
    zlp_lane_width: int
    zlp_group_columns: int
    core_group_columns: int

    @classmethod
    def from_cfg(cls, cfg: dict) -> "Geometry":
        g = cfg["geometry"]
        return cls(**{k: int(g[k]) for k in cls.__dataclass_fields__})

    @property
    def imaging_top(self) -> tuple[int, int]:
        return self.reference_rows_per_half, self.half_rows

    @property
    def imaging_bottom(self) -> tuple[int, int]:
        return self.half_rows, self.height - self.reference_rows_per_half

    @property
    def imaging_rows(self) -> np.ndarray:
        a, b = self.imaging_top
        c, d = self.imaging_bottom
        return np.concatenate([np.arange(a, b), np.arange(c, d)])

    @property
    def blr_top(self) -> tuple[int, int]:
        start = self.blr_row_offset
        return start, start + self.blr_rows_per_half

    @property
    def blr_bottom(self) -> tuple[int, int]:
        end = self.height - self.blr_row_offset
        return end - self.blr_rows_per_half, end

    @property
    def stitched_columns(self) -> int:
        return self.zlp_lane_width + (self.width - self.zlp_width)

    @property
    def zlp_groups(self) -> int:
        return self.zlp_width // self.zlp_group_columns

    @property
    def groups_per_half(self) -> int:
        return self.zlp_groups + (self.width - self.zlp_width) // self.core_group_columns

    def blr_group_of_column(self) -> np.ndarray:
        c = np.arange(self.width)
        return np.where(c < self.zlp_width, c // self.zlp_group_columns,
                        self.zlp_groups + (c - self.zlp_width) // self.core_group_columns)

    def raw_column_of_stitched(self) -> list[np.ndarray]:
        """For every stitched column, the raw columns that are summed into it."""
        out = []
        for s in range(self.stitched_columns):
            if s < self.zlp_lane_width:
                out.append(np.array([s + lane * self.zlp_lane_width
                                     for lane in range(self.zlp_lanes)]))
            else:
                out.append(np.array([s + self.zlp_width - self.zlp_lane_width]))
        return out

    def stitched_to_raw_expected(self, stitched: np.ndarray) -> np.ndarray:
        """Spread expected stitched counts onto raw columns.

        Each ZLP lane integrates one quarter of the core integration time, so a
        low-loss electron lands in exactly one lane and every lane sees 1/4 of
        the low-loss dose. Core columns map one to one.
        """
        stitched = np.asarray(stitched)
        raw = np.zeros(stitched.shape[:-1] + (self.width,), dtype=np.float64)
        lw = self.zlp_lane_width
        for lane in range(self.zlp_lanes):
            raw[..., lane * lw:(lane + 1) * lw] = stitched[..., :lw] / self.zlp_lanes
        raw[..., self.zlp_width:] = stitched[..., lw:]
        return raw


# ---------------------------------------------------------------------------
# Spectrum model
# ---------------------------------------------------------------------------
def _fft_convolve_origin(a: np.ndarray, b: np.ndarray, j0: int, nfft: int) -> np.ndarray:
    """Convolve two distributions sampled on the same grid with origin index j0."""
    n = a.shape[0]
    full = np.fft.irfft(np.fft.rfft(a, nfft) * np.fft.rfft(b, nfft), nfft)
    out = full[j0:j0 + n]
    out[np.abs(out) < 1e-300] = 0.0
    return out


class SpectrumModel:
    def __init__(self, cfg: dict):
        sp = cfg["specimen"]
        spec = cfg["spectrometer"]
        e0, e1, de = sp["fine_grid_eV"]
        self.de = float(de)
        self.n = int(round((e1 - e0) / de)) + 1
        self.E = e0 + np.arange(self.n) * self.de
        self.j0 = int(round(-e0 / de))
        self.nfft = 1 << int(math.ceil(math.log2(2 * self.n)))
        self.max_order = int(sp["max_plural_order"])
        self.m_lib = float(sp["library_thickness_over_lambda"])
        self.base_white_lines = {k: dict(v) for k, v in sp.get("white_lines", {}).items()}

        lib = resolve_path(sp["library"])
        self.edge_names: list[str] = []
        self.edge_prob0: dict[str, float] = {}
        self.edge_onset: dict[str, float] = {}
        self._edge_lib: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        with h5py.File(lib, "r") as f:
            ll_e = f["low_loss/energy_loss_eV"][()]
            ll_p = f["low_loss/probability_density_per_eV"][()]
            order = json.loads(f.attrs["core_loss_order_json"])
            for name in order:
                g = f[f"core_loss/{name}"]
                self.edge_names.append(name)
                self.edge_prob0[name] = float(g.attrs["integrated_probability"])
                self.edge_onset[name] = float(g.attrs["onset_energy_eV"])
                self._edge_lib[name] = (g["energy_loss_eV"][()], g["probability_density_per_eV"][()])
        self.lowloss_shape = self._grid_shape(ll_e, ll_p, 0.0)

        sigma = float(spec["zlp_sigma_eV"])
        g = np.zeros(self.n)
        half = int(math.ceil(6 * sigma / self.de))
        idx = np.arange(-half, half + 1)
        g[self.j0 + idx] = np.exp(-0.5 * (idx * self.de / sigma) ** 2)
        self.zlp_kernel = g / g.sum()

        self.dispersion = float(spec["dispersion_eV_per_column"])
        self.zlp_column = float(spec["zlp_stitched_column"])
        self.ncols = int(spec["stitched_columns"])
        col_edges = np.arange(self.ncols + 1) - 0.5
        self.column_edges_eV = (col_edges - self.zlp_column) * self.dispersion
        self.column_centers_eV = (np.arange(self.ncols) - self.zlp_column) * self.dispersion
        self._cache: dict[str, np.ndarray] = {}

    # -- helpers -----------------------------------------------------------
    def _grid_shape(self, e_lib, p_lib, shift_eV: float) -> np.ndarray:
        shape = np.interp(self.E - shift_eV, e_lib, p_lib, left=0.0, right=0.0) * self.de
        total = shape.sum()
        return shape / total if total > 0 else shape

    def _lorentz(self, center: float, gamma: float, lo: float) -> np.ndarray:
        hw = 0.5 * gamma
        prof = hw / math.pi / ((self.E - center) ** 2 + hw ** 2)
        prof[self.E < lo] = 0.0
        return prof / prof.sum()

    def edge_shape(self, name: str, white_lines: dict) -> np.ndarray:
        base = self.base_white_lines.get(name)
        wl = white_lines.get(name)
        shift = 0.0
        if base is not None and wl is not None:
            shift = float(wl["L3_eV"]) - float(base["L3_eV"])
        e_lib, p_lib = self._edge_lib[name]
        cont = self._grid_shape(e_lib, p_lib, shift)
        if wl is None:
            return cont
        frac = float(wl["fraction"])
        r = float(wl["L3_over_L2"])
        lo = self.edge_onset[name] + shift - 8.0
        lines = (r / (1 + r)) * self._lorentz(float(wl["L3_eV"]), float(wl["gamma_L3_eV"]), lo) \
            + (1 / (1 + r)) * self._lorentz(float(wl["L2_eV"]), float(wl["gamma_L2_eV"]), lo)
        return (1.0 - frac) * cont + frac * lines

    # -- public ------------------------------------------------------------
    def loss_distribution(self, state: dict) -> np.ndarray:
        """Probability per fine-grid bin (sums to ~1) for a specimen state."""
        key = json.dumps(state, sort_keys=True)
        if key in self._cache:
            return self._cache[key]
        m = float(state["m"])
        scales = state.get("scales", {})
        white = state.get("white_lines", self.base_white_lines)

        core = np.zeros(self.n)
        p_total = 0.0
        for name in self.edge_names:
            p = self.edge_prob0[name] * (m / self.m_lib) * float(scales.get(name, 1.0))
            core += p * self.edge_shape(name, white)
            p_total += p
        core[self.j0] += 1.0 - p_total

        plural = np.zeros(self.n)
        plural[self.j0] = math.exp(-m)
        term = np.zeros(self.n)
        term[self.j0] = 1.0
        for order in range(1, self.max_order + 1):
            term = _fft_convolve_origin(term, self.lowloss_shape, self.j0, self.nfft)
            plural += math.exp(-m) * m ** order / math.factorial(order) * term

        total = _fft_convolve_origin(core, plural, self.j0, self.nfft)
        total = _fft_convolve_origin(total, self.zlp_kernel, self.j0, self.nfft)
        total = np.clip(total, 0.0, None)
        self._cache[key] = total
        return total

    def column_probabilities(self, state: dict, offset_eV: float = 0.0) -> np.ndarray:
        """Expected fraction of incident electrons per stitched column."""
        dist = self.loss_distribution(state)
        cdf = np.concatenate([[0.0], np.cumsum(dist)])
        bin_edges = np.concatenate([[self.E[0] - 0.5 * self.de], self.E + 0.5 * self.de])
        at = np.interp(self.column_edges_eV - offset_eV, bin_edges, cdf)
        return np.diff(at)


# ---------------------------------------------------------------------------
# Scenario: per-frame specimen state, energy offset and beam current
# ---------------------------------------------------------------------------
class Scenario:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.frames = int(cfg["frames"])
        sp = cfg["specimen"]
        self.base_state = {
            "m": float(sp["thickness_over_lambda"]),
            "scales": {},
            "white_lines": {k: dict(v) for k, v in sp.get("white_lines", {}).items()},
        }
        self.events = [dict(e) for e in cfg.get("events", [])]
        for e in self.events:
            e.setdefault("duration_frames", None)

        # Per-frame energy offset: slow drift plus permanent jumps.
        f = np.arange(self.frames)
        drift = float(cfg["spectrometer"].get("zlp_drift_eV_over_run", 0.0))
        self.offset_eV = drift * f / max(self.frames - 1, 1)
        for e in self.events:
            if e["type"] == "energy_jump":
                self.offset_eV = self.offset_eV + np.where(f >= e["onset_frame"], e["delta_eV"], 0.0)

        # Per-frame beam-current factor: slow sinusoidal drift and white noise.
        beam = cfg["beam"]
        rng = np.random.default_rng([int(cfg["seed"]), 999_001])
        self.current_factor = (1.0
                               + float(beam["current_drift_fraction"]) * np.sin(2 * np.pi * f / self.frames)
                               + float(beam["current_white_rms_fraction"]) * rng.standard_normal(self.frames))

        # Unique specimen states and the per-frame state index.
        self.states: list[dict] = []
        keys: dict[str, int] = {}
        self.state_index = np.zeros(self.frames, dtype=np.int32)
        for frame in range(self.frames):
            st = self.state_at(frame)
            key = json.dumps(st, sort_keys=True)
            if key not in keys:
                keys[key] = len(self.states)
                self.states.append(st)
            self.state_index[frame] = keys[key]

        period_s = float(cfg["timing"]["frame_period_us"]) * 1e-6
        self.electrons_per_frame = float(beam["current_pA"]) * 1e-12 / ELECTRON_CHARGE_C * period_s

    def state_at(self, frame: int) -> dict:
        st = json.loads(json.dumps(self.base_state))
        for e in self.events:
            onset = int(e["onset_frame"])
            if frame < onset:
                continue
            kind = e["type"]
            if kind == "thickness_step":
                ramp = max(int(e.get("ramp_frames", 1)), 1)
                frac = min((frame - onset + 1) / ramp, 1.0)
                st["m"] = round(st["m"] + frac * (float(e["thickness_over_lambda"]) - st["m"]), 6)
            elif kind == "transient":
                if frame < onset + int(e["duration_frames"]):
                    st["m"] = float(e["thickness_over_lambda"])
            elif kind == "edge_scale":
                st["scales"][e["edge"]] = float(e["scale"])
            elif kind == "white_line_change":
                wl = st["white_lines"][e["edge"]]
                for key in ("L3_eV", "L2_eV", "L3_over_L2"):
                    if key in e:
                        wl[key] = float(e[key])
        return st

    def truth_events(self) -> list[dict]:
        out = []
        for e in self.events:
            end = None
            if e["type"] == "transient":
                end = int(e["onset_frame"]) + int(e["duration_frames"])
            out.append({"id": e["id"], "type": e["type"], "onset_frame": int(e["onset_frame"]),
                        "end_frame": end, "class": e.get("class", "physics"),
                        "story": e.get("story", "")})
        return out
