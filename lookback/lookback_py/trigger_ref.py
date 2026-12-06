"""Reference trigger engine, trigger logic and look-back capture logic.

Mirrors cpp/engine_core.h and cpp/lookback.h line by line (same order of operations, double precision).

Each statistic is a ratio x = sum(F[num]) / sum(F[den]) of two features over one sample of
frames_per_sample frames (a sample ends at frames where frame % m == m - 1). Features are the window
projections, then the plan's extra features (scan bins, template scores). Rules, per sample:

  * warm-up / relearn: Welford mean and variance of y = x^power over N samples, no baseline rule; after
    a trigger the first settle samples are skipped (the rest of a transient, or the ramp of a step);
  * cusum: z = (y - mu) / sigma, clipped to +-z_clip, feeds
        g+ = max(0, g+ + z - k+),  g- = max(0, g- - z - k-),
    which trigger when g > h (one direction can be switched off);
  * fast: |z| > fast_z on fast_consecutive samples in a row (strong, abrupt changes);
  * the baseline follows slow drift by EWMA (time constant ewma_frames), frozen while either
    g > freeze * h or |z| > update_gate_z;
  * the change-point estimate is the first frame after g was last zero (cusum) or the first frame of the
    run of large |z| (fast);
  * k and h are the plan's global values, unless the statistic sets a nominal change (relative to the
    baseline, or absolute): then, each time the baseline is (re)learned, k = half the change in sigmas
    and h gives its false-alarm budget (its own, or a share of the plan's false_alarm_frames) by
    Siegmund's approximation of the CUSUM run length. With power != 1 the change is mapped through the
    power, so k and h differ per direction; power 2/3 makes Poisson counts symmetric, which puts the
    false-alarm rate on the budget in both directions; power 0 means log x, the symmetric choice for a
    ratio of two windows;
  * level: the smoothed value (running mean, then EWMA over smooth_frames) crosses an absolute level;
    it re-arms once the smoothed value is back by more than the hysteresis;
  * drift: the smoothed value is further than `drift` from the reference (the mean of x over the last
    learning phase). Catches slow ramps, which the EWMA baseline follows.
cusum, fast and drift send the statistic back to learning.

Logic (TriggerLogic): every fire of a `solo` statistic is a trigger; a coincidence triggers when all its
members fired within its window; fires within a veto statistic's window after its fire are dropped; a
periodic trigger captures a fixed stretch at fixed intervals.

Captures: a trigger at frame t asks for raw frames [min(t - pre, onset - margin), t + post] (inclusive).
A trigger whose window starts at or before the end of the open capture (+1) extends that capture. With
holdoff_frames, triggers in that many frames after one that opened or extended a capture are recorded
but capture nothing more.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

WARMUP, RUN, RELEARN = 0, 1, 2
RULES = ("cusum", "fast", "level", "drift", "periodic", "coincidence")
F_CUSUM_UP, F_CUSUM_DN, F_FAST, F_LEVEL_ABOVE, F_LEVEL_BELOW, F_DRIFT, F_CHANGE_ABS, F_DRIFT_ABS = (
    1, 2, 4, 8, 16, 32, 64, 128)


@dataclass
class StatParams:
    name: str
    cls: str
    num: int
    den: int
    m: int
    flags: int
    alpha: float
    warmup_n: int
    relearn_n: int
    settle_n: int
    change: float = 0.0
    arl: float = 0.0
    power: float = 1.0
    level_above: float = 0.0
    level_below: float = 0.0
    hysteresis: float = 0.0
    drift: float = 0.0
    smooth_n: int = 1
    smooth_alpha: float = 1.0
    solo: bool = True

    @property
    def use_cusum(self) -> bool:
        return bool(self.flags & (F_CUSUM_UP | F_CUSUM_DN))

    @property
    def use_fast(self) -> bool:
        return bool(self.flags & F_FAST)


@dataclass
class StatState:
    mode: int = WARMUP
    count: int = 0
    skip: int = 0
    w_mean: float = 0.0
    w_m2: float = 0.0
    w_x: float = 0.0
    mu: float = 0.0
    var: float = 0.0
    ref: float = 0.0
    gp: float = 0.0
    gn: float = 0.0
    last_zero_p: int = 0
    last_zero_n: int = 0
    run_p: int = 0
    run_n: int = 0
    acc_num: float = 0.0
    acc_den: float = 0.0
    k_up: float = 0.0
    h_up: float = 0.0
    k_dn: float = 0.0
    h_dn: float = 0.0
    sm: float = 0.0
    sm_n: int = 0
    armed_above: bool = False
    armed_below: bool = False


def cusum_arl(k: float, h: float, delta: float) -> float:
    """Siegmund's approximation: one-sided CUSUM run length for a mean shift delta (unit-variance samples)."""
    b, d = h + 1.166, delta - k
    if abs(d) < 1e-12:
        return b * b
    return (math.exp(-2.0 * d * b) + 2.0 * d * b - 1.0) / (2.0 * d * d)


def cusum_h_for_arl(k: float, arl: float) -> float:
    """Threshold h giving an in-control run length of arl samples for reference k (bisection on b)."""
    if not (k > 1e-9) or not (arl > 1.0):
        return 1e300
    c = 2.0 * k * k * arl

    def f(b):
        return math.exp(2.0 * k * b) - 2.0 * k * b - 1.0 - c

    lo, hi = 0.0, 1.0
    while f(hi) < 0.0 and hi < 1e12:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return max(0.0, hi - 1.166)


def stat_params(plan: dict) -> list[StatParams]:
    c = plan["cusum"]
    budget = float(c.get("false_alarm_frames", 0.0))
    n_share = sum(1 for st in plan["statistics"]
                  if float(st.get("change", 0.0)) > 0 and float(st.get("fa_frames", 0.0)) <= 0)
    out = []
    for st in plan["statistics"]:
        m = int(st.get("frames_per_sample", 1))
        change = float(st.get("change", 0.0))
        direction = int(st.get("direction", 0))
        cusum = bool(st.get("cusum", True))
        flags = 0
        if cusum and direction >= 0:
            flags |= F_CUSUM_UP
        if cusum and direction <= 0:
            flags |= F_CUSUM_DN
        if st.get("fast", True):
            flags |= F_FAST
        if st.get("above") is not None:
            flags |= F_LEVEL_ABOVE
        if st.get("below") is not None:
            flags |= F_LEVEL_BELOW
        if float(st.get("drift", 0.0)) > 0:
            flags |= F_DRIFT
        if st.get("change_abs", False):
            flags |= F_CHANGE_ABS
        if st.get("drift_abs", False):
            flags |= F_DRIFT_ABS
        dirs = 2.0 if direction == 0 else 1.0
        fa = float(st.get("fa_frames", 0.0))
        smooth_n = max(1, int(float(st.get("smooth_frames", 512)) / m))
        out.append(StatParams(
            name=st["name"], cls=st["class"], num=int(st["num_index"]), den=int(st["den_index"]), m=m, flags=flags,
            alpha=min(1.0, m / float(st.get("ewma_frames", c["ewma_frames"]))),
            warmup_n=max(16, int(c["warmup_frames"]) // m),
            relearn_n=max(16, int(c["relearn_frames"]) // m),
            settle_n=-(-int(c["settle_frames"]) // m),
            change=change, arl=dirs * (fa if fa > 0 else n_share * budget) / m if change > 0 else 0.0,
            power=float(st.get("power", 1.0)),
            level_above=float(st["above"]) if st.get("above") is not None else 0.0,
            level_below=float(st["below"]) if st.get("below") is not None else 0.0,
            hysteresis=float(st.get("hysteresis", 0.0)), drift=float(st.get("drift", 0.0)),
            smooth_n=smooth_n, smooth_alpha=1.0 / smooth_n, solo=bool(st.get("solo", True))))
    return out


class CusumEngine:
    def __init__(self, plan: dict, trace: bool = False):
        c = plan["cusum"]
        self.params = stat_params(plan)
        # trace[i]: rows (frame, x, mu, sigma, z, g+, g-, mode) for every completed sample of statistic i
        self.trace = [[] for _ in self.params] if trace else None
        self.freeze = float(c["baseline_freeze_fraction"])
        # freeze_variance (default true, the offline prototype): freeze the variance with the mean while a
        # CUSUM is elevated. False keeps it updating; freezing it skips the samples of every excursion and
        # biases sigma low (about 6 %), which roughly doubles the false-alarm rate a budget is meant to set.
        self.freeze_var = bool(c.get("freeze_variance", True))
        self.gate = float(c["update_gate_z"])
        self.k = float(c["k"])
        self.h = float(c["h"])
        self.zclip = float(c["z_clip"])
        self.fast_z = float(c["fast_z"])
        self.fast_count = int(c["fast_consecutive"])
        self.min_den = float(c["min_denominator"])
        self.state = [StatState() for _ in self.params]
        self.tunings = []  # dicts: frame, statistic, k, h (up), k_down, h_down, mu, sigma, ref, delay_frames

    def _tune(self, i_stat: int, frame: int):
        p, s = self.params[i_stat], self.state[i_stat]
        sigma = math.sqrt(s.var if s.var > 1e-300 else 1e-300)
        delay = 0.0
        if p.change > 0:
            if p.flags & F_CHANGE_ABS:
                dp = dn = p.change
            elif p.power == 1.0:
                dp = dn = p.change * abs(s.mu)
            elif p.power == 0.0:
                dp = math.log(1.0 + p.change)
                dn = -math.log(1.0 - p.change) if p.change < 1.0 else 1e300
            else:
                down = 1.0 - p.change if 1.0 - p.change > 0.0 else 0.0
                dp = abs(s.mu) * (math.pow(1.0 + p.change, p.power) - 1.0)
                dn = abs(s.mu) * (1.0 - math.pow(down, p.power))
            s.k_up = 0.5 * dp / sigma
            s.h_up = cusum_h_for_arl(s.k_up, p.arl)
            if dn == dp:
                s.k_dn, s.h_dn = s.k_up, s.h_up
            else:
                s.k_dn = 0.5 * dn / sigma
                s.h_dn = cusum_h_for_arl(s.k_dn, p.arl)
            ku, hu = (s.k_up, s.h_up) if p.flags & F_CUSUM_UP else (s.k_dn, s.h_dn)
            delay = cusum_arl(ku, hu, 2.0 * ku) * p.m if hu < 1e299 else 1e300
        else:
            s.k_up = s.k_dn = self.k
            s.h_up = s.h_dn = self.h
        self.tunings.append({"frame": int(frame), "statistic": p.name, "k": s.k_up, "h": s.h_up,
                             "k_down": s.k_dn, "h_down": s.h_dn, "mu": s.mu, "sigma": sigma, "ref": s.ref,
                             "delay_frames": delay})

    @staticmethod
    def _fire(p: StatParams, s: StatState, frame: int, rule: str, direction: int, onset: int, z: float,
              sigma: float, x: float) -> dict:
        return {"frame": int(frame), "statistic": p.name, "class": p.cls, "rule": rule,
                "direction": int(direction), "onset_estimate": int(onset), "z": z,
                "g": s.gp if direction > 0 else s.gn, "baseline": s.mu, "sigma": sigma, "value": x,
                "k": s.k_up if direction > 0 else s.k_dn, "h": s.h_up if direction > 0 else s.h_dn}

    def process(self, frame: int, feat) -> list[dict]:
        """Feed one frame's features; return the fires of this frame (in statistic order)."""
        fires = []
        for i_stat, (p, s) in enumerate(zip(self.params, self.state)):
            s.acc_num += float(feat[p.num])
            s.acc_den += float(feat[p.den])
            if frame % p.m != p.m - 1:
                continue
            num, den = s.acc_num, s.acc_den
            s.acc_num = s.acc_den = 0.0
            if den < self.min_den * p.m:
                continue
            x = num / den
            if p.power == 1.0:
                y = x
            elif p.power == 0.0:
                y = math.log(x) if x > 0.0 else -700.0
            else:
                y = math.pow(x if x > 0.0 else 0.0, p.power)

            sm_ready = False
            leveled = False
            if p.flags & (F_LEVEL_ABOVE | F_LEVEL_BELOW | F_DRIFT):
                if s.sm_n < p.smooth_n:
                    s.sm_n += 1
                    s.sm += (x - s.sm) / s.sm_n
                else:
                    s.sm += p.smooth_alpha * (x - s.sm)
                sm_ready = s.sm_n >= p.smooth_n
                if sm_ready:
                    onset = frame - p.smooth_n * p.m + 1
                    if p.flags & F_LEVEL_ABOVE:
                        if s.armed_above:
                            if s.sm > p.level_above:
                                fires.append(self._fire(p, s, frame, "level", 1, onset, 0.0, 0.0, s.sm))
                                leveled = True
                                s.armed_above = False
                        elif s.sm < p.level_above - p.hysteresis:
                            s.armed_above = True
                    if not leveled and p.flags & F_LEVEL_BELOW:
                        if s.armed_below:
                            if s.sm < p.level_below:
                                fires.append(self._fire(p, s, frame, "level", -1, onset, 0.0, 0.0, s.sm))
                                s.armed_below = False
                        elif s.sm > p.level_below + p.hysteresis:
                            s.armed_below = True

            if self.trace is not None and s.mode != RUN:
                nan = float("nan")
                self.trace[i_stat].append((frame, x, nan, nan, nan, nan, nan, s.mode))
            if s.mode != RUN:
                if s.skip > 0:
                    s.skip -= 1
                    continue
                s.count += 1
                d = y - s.w_mean
                s.w_mean += d / s.count
                s.w_m2 += d * (y - s.w_mean)
                s.w_x += (x - s.w_x) / s.count
                if s.count >= (p.warmup_n if s.mode == WARMUP else p.relearn_n):
                    s.mu = s.w_mean
                    s.var = s.w_m2 / (s.count - 1)
                    s.ref = s.w_x
                    s.mode = RUN
                    s.gp = s.gn = 0.0
                    s.run_p = s.run_n = 0
                    s.last_zero_p = s.last_zero_n = frame
                    self._tune(i_stat, frame)
                continue

            sigma = math.sqrt(s.var if s.var > 1e-300 else 1e-300)
            z = (y - s.mu) / sigma
            zc = min(max(z, -self.zclip), self.zclip)
            if p.flags & F_CUSUM_UP:
                s.gp = max(0.0, s.gp + zc - s.k_up)
                if s.gp == 0.0:
                    s.last_zero_p = frame
            if p.flags & F_CUSUM_DN:
                s.gn = max(0.0, s.gn - zc - s.k_dn)
                if s.gn == 0.0:
                    s.last_zero_n = frame
            s.run_p = s.run_p + 1 if z > self.fast_z else 0
            s.run_n = s.run_n + 1 if z < -self.fast_z else 0
            if self.trace is not None:
                self.trace[i_stat].append((frame, x, s.mu, sigma, z, s.gp, s.gn, RUN))

            fired = None
            value = x
            if p.flags & F_FAST and (s.run_p >= self.fast_count or s.run_n >= self.fast_count):
                direction = 1 if s.run_p >= self.fast_count else -1
                fired = ("fast", direction, frame - (self.fast_count * p.m) + 1)
            elif s.gp > s.h_up or s.gn > s.h_dn:
                direction = 1 if s.gp > s.h_up else -1
                fired = ("cusum", direction, (s.last_zero_p if direction > 0 else s.last_zero_n) + 1)
            elif p.flags & F_DRIFT and sm_ready:
                limit = p.drift if p.flags & F_DRIFT_ABS else p.drift * abs(s.ref)
                if abs(s.sm - s.ref) > limit:
                    fired = ("drift", 1 if s.sm > s.ref else -1, frame - p.smooth_n * p.m + 1)
                    value = s.sm
            if fired is not None:
                rule, direction, onset = fired
                fires.append(self._fire(p, s, frame, rule, direction, onset, z, sigma, value))
                s.mode = RELEARN
                s.count = 0
                s.skip = p.settle_n
                s.w_mean = s.w_m2 = s.w_x = 0.0
                s.gp = s.gn = 0.0
                s.run_p = s.run_n = 0
                continue

            if abs(z) < self.gate:
                quiet = s.gp < self.freeze * s.h_up and s.gn < self.freeze * s.h_dn
                d = y - s.mu
                if quiet:
                    s.mu += p.alpha * d
                if quiet or not self.freeze_var:
                    s.var = (1.0 - p.alpha) * (s.var + p.alpha * d * d)
        return fires


class TriggerLogic:
    """Which fires become triggers: solo statistics, coincidences, vetoes and the periodic trigger."""

    def __init__(self, plan: dict):
        logic = plan.get("logic", {})
        self.solo = {st["name"]: bool(st.get("solo", True)) for st in plan["statistics"]}
        self.coincidences = [{"name": c["name"], "within": int(c["within_frames"]),
                              "members": [(m["statistic"], int(m.get("direction", 0))) for m in c["members"]]}
                             for c in logic.get("coincidences", [])]
        self.seen = [[None] * len(c["members"]) for c in self.coincidences]
        self.vetoes = [(v["statistic"], int(v["frames"])) for v in logic.get("vetoes", [])]
        per = logic.get("periodic") or {}
        self.periodic_every = int(per.get("every_frames", 0))
        self.periodic_frames = int(per.get("frames", 0))
        self.veto_until = -1
        self.signals = []  # every fire with its disposition

    def on_frame(self, frame: int) -> list[dict]:
        if self.periodic_every > 0 and frame > 0 and frame % self.periodic_every == 0:
            return [{"frame": int(frame), "statistic": "periodic", "class": "periodic", "rule": "periodic",
                     "direction": 0, "onset_estimate": int(frame), "z": 0.0, "g": 0.0, "baseline": 0.0,
                     "sigma": 0.0, "value": 0.0, "k": 0.0, "h": 0.0, "pre": 0, "post": self.periodic_frames - 1}]
        return []

    def on_fire(self, e: dict) -> list[dict]:
        out = []
        name = e["statistic"]
        if any(v[0] == name for v in self.vetoes):
            for v in self.vetoes:
                if v[0] == name:
                    self.veto_until = max(self.veto_until, e["frame"] + v[1])
            self.signals.append({**e, "disposition": "veto"})
            return out
        if e["frame"] <= self.veto_until:
            self.signals.append({**e, "disposition": "vetoed"})
            return out
        result = "quiet"
        if self.solo[name]:
            out.append(dict(e))
            result = "trigger"
        for c, seen in zip(self.coincidences, self.seen):
            member = False
            for j, (stat, direction) in enumerate(c["members"]):
                if stat == name and direction in (0, e["direction"]):
                    seen[j] = (e["frame"], e["onset_estimate"])
                    member = True
            if not member:
                continue
            if result == "quiet":
                result = "member"
            if not all(s is not None and e["frame"] - s[0] <= c["within"] for s in seen):
                continue
            onset = min([e["onset_estimate"]] + [s[1] for s in seen if s is not None])
            out.append({**e, "rule": "coincidence", "coincidence": c["name"], "onset_estimate": int(onset)})
            for j in range(len(seen)):
                seen[j] = None
            result = "trigger"
        self.signals.append({**e, "disposition": result})
        return out


@dataclass
class Capture:
    index: int
    start: int
    end: int
    triggers: list = field(default_factory=list)


class CaptureLogic:
    """Window bookkeeping. oldest_available models the ring limit (0 = unlimited)."""

    def __init__(self, plan: dict):
        c = plan["capture"]
        self.pre = int(c["pre_frames"])
        self.post = int(c["post_frames"])
        self.margin = int(c["onset_margin_frames"])
        self.holdoff = int(c.get("holdoff_frames", 0))
        self.last_accepted = -1
        self.open: Capture | None = None
        self.closed: list[Capture] = []
        self.count = 0

    def window(self, trig: dict, oldest_available: int = 0) -> tuple[int, int]:
        t = trig["frame"]
        if "pre" in trig:  # a fixed window (the periodic trigger)
            return max(t - trig["pre"], oldest_available, 0), t + trig["post"]
        start = max(min(t - self.pre, trig["onset_estimate"] - self.margin), oldest_available, 0)
        return start, t + self.post

    def on_trigger(self, trig: dict, oldest_available: int = 0):
        fixed = "pre" in trig
        if self.holdoff > 0 and not fixed and self.last_accepted >= 0 and trig["frame"] <= self.last_accepted + self.holdoff:
            trig["held"] = True  # recorded, but it neither extends the capture nor opens another
            return
        if not fixed:
            self.last_accepted = trig["frame"]
        start, end = self.window(trig, oldest_available)
        if self.open is not None and start <= self.open.end + 1:
            self.open.end = max(self.open.end, end)
            self.open.triggers.append(trig)
            return
        if self.open is not None:
            self.closed.append(self.open)
        self.open = Capture(self.count, start, end, [trig])
        self.count += 1

    def on_frame_done(self, frame: int):
        if self.open is not None and frame >= self.open.end:
            self.closed.append(self.open)
            self.open = None

    def finish(self):
        if self.open is not None:
            self.closed.append(self.open)
            self.open = None
        return self.closed


def run_trigger(plan: dict, feat, engine: CusumEngine | None = None,
                logic: TriggerLogic | None = None) -> tuple[list[dict], list[Capture]]:
    """Run engine + trigger logic + capture logic over a [frames, features] array."""
    engine = engine or CusumEngine(plan)
    logic = logic or TriggerLogic(plan)
    captures = CaptureLogic(plan)
    triggers = []
    for f in range(feat.shape[0]):
        new = logic.on_frame(f)
        for e in engine.process(f, feat[f]):
            new += logic.on_fire(e)
        for t in new:
            triggers.append(t)
            captures.on_trigger(t)
        captures.on_frame_done(f)
    return triggers, captures.finish()
