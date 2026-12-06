// Trigger engine core: one statistic, one sample at a time.
//
// The same code runs on the host (lookback.h: Engine) and in a CUDA kernel (kernels.cu:
// engine_kernel, one thread per statistic), so both fire on the same frames. It is mirrored line by
// line by lookback_py/trigger_ref.py (double precision, same order of operations).
//
// A statistic is x = sum(feature[num]) / sum(feature[den]) over a sample of m frames. Rules:
//   cusum  two-sided (or one-sided) CUSUM of z = (y - mu) / sigma, y = x^power (power 0: log x), against a learned
//          baseline that follows slow drift (EWMA). With a nominal change, k and h are tuned per
//          direction each time the baseline is (re)learned: k = half the change in sigmas, h from a
//          false-alarm budget (Siegmund).
//   fast   |z| > fast_z on fast_consecutive samples in a row.
//   level  the smoothed value (EWMA of x over smooth_n samples) crosses an absolute level; re-arms once
//          it is back by more than the hysteresis.
//   drift  the smoothed value is further than `drift` from the reference learned with the baseline
//          (the mean of x over the learning samples). Catches slow ramps the EWMA baseline follows.
// cusum, fast and drift send the statistic back to learning; level does not use the baseline.
#pragma once

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define LB_HD __host__ __device__
#else
#define LB_HD
#endif

namespace lookback {

enum Mode { WARMUP = 0, RUN = 1, RELEARN = 2 };

enum Rule { RULE_CUSUM = 0, RULE_FAST = 1, RULE_LEVEL = 2, RULE_DRIFT = 3, RULE_PERIODIC = 4, RULE_COINCIDENCE = 5 };

enum StatFlag {
    F_CUSUM_UP = 1,
    F_CUSUM_DN = 2,
    F_FAST = 4,
    F_LEVEL_ABOVE = 8,
    F_LEVEL_BELOW = 16,
    F_DRIFT = 32,
    F_CHANGE_ABS = 64,  // `change` is in the statistic's own units instead of relative to the baseline
    F_DRIFT_ABS = 128,  // the same for `drift`
};

enum EventKind { EV_LEVEL = 0, EV_FIRE = 1, EV_TUNE = 2 };  // order of the events of one sample

struct EngineConsts {
    double freeze = 0, gate = 0, k = 0, h = 0, zclip = 0, fast_z = 0, min_den = 0;
    int fast_count = 0, freeze_var = 1;
};

struct StatParams {
    int num = 0, den = 0, m = 1, flags = 0;
    int warmup_n = 0, relearn_n = 0, settle_n = 0, smooth_n = 1;
    double alpha = 0;         // baseline EWMA weight per sample
    double change = 0;        // nominal change the CUSUM is tuned to (0: the plan's global k and h)
    double arl = 0;           // in-control run length per direction, in samples
    double power = 1;         // y = x^power (2/3 makes Poisson counts symmetric); 0: y = log x (for ratios)
    double level_above = 0, level_below = 0, hysteresis = 0;
    double drift = 0;
    double smooth_alpha = 1;  // EWMA weight of the smoothed value (1 / smooth_n)
};

struct StatState {
    int mode = WARMUP, count = 0, skip = 0, run_p = 0, run_n = 0, sm_n = 0, armed_above = 0, armed_below = 0;
    double w_mean = 0, w_m2 = 0, w_x = 0, mu = 0, var = 0, ref = 0, gp = 0, gn = 0;
    int64_t last_zero_p = 0, last_zero_n = 0;
    double acc_num = 0, acc_den = 0;
    double k_up = 0, h_up = 0, k_dn = 0, h_dn = 0;
    double sm = 0;
};

// One fire or one tuning. For EV_TUNE: baseline = mu, value = expected delay in frames at the nominal
// change, k/h = upward, k2/h2 = downward.
struct Event {
    int64_t frame = 0, onset = 0;
    int32_t stat = 0, kind = 0, rule = 0, direction = 0;
    double z = 0, g = 0, baseline = 0, sigma = 0, value = 0, k = 0, h = 0, k2 = 0, h2 = 0, ref = 0;
};

// Siegmund's approximation for a one-sided CUSUM on unit-variance Gaussian samples with reference k
// and threshold h: average run length for a mean shift delta (0 = in control), with b = h + 1.166:
//   ARL = (exp(-2 D b) + 2 D b - 1) / (2 D^2),  D = delta - k.
LB_HD inline double cusum_arl(double k, double h, double delta) {
    const double b = h + 1.166, d = delta - k;
    if (fabs(d) < 1e-12) return b * b;
    return (exp(-2.0 * d * b) + 2.0 * d * b - 1.0) / (2.0 * d * d);
}

// Threshold h that gives an in-control run length of arl samples for reference k (bisection on b).
LB_HD inline double cusum_h_for_arl(double k, double arl) {
    if (!(k > 1e-9) || !(arl > 1.0)) return 1e300;
    const double c = 2.0 * k * k * arl;
    double lo = 0.0, hi = 1.0;
    while (exp(2.0 * k * hi) - 2.0 * k * hi - 1.0 - c < 0.0 && hi < 1e12) hi *= 2.0;
    for (int i = 0; i < 200; ++i) {
        const double mid = 0.5 * (lo + hi);
        if (exp(2.0 * k * mid) - 2.0 * k * mid - 1.0 - c < 0.0) lo = mid;
        else hi = mid;
    }
    const double h = hi - 1.166;
    return h > 0.0 ? h : 0.0;
}

// Called when a statistic (re)enters RUN with a fresh baseline: the plan's global k and h, or, with a
// nominal change, k = half the change in sigmas per direction and h from the false-alarm budget.
LB_HD inline void stat_tune(const EngineConsts& c, const StatParams& p, StatState& s, int stat, int64_t frame,
                            Event* e) {
    const double sigma = sqrt(s.var > 1e-300 ? s.var : 1e-300);
    double delay = 0.0;
    if (p.change > 0) {
        double dp, dn;
        if (p.flags & F_CHANGE_ABS) {
            dp = dn = p.change;
        } else if (p.power == 1.0) {
            dp = dn = p.change * fabs(s.mu);
        } else if (p.power == 0.0) {
            dp = log(1.0 + p.change);
            dn = p.change < 1.0 ? -log(1.0 - p.change) : 1e300;
        } else {
            const double down = 1.0 - p.change > 0.0 ? 1.0 - p.change : 0.0;
            dp = fabs(s.mu) * (pow(1.0 + p.change, p.power) - 1.0);
            dn = fabs(s.mu) * (1.0 - pow(down, p.power));
        }
        s.k_up = 0.5 * dp / sigma;
        s.h_up = cusum_h_for_arl(s.k_up, p.arl);
        if (dn == dp) {
            s.k_dn = s.k_up;
            s.h_dn = s.h_up;
        } else {
            s.k_dn = 0.5 * dn / sigma;
            s.h_dn = cusum_h_for_arl(s.k_dn, p.arl);
        }
        const double ku = (p.flags & F_CUSUM_UP) ? s.k_up : s.k_dn, hu = (p.flags & F_CUSUM_UP) ? s.h_up : s.h_dn;
        delay = hu < 1e299 ? cusum_arl(ku, hu, 2.0 * ku) * p.m : 1e300;
    } else {
        s.k_up = s.k_dn = c.k;
        s.h_up = s.h_dn = c.h;
    }
    e->frame = frame;
    e->onset = frame;
    e->stat = stat;
    e->kind = EV_TUNE;
    e->rule = 0;
    e->direction = 0;
    e->z = 0.0;
    e->g = 0.0;
    e->baseline = s.mu;
    e->sigma = sigma;
    e->value = delay;
    e->k = s.k_up;
    e->h = s.h_up;
    e->k2 = s.k_dn;
    e->h2 = s.h_dn;
    e->ref = s.ref;
}

LB_HD inline void stat_fire(const StatState& s, int stat, int64_t frame, int kind, int rule, int direction,
                            int64_t onset, double z, double sigma, double x, Event* e) {
    e->frame = frame;
    e->onset = onset;
    e->stat = stat;
    e->kind = kind;
    e->rule = rule;
    e->direction = direction;
    e->z = z;
    e->g = direction > 0 ? s.gp : s.gn;
    e->baseline = s.mu;
    e->sigma = sigma;
    e->value = x;
    e->k = direction > 0 ? s.k_up : s.k_dn;
    e->h = direction > 0 ? s.h_up : s.h_dn;
    e->k2 = 0.0;
    e->h2 = 0.0;
    e->ref = s.ref;
}

// Feed one frame's numerator and denominator features of statistic `stat`. Writes at most 2 events
// (a level fire, then a baseline-rule fire or a tuning) to out and returns how many.
LB_HD inline int stat_step(const EngineConsts& c, const StatParams& p, StatState& s, int stat, int64_t frame,
                           double fnum, double fden, Event* out) {
    s.acc_num += fnum;
    s.acc_den += fden;
    if (frame % p.m != p.m - 1) return 0;
    const double num = s.acc_num, den = s.acc_den;
    s.acc_num = s.acc_den = 0.0;
    if (den < c.min_den * p.m) return 0;
    const double x = num / den;
    const double y = p.power == 1.0 ? x : (p.power == 0.0 ? (x > 0.0 ? log(x) : -700.0) : pow(x > 0.0 ? x : 0.0, p.power));
    int n = 0;

    // Smoothed value for the level and drift rules: running mean, then EWMA.
    bool sm_ready = false;
    if (p.flags & (F_LEVEL_ABOVE | F_LEVEL_BELOW | F_DRIFT)) {
        if (s.sm_n < p.smooth_n) {
            s.sm_n += 1;
            s.sm += (x - s.sm) / s.sm_n;
        } else {
            s.sm += p.smooth_alpha * (x - s.sm);
        }
        sm_ready = s.sm_n >= p.smooth_n;
        if (sm_ready) {
            const int64_t onset = frame - int64_t(p.smooth_n) * p.m + 1;
            if (p.flags & F_LEVEL_ABOVE) {
                if (s.armed_above) {
                    if (s.sm > p.level_above) {
                        stat_fire(s, stat, frame, EV_LEVEL, RULE_LEVEL, 1, onset, 0.0, 0.0, s.sm, &out[n++]);
                        s.armed_above = 0;
                    }
                } else if (s.sm < p.level_above - p.hysteresis) {
                    s.armed_above = 1;
                }
            }
            if (n == 0 && (p.flags & F_LEVEL_BELOW)) {
                if (s.armed_below) {
                    if (s.sm < p.level_below) {
                        stat_fire(s, stat, frame, EV_LEVEL, RULE_LEVEL, -1, onset, 0.0, 0.0, s.sm, &out[n++]);
                        s.armed_below = 0;
                    }
                } else if (s.sm > p.level_below + p.hysteresis) {
                    s.armed_below = 1;
                }
            }
        }
    }

    if (s.mode != RUN) {
        if (s.skip > 0) {
            s.skip -= 1;
            return n;
        }
        s.count += 1;
        const double d = y - s.w_mean;
        s.w_mean += d / s.count;
        s.w_m2 += d * (y - s.w_mean);
        s.w_x += (x - s.w_x) / s.count;
        if (s.count >= (s.mode == WARMUP ? p.warmup_n : p.relearn_n)) {
            s.mu = s.w_mean;
            s.var = s.w_m2 / (s.count - 1);
            s.ref = s.w_x;
            s.mode = RUN;
            s.gp = s.gn = 0.0;
            s.run_p = s.run_n = 0;
            s.last_zero_p = s.last_zero_n = frame;
            stat_tune(c, p, s, stat, frame, &out[n++]);
        }
        return n;
    }

    const double sigma = sqrt(s.var > 1e-300 ? s.var : 1e-300);
    const double z = (y - s.mu) / sigma;
    const double zlo = z < -c.zclip ? -c.zclip : z;  // std::min(std::max(z, -clip), clip)
    const double zc = c.zclip < zlo ? c.zclip : zlo;
    if (p.flags & F_CUSUM_UP) {
        const double g = s.gp + zc - s.k_up;
        s.gp = g > 0.0 ? g : 0.0;
        if (s.gp == 0.0) s.last_zero_p = frame;
    }
    if (p.flags & F_CUSUM_DN) {
        const double g = s.gn - zc - s.k_dn;
        s.gn = g > 0.0 ? g : 0.0;
        if (s.gn == 0.0) s.last_zero_n = frame;
    }
    s.run_p = z > c.fast_z ? s.run_p + 1 : 0;
    s.run_n = z < -c.fast_z ? s.run_n + 1 : 0;

    int rule = -1, direction = 0;
    int64_t onset = 0;
    double value = x;
    if ((p.flags & F_FAST) && (s.run_p >= c.fast_count || s.run_n >= c.fast_count)) {
        rule = RULE_FAST;
        direction = s.run_p >= c.fast_count ? 1 : -1;
        onset = frame - int64_t(c.fast_count) * p.m + 1;
    } else if (s.gp > s.h_up || s.gn > s.h_dn) {
        rule = RULE_CUSUM;
        direction = s.gp > s.h_up ? 1 : -1;
        onset = (direction > 0 ? s.last_zero_p : s.last_zero_n) + 1;
    } else if ((p.flags & F_DRIFT) && sm_ready) {
        const double limit = (p.flags & F_DRIFT_ABS) ? p.drift : p.drift * fabs(s.ref);
        if (fabs(s.sm - s.ref) > limit) {
            rule = RULE_DRIFT;
            direction = s.sm > s.ref ? 1 : -1;
            onset = frame - int64_t(p.smooth_n) * p.m + 1;
            value = s.sm;
        }
    }
    if (rule >= 0) {
        stat_fire(s, stat, frame, EV_FIRE, rule, direction, onset, z, sigma, value, &out[n++]);
        s.mode = RELEARN;
        s.count = 0;
        s.skip = p.settle_n;
        s.w_mean = s.w_m2 = s.w_x = 0.0;
        s.gp = s.gn = 0.0;
        s.run_p = s.run_n = 0;
        return n;
    }
    if (fabs(z) < c.gate) {
        const bool quiet = s.gp < c.freeze * s.h_up && s.gn < c.freeze * s.h_dn;
        const double d = y - s.mu;
        if (quiet) s.mu += p.alpha * d;
        if (quiet || !c.freeze_var) s.var = (1.0 - p.alpha) * (s.var + p.alpha * d * d);
    }
    return n;
}

}  // namespace lookback
