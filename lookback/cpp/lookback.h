// Look-back recorder: plan, trigger engine, trigger logic and capture-window logic (host side).
//
// The trigger engine (engine_core.h) is mirrored line by line by lookback_py/trigger_ref.py (double
// precision, same order of operations), so with identical features it fires on exactly the same frames.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine_core.h"

namespace lookback {

struct Projection {
    std::string name;
    double lo = 0, hi = 0;
    bool energy = false;
    bool align = true;
};

// Features beyond the projections, computed from the stitched spectrum by a second kernel. Feature
// indices: the projections first, then these in plan order.
//   bin       flat window [lo, hi] eV with fractional column weights, aligned to the ZLP (scan bins)
//   template  sum of spectrum * weights, weights = row `row` of templates.f32 [rows][columns],
//             interpolated linearly at the ZLP-aligned column position
struct Feature {
    std::string name;
    int type = 0;  // 0 bin, 1 template
    double lo = 0, hi = 0;
    int row = 0;
};

struct Statistic {
    std::string name, cls;
    int num = 0, den = 0, m = 1;
    bool cusum = true, fast = true;
    double ewma_frames = 2048;
    // > 0: tune this statistic's CUSUM to a change of this size (0.1 = 10 % of the baseline, or in the
    // statistic's own units with change_abs): k is set from the learned baseline (half the change, in
    // units of the per-sample sigma) and h from a false-alarm budget. 0: the plan's global k and h.
    double change = 0;
    bool change_abs = false;
    int direction = 0;       // CUSUM direction: 0 both, +1 up only, -1 down only
    double power = 1;        // the CUSUM runs on x^power (2/3 makes Poisson counts symmetric; 0: log x)
    double fa_frames = 0;    // this statistic's own budget, frames per false alarm (0: a share of the plan's)
    bool has_above = false, has_below = false;
    double above = 0, below = 0, hysteresis = 0;  // level rule on the smoothed value
    double drift = 0;        // drift rule: smoothed value further than this from the learned reference
    bool drift_abs = false;
    double smooth_frames = 512;
    bool solo = true;        // false: its fires only count inside a coincidence or as a veto
};

struct Coincidence {
    std::string name;
    int64_t within = 0;
    std::vector<int> stats, dirs;  // dirs: +1, -1, or 0 for either
};

struct Veto {
    int stat = 0;
    int64_t frames = 0;
};

struct Plan {
    int height = 0, width = 0, half_rows = 0, zlp_width = 0, zlp_lanes = 0, zlp_lane_width = 0;
    int zlp_group_columns = 0, core_group_columns = 0;
    int imaging_top[2] = {0, 0}, imaging_bottom[2] = {0, 0}, blr_top[2] = {0, 0}, blr_bottom[2] = {0, 0};
    double core_threshold_adu = 0, core_cap_adu = 0, adu_per_electron_core = 1, adu_per_electron_zlp = 1;
    double xray_sum3x3_threshold_adu = 0;
    double zlp_threshold_adu = 0;  // > 0: only ZLP-lane pixels above it are summed (0: analog sum)
    int xray_veto_radius = 0;
    double dispersion_eV = 0, zlp_column = 0;
    int columns = 0;
    int align_num = 0, align_den = 0;
    std::vector<Projection> projections;
    std::vector<Feature> features;
    std::vector<Statistic> statistics;
    std::vector<Coincidence> coincidences;
    std::vector<Veto> vetoes;
    int64_t periodic_every = 0, periodic_frames = 0;  // minimum-bias capture of periodic_frames every periodic_every
    int warmup_frames = 0, relearn_frames = 0, settle_frames = 0, fast_consecutive = 0;
    double ewma_frames = 0, baseline_freeze_fraction = 0, update_gate_z = 0, k = 0, h = 0, z_clip = 0;
    double fast_z = 0, min_denominator = 0;
    double false_alarm_frames = 0;  // budget for the statistics with a change: one false alarm per this many frames
    // true: the baseline variance is frozen together with the mean while a CUSUM is above
    // baseline_freeze_fraction * h (the offline prototype). false: only the mean is frozen; the variance
    // keeps updating, since skipping exactly the samples of an excursion biases sigma low (about 6 %
    // measured) and roughly doubles the false-alarm rate a budget is meant to set.
    bool freeze_variance = true;
    int pre_frames = 0, post_frames = 0, onset_margin_frames = 0, spectra_pre_frames = 0;
    // > 0: for this many frames after a trigger that opened or extended a capture, further triggers are
    // recorded but neither extend that capture nor open another (one capture per change, however many
    // statistics see it).
    int holdoff_frames = 0;
    int frames_per_bucket = 16;
    std::vector<float> pedestal;    // [height * width]
    std::vector<float> row_weight;  // [imaging rows]
    std::vector<float> templates;   // [template rows][columns]
    int template_rows = 0;

    size_t frame_pixels() const { return size_t(height) * size_t(width); }
    size_t frame_bytes() const { return frame_pixels() * sizeof(uint16_t); }
    int imaging_rows() const { return imaging_bottom[1] - imaging_top[0]; }
    int n_features() const { return int(projections.size() + features.size()); }

    int statistic_index(const std::string& name) const {
        for (size_t i = 0; i < statistics.size(); ++i)
            if (statistics[i].name == name) return int(i);
        throw std::runtime_error("plan: unknown statistic " + name);
    }

    static Plan load(const std::string& dir) {
        Plan p;
        std::ifstream in(dir + "/plan.txt");
        if (!in) throw std::runtime_error("cannot open " + dir + "/plan.txt");
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            std::string key;
            ss >> key;
            auto i2 = [&](int* v) { ss >> v[0] >> v[1]; };
            if (key == "height") ss >> p.height;
            else if (key == "width") ss >> p.width;
            else if (key == "half_rows") ss >> p.half_rows;
            else if (key == "zlp_width") ss >> p.zlp_width;
            else if (key == "zlp_lanes") ss >> p.zlp_lanes;
            else if (key == "zlp_lane_width") ss >> p.zlp_lane_width;
            else if (key == "zlp_group_columns") ss >> p.zlp_group_columns;
            else if (key == "core_group_columns") ss >> p.core_group_columns;
            else if (key == "imaging_top") i2(p.imaging_top);
            else if (key == "imaging_bottom") i2(p.imaging_bottom);
            else if (key == "blr_top") i2(p.blr_top);
            else if (key == "blr_bottom") i2(p.blr_bottom);
            else if (key == "core_threshold_adu") ss >> p.core_threshold_adu;
            else if (key == "core_cap_adu") ss >> p.core_cap_adu;
            else if (key == "adu_per_electron_core") ss >> p.adu_per_electron_core;
            else if (key == "adu_per_electron_zlp") ss >> p.adu_per_electron_zlp;
            else if (key == "xray_sum3x3_threshold_adu") ss >> p.xray_sum3x3_threshold_adu;
            else if (key == "xray_veto_radius") ss >> p.xray_veto_radius;
            else if (key == "zlp_threshold_adu") ss >> p.zlp_threshold_adu;
            else if (key == "dispersion_eV") ss >> p.dispersion_eV;
            else if (key == "zlp_column") ss >> p.zlp_column;
            else if (key == "columns") ss >> p.columns;
            else if (key == "align") ss >> p.align_num >> p.align_den;
            else if (key == "projection") {
                Projection pr;
                int energy = 0, align = 1;
                ss >> pr.name >> pr.lo >> pr.hi >> energy >> align;
                pr.energy = energy != 0;
                pr.align = align != 0;
                p.projections.push_back(pr);
            } else if (key == "bin") {
                Feature f;
                f.type = 0;
                ss >> f.name >> f.lo >> f.hi;
                p.features.push_back(f);
            } else if (key == "template") {
                Feature f;
                f.type = 1;
                ss >> f.name >> f.row;
                p.features.push_back(f);
            } else if (key == "statistic") {
                Statistic st;
                int cusum = 1, fast = 1;
                ss >> st.name >> st.cls >> st.num >> st.den >> st.m >> cusum >> fast >> st.ewma_frames;
                if (ss.fail()) throw std::runtime_error("bad plan line: " + line);
                double change = 0;  // optional trailing field (older plans have none)
                if (ss >> change) st.change = change;
                ss.clear();
                st.cusum = cusum != 0;
                st.fast = fast != 0;
                p.statistics.push_back(st);
            } else if (key == "statopt") {  // statopt NAME key value [key value ...]
                std::string name, opt;
                ss >> name;
                Statistic& st = p.statistics[size_t(p.statistic_index(name))];
                while (ss >> opt) {
                    double v = 0;
                    ss >> v;
                    if (ss.fail()) throw std::runtime_error("bad plan line: " + line);
                    if (opt == "direction") st.direction = v > 0 ? 1 : (v < 0 ? -1 : 0);
                    else if (opt == "power") st.power = v;
                    else if (opt == "change_abs") st.change_abs = v != 0;
                    else if (opt == "fa_frames") st.fa_frames = v;
                    else if (opt == "above") { st.above = v; st.has_above = true; }
                    else if (opt == "below") { st.below = v; st.has_below = true; }
                    else if (opt == "hysteresis") st.hysteresis = v;
                    else if (opt == "drift") st.drift = v;
                    else if (opt == "drift_abs") st.drift_abs = v != 0;
                    else if (opt == "smooth_frames") st.smooth_frames = v;
                    else if (opt == "solo") st.solo = v != 0;
                    else throw std::runtime_error("unknown statopt " + opt);
                }
                ss.clear();
            } else if (key == "coincidence") {  // coincidence NAME WITHIN STAT:+ STAT:- STAT:* ...
                Coincidence c;
                std::string member;
                ss >> c.name >> c.within;
                if (ss.fail()) throw std::runtime_error("bad plan line: " + line);
                while (ss >> member) {
                    const size_t colon = member.rfind(':');
                    if (colon == std::string::npos || colon + 2 != member.size())
                        throw std::runtime_error("bad coincidence member: " + member);
                    const char d = member[colon + 1];
                    c.stats.push_back(p.statistic_index(member.substr(0, colon)));
                    c.dirs.push_back(d == '+' ? 1 : (d == '-' ? -1 : 0));
                }
                ss.clear();
                p.coincidences.push_back(c);
            } else if (key == "veto") {
                std::string name;
                Veto v;
                ss >> name >> v.frames;
                if (ss.fail()) throw std::runtime_error("bad plan line: " + line);
                v.stat = p.statistic_index(name);
                p.vetoes.push_back(v);
            } else if (key == "periodic") ss >> p.periodic_every >> p.periodic_frames;
            else if (key == "false_alarm_frames") ss >> p.false_alarm_frames;
            else if (key == "freeze_variance") { int v = 1; ss >> v; p.freeze_variance = v != 0; }
            else if (key == "warmup_frames") ss >> p.warmup_frames;
            else if (key == "relearn_frames") ss >> p.relearn_frames;
            else if (key == "settle_frames") ss >> p.settle_frames;
            else if (key == "fast_consecutive") ss >> p.fast_consecutive;
            else if (key == "ewma_frames") ss >> p.ewma_frames;
            else if (key == "baseline_freeze_fraction") ss >> p.baseline_freeze_fraction;
            else if (key == "update_gate_z") ss >> p.update_gate_z;
            else if (key == "k") ss >> p.k;
            else if (key == "h") ss >> p.h;
            else if (key == "z_clip") ss >> p.z_clip;
            else if (key == "fast_z") ss >> p.fast_z;
            else if (key == "min_denominator") ss >> p.min_denominator;
            else if (key == "pre_frames") ss >> p.pre_frames;
            else if (key == "post_frames") ss >> p.post_frames;
            else if (key == "onset_margin_frames") ss >> p.onset_margin_frames;
            else if (key == "spectra_pre_frames") ss >> p.spectra_pre_frames;
            else if (key == "holdoff_frames") ss >> p.holdoff_frames;
            else if (key == "frames_per_bucket") ss >> p.frames_per_bucket;
            else throw std::runtime_error("unknown plan key: " + key);
            if (ss.fail()) throw std::runtime_error("bad plan line: " + line);
        }
        p.pedestal = read_floats(dir + "/pedestal.f32", p.frame_pixels());
        p.row_weight = read_floats(dir + "/row_weight.f32", size_t(p.imaging_rows()));
        for (const auto& f : p.features)
            if (f.type == 1) p.template_rows = std::max(p.template_rows, f.row + 1);
        if (p.template_rows > 0)
            p.templates = read_floats(dir + "/templates.f32", size_t(p.template_rows) * size_t(p.columns));
        p.validate();
        return p;
    }

    void validate() const {
        auto need = [](bool ok, const char* what) {
            if (!ok) throw std::runtime_error(std::string("plan check failed: ") + what);
        };
        need(imaging_top[1] == imaging_bottom[0], "contiguous imaging rows");
        need(imaging_top[1] == half_rows, "imaging halves split at half_rows");
        need(zlp_width % 128 == 0 && width % 128 == 0, "zlp_width and width multiples of 128");
        need(128 % core_group_columns == 0 && 128 % zlp_group_columns == 0, "groups divide 128");
        need(zlp_width == zlp_lanes * zlp_lane_width, "zlp lanes");
        need(columns == zlp_lane_width + width - zlp_width, "stitched columns");
        need(columns <= 4096, "columns <= 4096");
        need(projections.size() <= 32 && !projections.empty(), "1..32 projections");
        need(features.size() <= 4096, "at most 4096 extra features");
        need(statistics.size() <= 8192, "at most 8192 statistics");
        need(xray_veto_radius >= 0 && xray_veto_radius <= 8, "veto radius 0..8");
        need(frames_per_bucket >= 1 && frames_per_bucket <= 64, "frames per bucket 1..64");
        need(periodic_every >= 0 && periodic_frames >= 0 && (periodic_every == 0 || periodic_frames >= 1),
             "periodic every/frames");
        for (const auto& f : features) need(f.type == 1 || f.hi > f.lo, "bin hi > lo");
        for (const auto& st : statistics) {
            need(st.num >= 0 && st.num < n_features() && st.den >= 0 && st.den < n_features(), "statistic feature index");
            need(st.m >= 1, "frames per sample >= 1");
            need(st.change >= 0, "statistic change >= 0");
            need(st.change == 0 || (st.cusum && (false_alarm_frames > 0 || st.fa_frames > 0)),
                 "a statistic with a change needs cusum and a false-alarm budget");
            need(st.power >= 0, "statistic power >= 0");
            need(st.power == 1.0 || !st.change_abs, "change_abs needs power 1");
            need(st.smooth_frames >= st.m, "smooth_frames >= frames per sample");
            need(st.drift >= 0 && st.hysteresis >= 0, "drift and hysteresis >= 0");
        }
        for (const auto& c : coincidences) need(c.stats.size() >= 2 && c.within >= 0, "coincidence of >= 2 statistics");
        for (const auto& v : vetoes) need(v.frames >= 0, "veto frames >= 0");
    }

    static std::vector<float> read_floats(const std::string& path, size_t n) {
        std::vector<float> v(n);
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open " + path);
        f.read(reinterpret_cast<char*>(v.data()), std::streamsize(n * sizeof(float)));
        if (size_t(f.gcount()) != n * sizeof(float)) throw std::runtime_error("short read " + path);
        return v;
    }
};

inline const char* rule_name(int rule) {
    switch (rule) {
        case RULE_CUSUM: return "cusum";
        case RULE_FAST: return "fast";
        case RULE_LEVEL: return "level";
        case RULE_DRIFT: return "drift";
        case RULE_PERIODIC: return "periodic";
        case RULE_COINCIDENCE: return "coincidence";
    }
    return "?";
}

// ---------------------------------------------------------------------------
// Trigger engine on the host: engine_core.h over all statistics, frame by frame.

inline EngineConsts make_engine_consts(const Plan& plan) {
    EngineConsts c;
    c.freeze = plan.baseline_freeze_fraction;
    c.gate = plan.update_gate_z;
    c.k = plan.k;
    c.h = plan.h;
    c.zclip = plan.z_clip;
    c.fast_z = plan.fast_z;
    c.min_den = plan.min_denominator;
    c.fast_count = plan.fast_consecutive;
    c.freeze_var = plan.freeze_variance ? 1 : 0;
    return c;
}

inline std::vector<StatParams> make_stat_params(const Plan& plan) {
    int n_share = 0;  // tuned statistics that share the plan's budget evenly
    for (const auto& st : plan.statistics) n_share += (st.change > 0 && st.fa_frames <= 0) ? 1 : 0;
    std::vector<StatParams> out;
    for (const auto& st : plan.statistics) {
        StatParams p;
        p.num = st.num;
        p.den = st.den;
        p.m = st.m;
        p.flags = 0;
        if (st.cusum && st.direction >= 0) p.flags |= F_CUSUM_UP;
        if (st.cusum && st.direction <= 0) p.flags |= F_CUSUM_DN;
        if (st.fast) p.flags |= F_FAST;
        if (st.has_above) p.flags |= F_LEVEL_ABOVE;
        if (st.has_below) p.flags |= F_LEVEL_BELOW;
        if (st.drift > 0) p.flags |= F_DRIFT;
        if (st.change_abs) p.flags |= F_CHANGE_ABS;
        if (st.drift_abs) p.flags |= F_DRIFT_ABS;
        p.alpha = std::min(1.0, double(p.m) / st.ewma_frames);
        p.warmup_n = std::max(16, plan.warmup_frames / p.m);
        p.relearn_n = std::max(16, plan.relearn_frames / p.m);
        p.settle_n = (plan.settle_frames + p.m - 1) / p.m;
        p.change = st.change;
        // One-sided run length in samples. A statistic's budget (its own, or an even share of the plan's)
        // is split between its directions.
        const double dirs = st.direction == 0 ? 2.0 : 1.0;
        p.arl = st.change > 0 ? dirs * (st.fa_frames > 0 ? st.fa_frames : n_share * plan.false_alarm_frames) / p.m : 0.0;
        p.power = st.power;
        p.level_above = st.above;
        p.level_below = st.below;
        p.hysteresis = st.hysteresis;
        p.drift = st.drift;
        p.smooth_n = std::max(1, int(st.smooth_frames / p.m));
        p.smooth_alpha = 1.0 / p.smooth_n;
        out.push_back(p);
    }
    return out;
}

class Engine {
public:
    explicit Engine(const Plan& plan)
        : consts_(make_engine_consts(plan)), params_(make_stat_params(plan)), state_(params_.size()),
          K_(int(plan.projections.size())) {}

    // Feed one frame's features (projections [K], then the extra features); appends this frame's events
    // in statistic order.
    void process(int64_t frame, const double* proj, const double* extra, std::vector<Event>& out) {
        Event ev[2];
        for (size_t i = 0; i < params_.size(); ++i) {
            const StatParams& p = params_[i];
            const double num = p.num < K_ ? proj[p.num] : extra[p.num - K_];
            const double den = p.den < K_ ? proj[p.den] : extra[p.den - K_];
            const int n = stat_step(consts_, p, state_[i], int(i), frame, num, den, ev);
            for (int j = 0; j < n; ++j) out.push_back(ev[j]);
        }
    }

    const std::vector<StatParams>& params() const { return params_; }
    const EngineConsts& consts() const { return consts_; }

private:
    EngineConsts consts_;
    std::vector<StatParams> params_;
    std::vector<StatState> state_;
    int K_;
};

// Orders the events of one bucket as the host engine emits them: by frame, statistic, then kind.
inline void sort_events(std::vector<Event>& ev) {
    std::sort(ev.begin(), ev.end(), [](const Event& a, const Event& b) {
        if (a.frame != b.frame) return a.frame < b.frame;
        if (a.stat != b.stat) return a.stat < b.stat;
        return a.kind < b.kind;
    });
}

// ---------------------------------------------------------------------------
// Trigger logic: which fires become triggers (port of trigger_ref.TriggerLogic)

struct Trigger {
    int64_t frame = 0;
    int statistic = -1;  // -1: periodic
    int rule = RULE_CUSUM;
    int direction = 0;
    int64_t onset_estimate = 0;
    double z = 0, g = 0, baseline = 0, sigma = 0, value = 0;
    double k = 0, h = 0;  // CUSUM reference and threshold in force when it fired
    int coincidence = -1;         // index of the coincidence that made it, or -1
    int64_t pre = -1, post = -1;  // capture window override (frames before / after), -1: the plan's
    int capture = -1;             // the capture it went into (set by the recorder)
    bool held = false;            // within the hold-off of an earlier trigger: recorded, no frames captured for it
};

enum Disposition { D_TRIGGER = 0, D_VETO_SOURCE = 1, D_VETOED = 2, D_MEMBER = 3, D_QUIET = 4 };

inline const char* disposition_name(int d) {
    switch (d) {
        case D_TRIGGER: return "trigger";
        case D_VETO_SOURCE: return "veto";
        case D_VETOED: return "vetoed";
        case D_MEMBER: return "member";
        case D_QUIET: return "quiet";
    }
    return "?";
}

// Every fire of a statistic, with what the logic did with it.
struct Signal {
    Event e;
    int disposition = D_TRIGGER;
};

// k and h of a statistic each time it (re)learns its baseline.
struct Tuning {
    int64_t frame = 0;
    int statistic = 0;
    double k = 0, h = 0, k_down = 0, h_down = 0, mu = 0, sigma = 0, ref = 0;
    double delay_frames = 0;  // expected CUSUM delay for a change of exactly the nominal size (0: no change set)
};

inline Tuning tuning_from_event(const Event& e) {
    Tuning t;
    t.frame = e.frame;
    t.statistic = e.stat;
    t.k = e.k;
    t.h = e.h;
    t.k_down = e.k2;
    t.h_down = e.h2;
    t.mu = e.baseline;
    t.sigma = e.sigma;
    t.ref = e.ref;
    t.delay_frames = e.value;
    return t;
}

class TriggerLogic {
public:
    explicit TriggerLogic(const Plan& plan) : plan_(plan) {
        is_veto_.assign(plan.statistics.size(), 0);
        for (const auto& v : plan.vetoes) is_veto_[size_t(v.stat)] = 1;
        for (const auto& c : plan.coincidences) seen_.push_back(std::vector<Seen>(c.stats.size()));
    }

    // A fire of a statistic (frames must not decrease). Appends the triggers it makes; returns what
    // became of the fire.
    int on_fire(const Event& e, std::vector<Trigger>& out) {
        if (is_veto_[size_t(e.stat)]) {
            for (const auto& v : plan_.vetoes)
                if (v.stat == e.stat) veto_until_ = std::max(veto_until_, e.frame + v.frames);
            return D_VETO_SOURCE;
        }
        if (e.frame <= veto_until_) return D_VETOED;
        int result = D_QUIET;
        if (plan_.statistics[size_t(e.stat)].solo) {
            out.push_back(from_event(e));
            result = D_TRIGGER;
        }
        for (size_t ci = 0; ci < plan_.coincidences.size(); ++ci) {
            const Coincidence& c = plan_.coincidences[ci];
            std::vector<Seen>& seen = seen_[ci];
            bool member = false;
            for (size_t j = 0; j < c.stats.size(); ++j)
                if (c.stats[j] == e.stat && (c.dirs[j] == 0 || c.dirs[j] == e.direction)) {
                    seen[j].valid = true;
                    seen[j].frame = e.frame;
                    seen[j].onset = e.onset;
                    member = true;
                }
            if (!member) continue;
            if (result == D_QUIET) result = D_MEMBER;
            bool all = true;
            int64_t onset = e.onset;
            for (const Seen& s : seen) {
                all = all && s.valid && e.frame - s.frame <= c.within;
                if (s.valid) onset = std::min(onset, s.onset);
            }
            if (!all) continue;
            Trigger t = from_event(e);
            t.rule = RULE_COINCIDENCE;
            t.coincidence = int(ci);
            t.onset_estimate = onset;
            out.push_back(t);
            for (Seen& s : seen) s.valid = false;
            result = D_TRIGGER;
        }
        return result;
    }

    // Called for every frame before its fires: the periodic (minimum-bias) trigger.
    void on_frame(int64_t frame, std::vector<Trigger>& out) const {
        if (plan_.periodic_every > 0 && frame > 0 && frame % plan_.periodic_every == 0) {
            Trigger t;
            t.frame = frame;
            t.statistic = -1;
            t.rule = RULE_PERIODIC;
            t.onset_estimate = frame;
            t.pre = 0;
            t.post = plan_.periodic_frames - 1;
            out.push_back(t);
        }
    }

    static Trigger from_event(const Event& e) {
        Trigger t;
        t.frame = e.frame;
        t.statistic = e.stat;
        t.rule = e.rule;
        t.direction = e.direction;
        t.onset_estimate = e.onset;
        t.z = e.z;
        t.g = e.g;
        t.baseline = e.baseline;
        t.sigma = e.sigma;
        t.value = e.value;
        t.k = e.k;
        t.h = e.h;
        return t;
    }

private:
    struct Seen {
        bool valid = false;
        int64_t frame = 0, onset = 0;
    };
    const Plan& plan_;
    std::vector<char> is_veto_;
    std::vector<std::vector<Seen>> seen_;
    int64_t veto_until_ = -1;
};

// ---------------------------------------------------------------------------
// Capture windows (port of trigger_ref.CaptureLogic, plus the ring limit)

struct CaptureWindow {
    int id = 0;
    int64_t start = 0, end = 0;  // inclusive raw-frame range
    std::vector<Trigger> triggers;
    bool closed = false;
    bool truncated = false;      // start was limited by the ring
};

class CaptureLogic {
public:
    explicit CaptureLogic(const Plan& plan) : plan_(plan) {}

    // Returns the capture the trigger went into; *created tells whether it is new. A trigger inside the
    // hold-off of an earlier one returns nullptr with *held set.
    CaptureWindow* on_trigger(const Trigger& t, int64_t oldest_available, bool* created, bool* held = nullptr) {
        if (held) *held = false;
        if (plan_.holdoff_frames > 0 && t.pre < 0 && last_accepted_ >= 0 &&
            t.frame <= last_accepted_ + plan_.holdoff_frames) {
            *created = false;
            if (held) *held = true;
            return nullptr;
        }
        if (t.pre < 0) last_accepted_ = t.frame;
        const int64_t pre = t.pre >= 0 ? t.pre : plan_.pre_frames, post = t.post >= 0 ? t.post : plan_.post_frames;
        int64_t want = t.pre >= 0 ? t.frame - pre : std::min(t.frame - pre, t.onset_estimate - plan_.onset_margin_frames);
        int64_t start = std::max<int64_t>({want, oldest_available, 0});
        int64_t end = t.frame + post;
        if (open_ && start <= open_->end + 1) {
            open_->end = std::max(open_->end, end);
            open_->triggers.push_back(t);
            *created = false;
            return open_;
        }
        if (open_) open_->closed = true;
        all_.push_back(new CaptureWindow());
        open_ = all_.back();
        open_->id = int(all_.size()) - 1;
        open_->start = start;
        open_->end = end;
        open_->truncated = start > std::max<int64_t>(want, 0);
        open_->triggers.push_back(t);
        *created = true;
        return open_;
    }

    // Returns the capture closed by this frame, or nullptr.
    CaptureWindow* on_frame_done(int64_t frame) {
        if (open_ && frame >= open_->end) {
            CaptureWindow* c = open_;
            c->closed = true;
            open_ = nullptr;
            return c;
        }
        return nullptr;
    }

    CaptureWindow* open() const { return open_; }
    const std::vector<CaptureWindow*>& all() const { return all_; }
    ~CaptureLogic() {
        for (auto* c : all_) delete c;
    }

private:
    const Plan& plan_;
    CaptureWindow* open_ = nullptr;
    std::vector<CaptureWindow*> all_;
    int64_t last_accepted_ = -1;
};

}  // namespace lookback
