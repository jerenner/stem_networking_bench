// Host-only check of the trigger engine, logic and capture windows (no CUDA):
//
//   c++ -O2 -std=c++17 -ffp-contract=off -o engine_test engine_test.cpp
//   ./engine_test PLAN_DIR FEATURES.f64 OUT.json
//
// FEATURES.f64 is [frames][projections + extra features] float64 (the recorder's dump, or NumPy).
// OUT.json lists the signals (every fire and what the logic did with it), triggers, tunings and
// capture windows, for comparison with lookback_py/trigger_ref.py (lookback_py/engine_check.py).
#include <cstdio>
#include <vector>

#include "lookback.h"

using namespace lookback;

static std::string num(double v) {
    char b[40];
    snprintf(b, sizeof b, "%.17g", v);
    return b;
}

int main(int argc, char** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s PLAN_DIR FEATURES.f64 OUT.json\n", argv[0]);
        return 2;
    }
    const Plan plan = Plan::load(argv[1]);
    const int K = int(plan.projections.size()), F = plan.n_features();
    FILE* f = fopen(argv[2], "rb");
    if (!f) { perror(argv[2]); return 1; }
    Engine engine(plan);
    TriggerLogic logic(plan);
    CaptureLogic captures(plan);
    std::vector<double> row(static_cast<size_t>(F));
    std::vector<Event> events;
    std::vector<Trigger> fresh, triggers;
    std::vector<Signal> signals;
    std::vector<Tuning> tunings;
    int64_t frame = 0;
    for (; fread(row.data(), sizeof(double), size_t(F), f) == size_t(F); ++frame) {
        events.clear();
        fresh.clear();
        logic.on_frame(frame, fresh);
        engine.process(frame, row.data(), row.data() + K, events);
        for (const Event& e : events) {
            if (e.kind == EV_TUNE) {
                tunings.push_back(tuning_from_event(e));
                continue;
            }
            Signal s;
            s.e = e;
            s.disposition = logic.on_fire(e, fresh);
            signals.push_back(s);
        }
        for (const Trigger& t : fresh) {
            triggers.push_back(t);
            bool created = false;
            captures.on_trigger(t, 0, &created);
        }
        captures.on_frame_done(frame);
    }
    fclose(f);
    FILE* o = fopen(argv[3], "w");
    if (!o) { perror(argv[3]); return 1; }
    auto name = [&](int i) { return i < 0 ? std::string("periodic") : plan.statistics[size_t(i)].name; };
    fprintf(o, "{\"frames\": %lld,\n \"signals\": [", (long long)frame);
    for (size_t i = 0; i < signals.size(); ++i) {
        const Event& e = signals[i].e;
        fprintf(o, "%s\n  {\"frame\": %lld, \"statistic\": \"%s\", \"rule\": \"%s\", \"direction\": %d, "
                   "\"onset_estimate\": %lld, \"z\": %s, \"g\": %s, \"baseline\": %s, \"sigma\": %s, \"value\": %s, "
                   "\"k\": %s, \"h\": %s, \"disposition\": \"%s\"}",
                i ? "," : "", (long long)e.frame, name(e.stat).c_str(), rule_name(e.rule), e.direction,
                (long long)e.onset, num(e.z).c_str(), num(e.g).c_str(), num(e.baseline).c_str(), num(e.sigma).c_str(),
                num(e.value).c_str(), num(e.k).c_str(), num(e.h).c_str(), disposition_name(signals[i].disposition));
    }
    fprintf(o, "\n ],\n \"triggers\": [");
    for (size_t i = 0; i < triggers.size(); ++i) {
        const Trigger& t = triggers[i];
        fprintf(o, "%s\n  {\"frame\": %lld, \"statistic\": \"%s\", \"rule\": \"%s\", \"direction\": %d, "
                   "\"onset_estimate\": %lld, \"coincidence\": \"%s\"}",
                i ? "," : "", (long long)t.frame, name(t.statistic).c_str(), rule_name(t.rule), t.direction,
                (long long)t.onset_estimate, t.coincidence >= 0 ? plan.coincidences[size_t(t.coincidence)].name.c_str() : "");
    }
    fprintf(o, "\n ],\n \"tunings\": [");
    for (size_t i = 0; i < tunings.size(); ++i) {
        const Tuning& t = tunings[i];
        fprintf(o, "%s\n  {\"frame\": %lld, \"statistic\": \"%s\", \"k\": %s, \"h\": %s, \"k_down\": %s, \"h_down\": %s, "
                   "\"mu\": %s, \"sigma\": %s, \"ref\": %s, \"delay_frames\": %s}",
                i ? "," : "", (long long)t.frame, name(t.statistic).c_str(), num(t.k).c_str(), num(t.h).c_str(),
                num(t.k_down).c_str(), num(t.h_down).c_str(), num(t.mu).c_str(), num(t.sigma).c_str(),
                num(t.ref).c_str(), num(t.delay_frames).c_str());
    }
    fprintf(o, "\n ],\n \"captures\": [");
    const auto& caps = captures.all();
    for (size_t i = 0; i < caps.size(); ++i)
        fprintf(o, "%s\n  {\"index\": %d, \"start\": %lld, \"end\": %lld, \"triggers\": %zu}", i ? "," : "", caps[i]->id,
                (long long)caps[i]->start, (long long)std::min(caps[i]->end, frame - 1), caps[i]->triggers.size());
    fprintf(o, "\n ]\n}\n");
    fclose(o);
    printf("%lld frames, %zu signals, %zu triggers, %zu tunings, %zu captures\n", (long long)frame, signals.size(),
           triggers.size(), tunings.size(), caps.size());
    return 0;
}
