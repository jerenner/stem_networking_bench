// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include <cstdlib>

#include "../supervisor/stem_restart_guard.h"

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAILED %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

using stem::RestartGuard;
using Action = stem::RestartGuard::Action;

int main() {
  // 1. First launch works, becomes last good after being alive long enough.
  {
    RestartGuard g(20.0);
    g.on_launch(false, 0.0);
    CHECK(!g.on_alive(5.0));
    CHECK(!g.on_alive(10.0));
    CHECK(g.on_alive(25.0));      // 20 s after it first answered
    CHECK(!g.on_alive(30.0));     // only once
    CHECK(g.has_last_good());
    // Operator restart: exit 75 is expected, the next candidate fails at start-up -> rollback.
    CHECK(g.on_exit(75, true, 100.0).action == Action::kNone);
    g.on_launch(false, 101.0);
    auto d = g.on_exit(1, false, 104.0);
    CHECK(d.action == Action::kRollback);
    CHECK(d.reason.find("status 1") != std::string::npos);
    CHECK(d.reason.find("never answered") != std::string::npos);
    // The rollback launch is proven; if it works nothing is promoted again and a later crash is not rolled back.
    g.on_launch(true, 106.0);
    CHECK(g.stable());
    CHECK(g.on_exit(139, false, 500.0).action == Action::kGiveUp);  // known-good config failed too: stop looping
  }
  // 2. Candidate that answers, then crashes before it is stable: still a rollback.
  {
    RestartGuard g(20.0);
    g.set_has_last_good(true);
    g.on_launch(false, 0.0);
    CHECK(!g.on_alive(40.0));
    CHECK(g.on_exit(134, false, 45.0).action == Action::kRollback);
  }
  // 3. Candidate that ran stably and then crashes (e.g. hardware): not a config problem, no rollback.
  {
    RestartGuard g(20.0);
    g.set_has_last_good(true);
    g.on_launch(false, 0.0);
    CHECK(!g.on_alive(30.0));
    CHECK(g.on_alive(60.0));
    CHECK(g.on_exit(1, false, 900.0).action == Action::kNone);
  }
  // 4. Very first launch fails and there is no history: give up (previous behaviour).
  {
    RestartGuard g;
    g.on_launch(false, 0.0);
    CHECK(g.on_exit(1, false, 3.0).action == Action::kGiveUp);
  }
  // 5. Operator stop / clean exit / exit when nothing was launched are never failures.
  {
    RestartGuard g;
    g.set_has_last_good(true);
    g.on_launch(false, 0.0);
    CHECK(g.on_exit(0, true, 1.0).action == Action::kNone);
    CHECK(g.on_exit(1, false, 2.0).action == Action::kNone);  // no running launch
  }
  std::puts("PASS restart guard");
  return 0;
}
