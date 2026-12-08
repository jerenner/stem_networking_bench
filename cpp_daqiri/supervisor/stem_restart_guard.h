/* SPDX-License-Identifier: Apache-2.0 */
#pragma once

// Decision logic of the supervisor's "restore the last good configuration" safety net (no yaml/zmq/filesystem
// dependencies so it can be unit-tested on any host). The supervisor feeds it events and does the file work.
//
// A launch is "proven" when its config is already known to work (the rollback launch itself). Any other launch is a
// candidate: it becomes the last good configuration once the child has answered the control endpoint (alive) for
// `stable_after_s`. A candidate that exits unexpectedly BEFORE that point failed because of its configuration or
// start-up resources (missing dark/mask file, GPU memory, invalid combination ...): roll back to the last good one.

#include <cstdint>
#include <string>

namespace stem {

class RestartGuard {
 public:
  enum class Action { kNone, kRollback, kGiveUp };
  struct Decision {
    Action action = Action::kNone;
    std::string reason;
  };

  explicit RestartGuard(double stable_after_s = 20.0) : stable_after_s_(stable_after_s) {}

  // The supervisor started a child. proven = the config is the last good one (rollback launch).
  void on_launch(bool proven, double now) {
    proven_ = proven;
    stable_ = proven;  // a proven config needs no further proof
    launched_at_ = now;
    alive_at_ = -1.0;
    running_ = true;
  }

  // The child answered get_state (its control server is up, i.e. construction succeeded). Returns true exactly once
  // per launch, when the launch has just become stable and the caller must promote its config to "last good".
  bool on_alive(double now) {
    if (!running_) { return false; }
    if (alive_at_ < 0.0) { alive_at_ = now; }
    if (!stable_ && now - alive_at_ >= stable_after_s_) {
      stable_ = true;
      has_last_good_ = true;
      return true;
    }
    return false;
  }

  // The child exited. expected = operator stop, supervisor shutdown, clean exit, or the restart exit code.
  Decision on_exit(int exit_code, bool expected, double now) {
    const bool was_running = running_;
    running_ = false;
    if (expected || !was_running) { return {}; }
    const std::string how = "RX exited with status " + std::to_string(exit_code) + " " +
                            std::to_string(static_cast<int>(now - launched_at_)) + " s after it was started" +
                            (alive_at_ >= 0.0 ? " (it had started answering)" : " (it never answered)");
    if (stable_ && !proven_) { return {}; }  // ran fine for a while, then crashed: not a configuration problem
    if (proven_) {
      return {Action::kGiveUp, "the last good configuration also failed: " + how};
    }
    if (!has_last_good_) {
      return {Action::kGiveUp, how + "; there is no earlier working configuration to restore"};
    }
    return {Action::kRollback, how + "; restoring the last working configuration"};
  }

  // A last good configuration exists (e.g. loaded from disk at supervisor start).
  void set_has_last_good(bool value) { has_last_good_ = value; }
  bool has_last_good() const { return has_last_good_; }
  bool stable() const { return stable_; }

 private:
  double stable_after_s_;
  bool proven_ = false;
  bool stable_ = false;
  bool running_ = false;
  bool has_last_good_ = false;
  double launched_at_ = 0.0;
  double alive_at_ = -1.0;
};

}  // namespace stem
