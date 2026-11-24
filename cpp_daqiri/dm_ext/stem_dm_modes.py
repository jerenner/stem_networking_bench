"""Acquisition modes for the DM palette: the same mode table and plan as the Qt GUI (scripts/acquisition_modes.py).

Flow (one palette button, "Switch mode..."):
  1. the palette stores the chosen mode index and queues "mode_preview";
  2. preview() reads fresh receiver state, computes the plan and publishes its text (State:Mode:PlanText, PlanOK, PlanSequence);
  3. the palette shows the text in an OK/Cancel dialog; OK queues "mode_apply";
  4. apply() re-reads the state and recomputes the plan: if it differs from the previewed one NOTHING is sent (the receiver changed
     in between); otherwise the set_runtime requests are sent one after the other (stop at the first refusal), or, for a receiver
     without float mode, the change is staged and the receiver restarted (same as the Qt GUI's Switch mode).
Stdlib only, runs inside DM's embedded Python.
"""

import json
import os
import sys


def _add_scripts_directory():
    try:
        here = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        here = os.getcwd()
    scripts = os.path.normpath(os.path.join(here, "..", "..", "scripts"))
    if os.path.isdir(scripts) and scripts not in sys.path:
        sys.path.append(scripts)


_add_scripts_directory()
import acquisition_modes  # noqa: E402  (shared with the Qt GUI)
import receiver_ops  # noqa: E402

MODE_ROOT = "STEM DAQ:Control:Mode"
MODE_STATE_ROOT = "STEM DAQ:State:Mode"
MODE_NAMES = list(acquisition_modes.MODES)
BADGE_LINES = 8


def _f(root, name):
    return root + ":" + name


def publish_mode_table(tags):
    """Mode labels/descriptions for the palette's choice (written before the palette is built)."""
    tags.set_long(_f(MODE_ROOT, "Count"), len(MODE_NAMES))
    for index, name in enumerate(MODE_NAMES):
        tags.set_string(_f(MODE_ROOT, "Label{}".format(index)), acquisition_modes.MODES[name]["label"])
        tags.set_string(_f(MODE_ROOT, "Desc{}".format(index)), acquisition_modes.MODES[name]["description"])
    if tags.get_long(_f(MODE_ROOT, "Index"), -1) not in range(len(MODE_NAMES)):
        tags.set_long(_f(MODE_ROOT, "Index"), 0)


def publish_mode_state(tags, state):
    """Current mode + the badge split into lines (one palette field each)."""
    try:
        name = acquisition_modes.matching_mode(state)
        parts = acquisition_modes.badge(state).split(" | ")
    except Exception as error:  # a state without the receiver sections (e.g. supervisor only): show why, never break the poll
        name, parts = None, ["mode state unavailable: {}".format(error)]
    tags.set_string(_f(MODE_STATE_ROOT, "Current"),
                    acquisition_modes.MODES[name]["label"] if name else "custom (settings do not match a mode)")
    for line in range(BADGE_LINES):
        tags.set_string(_f(MODE_STATE_ROOT, "Badge{}".format(line)), parts[line] if line < len(parts) else "")


def _running(state):
    supervisor = state.get("supervisor", {}) or {}
    return bool(supervisor.get("acquisition_running", (state.get("acquisition", {}) or {}).get("running", False)))


def evaluate(state, index):
    """(ok, text, steps, signature) for switching the receiver in `state` to mode number `index`; steps = requests in order."""
    if not 0 <= index < len(MODE_NAMES):
        return False, "Unknown mode number {}".format(index), [], ""
    name = MODE_NAMES[index]
    label = acquisition_modes.MODES[name]["label"]
    if not state.get("ok", True):
        return False, "No receiver state: {}".format(state.get("error", "control unreachable")), [], ""
    if not _running(state):
        return False, "The receiver must be running to switch mode (start the acquisition first).", [], ""
    plan = acquisition_modes.plan(state, name)
    if plan["noop"]:
        return False, "The receiver is already in mode '{}'.".format(label), [], ""
    restart = plan["restart_updates"]
    steps = list(plan["requests"])
    if restart:
        guard = receiver_ops.restart_stage_problems(
            restart, bad_pixel_available=bool((state.get("bad_pixel_filter") or {}).get("available", True)),
            sensor_maps_available=None)
        if guard:
            return False, "Settings the receiver would refuse - nothing will be sent:\n- " + "\n- ".join(guard), [], ""
        steps.append({"command": "stage_restart", "updates": restart})
        steps.append({"command": "restart"})
    text = "Switch to '{}'.\n\nThese settings will change:\n- {}".format(label, "\n- ".join(plan["changes"]))
    if plan["problems"]:
        text += "\n\nNOTE:\n- " + "\n- ".join(plan["problems"])
    if restart:
        text += "\n\nThe receiver will be RESTARTED (about 1 minute without data)."
    signature = json.dumps(steps, sort_keys=True)
    return True, text, steps, signature


class ModeController(object):
    """Preview/apply for the palette; holds the previewed plan between the two palette requests."""

    def __init__(self, tags, client):
        self.tags = tags
        self.client = client
        self.previewed = None  # (index, signature)

    def _message(self, text):
        self.tags.set_string(_f(MODE_STATE_ROOT, "Message"), text)

    def _state(self):
        try:
            return self.client.request({"command": "get_state"})
        except Exception as error:
            return {"ok": False, "error": str(error)}

    def preview(self, sequence, index):
        state = self._state()
        ok, text, _steps, signature = evaluate(state, index)
        self.previewed = (index, signature) if ok else None
        self.tags.set_string(_f(MODE_STATE_ROOT, "PlanText"), text)
        self.tags.set_bool(_f(MODE_STATE_ROOT, "PlanOK"), ok)
        self.tags.set_long(_f(MODE_STATE_ROOT, "PlanIndex"), index)
        self.tags.set_long(_f(MODE_STATE_ROOT, "PlanSequence"), sequence)  # last: the palette waits for this
        self._message("changes shown" if ok else text.split("\n")[0])
        return {"ok": True, "plan_ok": ok, "text": text}

    def apply(self, index):
        previewed, self.previewed = self.previewed, None
        if previewed is None or previewed[0] != index:
            return self._fail("No confirmed plan for this mode: press 'Switch mode...' again.")
        state = self._state()
        ok, text, steps, signature = evaluate(state, index)
        if not ok:
            return self._fail(text)
        if signature != previewed[1]:
            return self._fail("The receiver state changed since the changes were shown; nothing was sent. Press 'Switch mode...' again.")
        last = state
        for number, step in enumerate(steps, 1):
            try:
                response = self.client.request(step)
            except Exception as error:
                response = {"ok": False, "error": str(error)}
            if not response.get("ok"):
                return self._fail("Step {} of {} ({}) refused: {}{}".format(
                    number, len(steps), step.get("command"), response.get("error", "no reason given"),
                    "; earlier steps were applied" if number > 1 else "; nothing was changed"))
            last = response
        label = acquisition_modes.MODES[MODE_NAMES[index]]["label"]
        self._message("Switched to '{}' ({} request{})".format(label, len(steps), "" if len(steps) == 1 else "s"))
        return last

    def _fail(self, text):
        self._message("NOT switched: " + text)
        return {"ok": False, "error": text}
