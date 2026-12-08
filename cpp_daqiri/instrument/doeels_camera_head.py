#!/usr/bin/env python3
"""DoEELS camera-head maintenance sequences: power up, power down, ADC resync.

Phase 3 of docs/CAMERA_HEAD_CONTROL_PLAN.md. The sequences are line-for-line ports of the legacy DAQ server
(sw_server_doeels_claude: CameraHead::Start(assert_sync=false), STEM4dDaq::PowerDownCamera and
STEM4dDaq::ResyncOnce, as running on 2026-10-30), expressed as data so they can be reviewed with
`plan`, executed step by step with per-step results, and tested without hardware.

Every hardware line is fixed text from this file, sent on the stdin of the camera SSH connection
(stem_camera_ssh.camera_ssh_command); numeric settings are range-checked before they are formatted.
Nothing here changes the DAQIRI data path or the HTG-940 boards.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Step:
    name: str
    line: str | None = None  # text sent to the camera-head shell; None = pause only
    pause_s: float = 0.0  # wait after the line (or alone)
    fatal: bool = False  # stop the sequence if this step fails
    check: bool = True  # judge exit status and "Error" in the output
    allowed_errors: tuple[str, ...] = ()  # regexes for known-harmless "Error" lines


ZLP_GAIN_WORDS = 6  # `dsh gain w0 .. w5`: six 32-bit words (legacy setup_doeels_script.sh, 2026-09)
ZLP_GAIN_HIGH = (0,) * ZLP_GAIN_WORDS  # the legacy active line `dsh gain 0 0 0 0 0 0` (user 2026-11-13: all 0 = HIGH)
ZLP_GAIN_LOW = (0xFFFFFFFF,) * ZLP_GAIN_WORDS  # the commented legacy line (all 1 = LOW)


def zlp_gain_words(words) -> tuple[int, ...]:
    """The six gain words as a tuple of ints in 0..0xFFFFFFFF; ValueError otherwise (no strings, no bools)."""
    try:
        words = tuple(words)
    except TypeError:
        raise ValueError("ZLP gain needs a list of 6 words") from None
    if len(words) != ZLP_GAIN_WORDS or not all(type(w) is int and 0 <= w <= 0xFFFFFFFF for w in words):
        raise ValueError("ZLP gain needs 6 integer words in 0..0xFFFFFFFF")
    return words


def zlp_gain_label(words) -> str:
    words = tuple(words)
    if words == ZLP_GAIN_HIGH:
        return "HIGH (all 0)"
    if words == ZLP_GAIN_LOW:
        return "LOW (all 0xFFFFFFFF)"
    return "custom " + " ".join("0x%08X" % w for w in words)


def zlp_gain_line(words) -> str:
    """`gain ...` in the two spellings the legacy script used: 0 as "0", anything else as 0xXXXXXXXX."""
    return "gain " + " ".join("0" if w == 0 else "0x%08X" % w for w in zlp_gain_words(words))


ADC_CARDS = 5  # ADC cards in the camera head (user 2026-12-08)


@dataclass
class Settings:
    """DoEELS operating point (CameraHead.cxx defaults; biases from setup_doeels_script.sh, 2026-09-16)."""

    # sent verbatim as in CameraHead::Start ("0.40", not "0.4")
    biases: tuple[tuple[str, str], ...] = (
        ("avdd", "2.5"), ("vddp", "1.8"), ("vddr", "1.8"), ("vguard", "0"),
        ("biasn", "0.40"), ("biasp", "0.20"), ("n3buf", "4.0"), ("osbuf", "0.40"),
        ("dvdd18", "2.5"), ("dvdd33", "3.3"), ("dvdd2", "2.5"), ("lvdsbias", "0.1"),
    )
    disable_tec_protection: bool = True  # no TEC (external chiller); OT fold-back clears only by hard power cycle
    sampling_phase: float = 0.0  # `sensor phase sync`, -9482..9408
    # `adc offs <card> <dev> v v`, cards 1..5. User 2026-12-08: there are FIVE ADC cards; cards 1-4 at 1.150 V and card 5 at
    # 1.300 V (card 5 was never set by the power-up, only by start.sh's `adc offs all all 0.57 0.57`, which left the ZLP pinned
    # at -2048). Card 4 was 1.200 V (legacy CameraHead.cxx) until 2026-12-08.
    adc_offset_card: tuple[float, ...] = (1.15, 1.15, 1.15, 1.15, 1.30)
    adc_phase_ps: float = -9000.0  # `adc phase all all`, after sensor_adc_config.sh
    align_wait_s: float = 30.0  # ADC resync: alignment pattern on (8 s left some HTG-940 tiles unsynced)
    # ZLP channel gain inside the DoEELS chip (before the ADCs), sent at every power-up; YAML may give a list
    zlp_gain_words: tuple[int, ...] = ZLP_GAIN_HIGH

    def __post_init__(self) -> None:
        if isinstance(self.adc_offset_card, list):
            self.adc_offset_card = tuple(self.adc_offset_card)
        if isinstance(self.zlp_gain_words, list):
            self.zlp_gain_words = tuple(self.zlp_gain_words)

    def validate(self) -> None:
        names = [name for name, _ in self.biases]
        if len(set(names)) != len(names) or not all(re.fullmatch(r"[a-z0-9]+", n) for n in names):
            raise ValueError("bias names must be unique lowercase words")
        for name, value in self.biases:
            if not re.fullmatch(r"\d+(\.\d+)?", value) or not 0.0 <= float(value) <= 5.0:
                raise ValueError(f"bias {name}={value} outside 0..5 V")
        if not -9482 <= self.sampling_phase <= 9408:
            raise ValueError("sampling phase must be in -9482..9408")
        if len(self.adc_offset_card) != ADC_CARDS or not all(0.0 <= v <= 2.0 for v in self.adc_offset_card):
            raise ValueError(f"adc_offset_card needs {ADC_CARDS} values (cards 1..{ADC_CARDS}) in 0..2 V")
        if not -20000 <= self.adc_phase_ps <= 20000:
            raise ValueError("adc_phase_ps outside -20000..20000")
        if not 1 <= self.align_wait_s <= 300:
            raise ValueError("align_wait_s must be 1..300 s")
        zlp_gain_words(self.zlp_gain_words)


def gain_step(words) -> Step:
    return dsh("ZLP gain " + zlp_gain_label(words), zlp_gain_line(words))


def dsh(name: str, command: str, **kw) -> Step:
    return Step(name, "dsh " + command, **kw)


def plan_power_up(s: Settings) -> list[Step]:
    """CameraHead::Start(assert_sync=false) = the legacy `powerupcamera_nosync` (no ADC sync written)."""
    s.validate()
    steps = [Step("start.sh", "start.sh", fatal=True, check=False)]  # legacy ExecuteScript ignored the result
    if s.disable_tec_protection:  # BEFORE the biases: the operating point trips the OT protection
        steps += [
            dsh("TEC loop off", "tec stop"),
            dsh("TEC over-temperature shutdown off", "tec shutdown disable"),
            dsh("sensor monitor off (faulty Q3 thermistor)", "sensormon off"),
        ]
    steps += [dsh(f"bias {name} {value}", f"sensor dac {name} {value}") for name, value in s.biases]
    steps += [
        dsh("read biases", "bias adc volts", check=False),
        dsh(f"sampling phase {s.sampling_phase:g}", f"sensor phase sync {s.sampling_phase:g}"),
    ]
    for card in range(1, ADC_CARDS + 1):  # ApplyPerCardADCOffsets (legacy: cards 1-4 per device), plus card 5
        v = s.adc_offset_card[card - 1]
        devices = range(1, 7) if card <= 4 else ("all",)  # card 5: device count not known here -> `all`, as start.sh does
        steps += [dsh(f"ADC offset card {card} dev {dev}", f"adc offs {card} {dev} {v:.3f} {v:.3f}") for dev in devices]
    steps += [
        Step("sensor_adc_config.sh", "sensor_adc_config.sh", check=False),
        # one ADC card's register read-back is broken: it prints "Error: update board N, register R(-2)" and
        # "Error: soft reset 255(-2)", but the phase is applied (2026-09-29; board 1 then, board 2 after the
        # 2026-10-30 card move; both lines also in every legacy power-up)
        dsh(f"ADC phase {s.adc_phase_ps:.1f} ps", f"adc phase all all {s.adc_phase_ps:.1f}",
            allowed_errors=(r"Error: (update board \d+, register \d+|soft reset \d+)\(-2\)",)),
        dsh("ADC ramp mode off (0x04)", "adc write all all 0x04 0x0000"),
        dsh("ADC ramp mode off (0x02)", "adc write all all 0x02 0x0000"),
        # legacy setup_doeels_script.sh: gain after the biases, ADC offsets and ADC phase; also after
        # sensor_adc_config.sh here (it resets the ADCs). Until 2026-12-07 the python power-up sent no gain at all.
        gain_step(s.zlp_gain_words),
    ]
    return steps


def plan_set_gain(words) -> list[Step]:
    """Only the gain line (GUI "Apply ZLP gain"); no ADC resync (user 2026-12-07)."""
    return [gain_step(zlp_gain_words(words))]


def plan_power_down() -> list[Step]:
    """STEM4dDaq::PowerDownCamera: retract, then stop.sh."""
    return [
        dsh("retract camera", "mib retract nowait"),
        Step("stop.sh", "stop.sh", check=False),
    ]


def plan_adc_resync(s: Settings) -> list[Step]:
    """STEM4dDaq::ResyncOnce: TI sync registers once on every ADC, alignment pattern for align_wait_s.

    The HTG-940 boards must then show rx_valid on every enabled tile; that check belongs to the caller
    (board slow control), not to the camera head.
    """
    s.validate()
    return [
        dsh("ADC 0x04 0x0000", "adc write all all 0x04 0x0000", fatal=True),
        dsh("ADC 0x02 0x0000", "adc write all all 0x02 0x0000", fatal=True, pause_s=1.0),
        dsh("ADC 0x4D 0x0008 (alignment pattern on)", "adc write all all 0x4D 0x0008",
            fatal=True, pause_s=s.align_wait_s),
        dsh("ADC 0x4D 0x0000 (alignment pattern off)", "adc write all all 0x4D 0x0000", fatal=True),
    ]


PLANS = {
    "power_up": lambda s: plan_power_up(s),
    "power_down": lambda s: plan_power_down(),
    "adc_resync": lambda s: plan_adc_resync(s),
    "set_gain": lambda s: plan_set_gain(s.zlp_gain_words),
}


@dataclass
class StepResult:
    name: str
    ok: bool
    seconds: float
    detail: str = ""
    output: str = field(default="", repr=False)

    def excerpt(self, limit: int = 300) -> str:
        """Last meaningful lines of the camera reply (SSH banner noise dropped)."""
        lines = [line.strip() for line in self.output.splitlines()
                 if line.strip() and "Pseudo-terminal will not be allocated" not in line]
        text = " | ".join(lines[-4:])
        return text[-limit:]


def judge(step: Step, returncode: int, output: str) -> tuple[bool, str]:
    if returncode == 255:
        return False, "SSH failed (exit 255)"
    if not step.check:
        return True, f"exit {returncode} (not checked)"
    errors = [line for line in output.splitlines() if "Error" in line
              and not any(re.search(p, line) for p in step.allowed_errors)]
    if returncode != 0:
        return False, f"exit {returncode}"
    if errors:
        return False, "output: " + errors[0].strip()[:160]
    return True, "ok"


def run_plan(steps: list[Step], run_line, log=print, sleep=time.sleep, stop=lambda: False,
             on_result=lambda result: None) -> list[StepResult]:
    """run_line(line) -> (returncode, combined output). Non-fatal failures are reported and the sequence continues
    (as the legacy server did); a fatal failure, SSH failure or stop() ends it. on_result(result) after each step."""
    results = []
    for index, step in enumerate(steps, 1):
        if stop():
            log("stopped before step %d (%s)" % (index, step.name))
            break
        t0 = time.monotonic()
        ok, detail, output = True, "pause", ""
        if step.line is not None:
            returncode, output = run_line(step.line)
            ok, detail = judge(step, returncode, output)
        if ok and step.pause_s:
            sleep(step.pause_s)
        result = StepResult(step.name, ok, time.monotonic() - t0, detail, output)
        results.append(result)
        on_result(result)
        log("[%2d/%d] %-44s %s  %.1f s" % (index, len(steps), step.name, "ok  " if ok else "FAIL", result.seconds)
            + ("" if ok else "  " + detail))
        if not ok and (step.fatal or detail.startswith("SSH failed")):
            log("sequence stopped: step '%s' failed" % step.name)
            break
    return results


def ssh_runner(camera: dict, timeout: float):
    from stem_camera_ssh import camera_ssh_command  # same transport as the read-only service

    argv, environment = camera_ssh_command(camera, timeout)
    env = None
    if environment:
        import os
        env = dict(os.environ, **environment)

    def run_line(line: str) -> tuple[int, str]:
        try:
            done = subprocess.run(argv, input=line + "\n", capture_output=True, text=True,
                                  timeout=timeout, env=env)
            return done.returncode, done.stdout + done.stderr
        except subprocess.TimeoutExpired:
            return 255, f"timeout after {timeout} s"
    return run_line


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=["plan", "run"])
    ap.add_argument("sequence", choices=sorted(PLANS))
    ap.add_argument("--camera-json", help="run: camera SSH settings (host, user, identity_file / jump_host ...) "
                    "as a JSON file, the `camera` mapping of the instrument config")
    ap.add_argument("--timeout", type=float, default=120.0, help="per-line SSH timeout (start.sh takes ~10 s)")
    ap.add_argument("--yes", action="store_true", help="run: required, the sequence changes camera hardware")
    o = ap.parse_args()
    steps = PLANS[o.sequence](Settings())
    if o.action == "plan":
        for i, s in enumerate(steps, 1):
            print("%2d  %-44s %s%s%s" % (i, s.name, s.line if s.line else "(pause)",
                                         f"   then wait {s.pause_s:g} s" if s.pause_s else "",
                                         "   [stop on failure]" if s.fatal else ""))
        return
    if not o.yes or not o.camera_json:
        sys.exit("run needs --camera-json and --yes")
    with open(o.camera_json) as f:
        camera = json.load(f)
    results = run_plan(steps, ssh_runner(camera, o.timeout))
    sys.exit(0 if results and all(r.ok for r in results) and len(results) == len(steps) else 1)


if __name__ == "__main__":
    main()
