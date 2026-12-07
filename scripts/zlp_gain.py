"""ZLP gain words (`dsh gain w0 .. w5`) for the GUIs: presets, parsing of typed words, request, status text.

The instrument service (cpp_daqiri/instrument/doeels_instrument_service.py) re-checks every request and is the
only place that talks to the camera; this module only prepares and shows. Stdlib only (Qt GUI and DM's Python).

Facts (user, 2026-11-13): all words 0 = HIGH gain, all 0xFFFFFFFF = LOW gain; the gain is set inside the DoEELS
chip, before the ADCs. The meaning of single bits (per ZLP column? per channel?) is NOT known yet, and the
camera cannot report the gain back: the GUIs show the last words SENT.
"""

from __future__ import annotations

import datetime

WORDS = 6
MAXIMUM = 0xFFFFFFFF
PRESETS = {"high": (0,) * WORDS, "low": (MAXIMUM,) * WORDS}
PRESET_TITLES = {"high": "HIGH (all 0)", "low": "LOW (all 0xFFFFFFFF)", "custom": "Custom words"}
COMMAND = "camera.set_gain"


def parse_word(text) -> int:
    """One word typed by the user: hex with 0x, or decimal; ValueError with a short reason."""
    text = str(text).strip()
    if not text:
        raise ValueError("empty word")
    try:
        value = int(text, 16) if text.lower().startswith("0x") else int(text, 10)
    except ValueError:
        raise ValueError("not a number: " + text[:20]) from None
    if not 0 <= value <= MAXIMUM:
        raise ValueError("outside 0..0xFFFFFFFF: " + text[:20])
    return value


def parse_words(texts) -> tuple[int, ...]:
    """Six typed words (a list, or one string separated by spaces/commas)."""
    if isinstance(texts, str):
        texts = texts.replace(",", " ").split()
    texts = list(texts)
    if len(texts) != WORDS:
        raise ValueError("need {} words, got {}".format(WORDS, len(texts)))
    return tuple(parse_word(text) for text in texts)


def words_for(preset: str, custom=None) -> tuple[int, ...]:
    if preset in PRESETS:
        return PRESETS[preset]
    if preset == "custom":
        return parse_words(custom if custom is not None else [])
    raise ValueError("unknown gain preset " + str(preset))


def preset_of(words) -> str:
    words = tuple(words)
    return next((name for name, value in PRESETS.items() if value == words), "custom")


def label(words) -> str:
    preset = preset_of(words)
    return PRESET_TITLES[preset] if preset != "custom" else "custom " + format_words(words)


def format_words(words) -> str:
    return " ".join("0x%08X" % w for w in words)


def request(words) -> dict:
    return {"command": COMMAND, "words": [int(w) for w in words]}


def available(instrument: dict) -> bool:
    return COMMAND in (instrument.get("capabilities") or {}).get("commands", [])


def status_text(instrument: dict) -> str:
    """One line for the GUIs: what was last SENT, when, by what; plus the power-up default."""
    gain = (instrument.get("camera") or {}).get("zlp_gain")
    if not gain:
        return "ZLP gain: not reported by this instrument service (older service or mock)"
    if gain.get("words") is None:
        text = "ZLP gain: unknown (not sent since the instrument service started)"
    else:
        when = ""
        if gain.get("sent_at"):
            stamp = datetime.datetime.fromtimestamp(gain["sent_at"]).strftime("%Y-%m-%d %H:%M:%S")
            when = " at " + stamp
        source = {"power_up": "by camera power-up", "set_gain": "by Apply"}.get(gain.get("source"), "")
        text = "ZLP gain last sent: {} {}{}{}".format(
            gain.get("label") or label(gain["words"]), source, when, "" if gain.get("ok", True) else " - FAILED")
    if gain.get("power_up_words") is not None:
        text += "; power-up sends " + label(gain["power_up_words"])
    if not gain.get("read_back"):
        text += " (not read back from the camera)"
    return text


def sent_words(state: dict):
    """Last ZLP gain words sent by the instrument service, from a supervisor get_state (None = unknown / no service)."""
    gain = (((state or {}).get("instrument") or {}).get("camera") or {}).get("zlp_gain") or {}
    words = gain.get("words")
    if not isinstance(words, list) or len(words) != WORDS or gain.get("ok") is False:
        return None
    return [int(w) for w in words]


def dark_context(state: dict) -> dict:
    """Entry for the dark's metadata context: the gain in force when the dark was taken (words None = unknown)."""
    gain = (((state or {}).get("instrument") or {}).get("camera") or {}).get("zlp_gain") or {}
    words = sent_words(state)
    return {"words": words, "label": label(words) if words is not None else "unknown",
            "source": gain.get("source", ""), "sent_at": gain.get("sent_at"), "read_back": bool(gain.get("read_back"))}


def confirm_text(words) -> str:
    return ("Send ZLP gain {} to the camera head?\n\n  dsh gain {}\n\nOnly the gain line is sent (no ADC resync). "
            "Take a new dark afterwards: the dark taken at another gain will not match.").format(
                label(words), " ".join("0" if w == 0 else "0x%08X" % w for w in words))
