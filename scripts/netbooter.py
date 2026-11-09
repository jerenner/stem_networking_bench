"""NetBooter NP-02(B) (Synaccess) outlet control over HTTP, stdlib only; used by the GUI's power-cycle step and by
windows_tools/netbooter_ctl.py.

API (verified on the unit 2026-11-06 for the read): GET /cmd.cgi?$A5 -> "$A0,<one 0/1 per outlet>", GET /cmd.cgi?$A3 <outlet> <0|1>
switches one outlet and answers "$A0" on success. Basic auth. Which digit is which outlet is not needed: callers switch all
outlets together and compare the whole state string.

Credentials are never taken from a command line, logged or returned: environment NETBOOTER_USER/NETBOOTER_PASS, else the DPAPI file
%USERPROFILE%\\.doeels\\netbooter.cred written once by windows_tools/netbooter_setup.bat (decryptable only by that Windows user).
"""
from __future__ import annotations

import base64
import os
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request

CRED_FILE = os.path.join(os.path.expanduser("~"), ".doeels", "netbooter.cred")


class NetBooterError(RuntimeError):
    pass


def load_credentials(cred_file: str = CRED_FILE) -> tuple[str, str]:
    if os.environ.get("NETBOOTER_PASS"):
        return os.environ.get("NETBOOTER_USER", "admin"), os.environ["NETBOOTER_PASS"]
    if not os.path.isfile(cred_file):
        raise NetBooterError("no NetBooter credentials: run netbooter_setup.bat once on this PC (stored encrypted, never shown)")
    with open(cred_file, encoding="ascii") as fh:
        user, blob = fh.read().split("\n", 1)
    ps = ("$s = ConvertTo-SecureString '" + blob.strip() + "'; "
          "[Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($s))")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise NetBooterError(f"could not decrypt the NetBooter credential file: {error}") from error
    password = out.stdout.rstrip("\r\n")
    if out.returncode != 0 or not password:
        raise NetBooterError("could not decrypt the NetBooter credential file (made by another Windows user?); rerun netbooter_setup.bat")
    return user.strip(), password


def call(host: str, command: str, timeout: float = 8.0, port: int = 80, credentials: tuple[str, str] | None = None) -> str:
    user, password = credentials or load_credentials()
    url = f"http://{host}:{port}/cmd.cgi?" + urllib.parse.quote(command, safe="")
    request = urllib.request.Request(url)
    request.add_header("Authorization", "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode())
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read().decode("latin-1").strip()
    except urllib.error.HTTPError as error:
        raise NetBooterError(f"NetBooter HTTP {error.code} {error.reason}" + (" (wrong credentials)" if error.code == 401 else "")) from error
    except (urllib.error.URLError, OSError) as error:
        raise NetBooterError(f"NetBooter {host} unreachable: {error}") from error


def states(host: str, **kw) -> str:
    """One character per outlet in OUTLET ORDER (index 0 = outlet 1), e.g. '01' = outlet 2 on, outlet 1 off.

    The unit reports the outlets reversed (outlet 1 is the rightmost digit; confirmed on the real unit
    2026-11-09: outlet 1 off + outlet 2 on read '10'), so the reply is reversed here."""
    raw = call(host, "$A5", **kw)
    head, _, tail = raw.partition(",")
    tail = tail.strip()
    if head != "$A0" or not tail or set(tail) - {"0", "1"}:
        raise NetBooterError(f"unexpected NetBooter status reply {raw!r}")
    return tail[::-1]


def _set(host: str, outlet: int, value: int, **kw) -> None:
    raw = call(host, f"$A3 {outlet} {value}", **kw)
    if not raw.startswith("$A0"):
        raise NetBooterError(f"NetBooter refused outlet {outlet} -> {value}: {raw!r}")


def _wait_states(host: str, want: str, seconds: float, **kw) -> str:
    deadline = time.monotonic() + seconds
    while True:
        now = states(host, **kw)
        if now == want or time.monotonic() > deadline:
            return now
        time.sleep(0.5)


def switch_off(host: str, outlets: list[int], log=print, **kw) -> None:
    """Make sure `outlets` are off (no-op for outlets that already are) and verify."""
    current = states(host, **kw)
    if any(o < 1 or o > len(current) for o in outlets):
        raise NetBooterError(f"outlets {outlets} do not fit the unit's {len(current)} outlets")
    want = "".join("0" if (i + 1) in outlets else c for i, c in enumerate(current))
    if current == want:
        log(f"NetBooter: outlets {outlets} already off (state {current})")
        return
    for outlet in outlets:
        _set(host, outlet, 0, **kw)
    now = _wait_states(host, want, 5, **kw)
    if now != want:
        raise NetBooterError(f"outlets {outlets} did not switch off (state {now!r}, expected {want!r})")
    log(f"NetBooter: outlets {outlets} switched off (state {now})")


def power_cycle(host: str, outlets: list[int], off_seconds: float = 10.0, log=print, **kw) -> None:
    """All `outlets` off together, wait off_seconds, all on together; verifies the state after each step.

    If the on step fails the boards would stay unpowered, so it is retried and the final error says so loudly."""
    current = states(host, **kw)
    if any(o < 1 or o > len(current) for o in outlets):
        raise NetBooterError(f"outlets {outlets} do not fit the unit's {len(current)} outlets")
    off = "".join("0" if (i + 1) in outlets else c for i, c in enumerate(current))
    on = "".join("1" if (i + 1) in outlets else c for i, c in enumerate(current))
    log(f"NetBooter {host}: power OFF outlets {outlets} (state now {current})")
    for outlet in outlets:
        _set(host, outlet, 0, **kw)
    now = _wait_states(host, off, 5, **kw)
    if now != off:
        for outlet in outlets:                      # do not leave a half-switched state
            try:
                _set(host, outlet, 1, **kw)
            except NetBooterError:
                pass
        raise NetBooterError(f"outlets did not switch off (state {now!r}, expected {off!r}); tried to switch them back on")
    log(f"NetBooter: off, waiting {off_seconds:g} s")
    time.sleep(off_seconds)
    last = None
    for attempt in range(1, 4):
        try:
            for outlet in outlets:
                _set(host, outlet, 1, **kw)
            now = _wait_states(host, on, 5, **kw)
            if now == on:
                log(f"NetBooter: power ON, outlets {outlets} (state {now})")
                return
            last = f"state {now!r}, expected {on!r}"
        except NetBooterError as error:
            last = str(error)
        time.sleep(2)
    raise NetBooterError(f"BOARDS MAY BE UNPOWERED: could not switch the outlets back on after 3 tries ({last}). "
                         f"Use the NetBooter web page or netbooter_ctl.py on {outlets}.")
