"""NetBooter NP-02(B) outlet control from the command line (same code as the GUI's power-cycle step: scripts/netbooter.py).
Credentials come from the encrypted file made by netbooter_setup.bat (never from the command line, never printed).
usage: python netbooter_ctl.py [--host 192.168.111.231] status
       python netbooter_ctl.py [--host ...] cycle [--off-seconds 10]     power cycle BOTH outlets together (WRITES: boards lose power)"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "scripts"))
import netbooter  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="192.168.111.231")
    ap.add_argument("action", choices=["status", "cycle"])
    ap.add_argument("--off-seconds", type=float, default=10.0)
    a = ap.parse_args()
    try:
        if a.action == "status":
            print("outlet states (one digit per outlet, 1 = on):", netbooter.states(a.host))
        else:
            netbooter.power_cycle(a.host, [1, 2], a.off_seconds)
    except netbooter.NetBooterError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
