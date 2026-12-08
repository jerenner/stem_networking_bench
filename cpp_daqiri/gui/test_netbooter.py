"""Offline test of scripts/netbooter.py against a mock NetBooter HTTP server (reply format as seen on the real unit: "$A0,11").
Run: python3 -I cpp_daqiri/gui/test_netbooter.py     (never talks to the real switch)"""
import base64
import http.server
import os
import sys
import threading
import unittest
import urllib.parse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "scripts")))
import netbooter  # noqa: E402

AUTH = "Basic " + base64.b64encode(b"admin:secret").decode()


class Mock(http.server.BaseHTTPRequestHandler):
    state = ["1", "1"]
    stuck_off = False       # outlet 2 ignores 'off'
    refuse_on = 0           # number of 'on' commands to refuse with an error reply
    log: list = []

    def log_message(self, *a):
        pass

    def do_GET(self):  # noqa: N802
        if self.headers.get("Authorization") != AUTH:
            self.send_response(401)
            self.end_headers()
            return
        cmd = urllib.parse.unquote(self.path.split("?", 1)[1])
        Mock.log.append(cmd)
        if cmd == "$A5":
            body = "$A0," + "".join(reversed(Mock.state))  # the real unit lists outlet 1 LAST
        else:
            _, n, v = cmd.split()
            if v == "1" and Mock.refuse_on > 0:
                Mock.refuse_on -= 1
                body = "$AF"
            else:
                if not (v == "0" and Mock.stuck_off and n == "2"):
                    Mock.state[int(n) - 1] = v
                body = "$A0"
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body.encode())


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Mock)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        os.environ["NETBOOTER_USER"], os.environ["NETBOOTER_PASS"] = "admin", "secret"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        Mock.state, Mock.stuck_off, Mock.refuse_on, Mock.log = ["1", "1"], False, 0, []

    def test_states(self):
        self.assertEqual(netbooter.states("127.0.0.1", port=self.port), "11")

    def test_cycle(self):
        lines = []
        netbooter.power_cycle("127.0.0.1", [1, 2], 0.2, log=lines.append, port=self.port)
        self.assertEqual(Mock.state, ["1", "1"])
        sets = [c for c in Mock.log if c.startswith("$A3")]
        self.assertEqual(sets, ["$A3 1 0", "$A3 2 0", "$A3 1 1", "$A3 2 1"])
        self.assertTrue(any("OFF" in l for l in lines) and any("power ON" in l for l in lines))
        self.assertFalse(any("secret" in l for l in lines))

    def test_states_are_in_outlet_order(self):
        Mock.state = ["0", "1"]  # outlet 1 off, outlet 2 on: the unit says '10'
        self.assertEqual(netbooter.states("127.0.0.1", port=self.port), "01")

    def test_switch_off_only_touches_the_given_outlet(self):
        lines = []
        netbooter.switch_off("127.0.0.1", [2], log=lines.append, port=self.port)
        self.assertEqual(Mock.state, ["1", "0"])
        self.assertEqual([c for c in Mock.log if c.startswith("$A3")], ["$A3 2 0"])
        netbooter.switch_off("127.0.0.1", [2], log=lines.append, port=self.port)  # already off: no second command
        self.assertEqual([c for c in Mock.log if c.startswith("$A3")], ["$A3 2 0"])

    def test_master_only_cycle_leaves_the_slave_outlet_alone(self):
        netbooter.switch_off("127.0.0.1", [2], log=lambda t: None, port=self.port)
        netbooter.power_cycle("127.0.0.1", [1], 0.1, log=lambda t: None, port=self.port)
        self.assertEqual(Mock.state, ["1", "0"])

    def test_stuck_off_aborts_and_restores(self):
        Mock.stuck_off = True
        with self.assertRaises(netbooter.NetBooterError) as ctx:
            netbooter.power_cycle("127.0.0.1", [1, 2], 0.1, log=lambda t: None, port=self.port)
        self.assertIn("did not switch off", str(ctx.exception))
        self.assertEqual(Mock.state, ["1", "1"])   # outlet 1 was switched back on

    def test_on_retry_then_ok(self):
        Mock.refuse_on = 1
        netbooter.power_cycle("127.0.0.1", [1, 2], 0.1, log=lambda t: None, port=self.port)
        self.assertEqual(Mock.state, ["1", "1"])

    def test_on_fails_loudly(self):
        Mock.refuse_on = 99
        with self.assertRaises(netbooter.NetBooterError) as ctx:
            netbooter.power_cycle("127.0.0.1", [1, 2], 0.1, log=lambda t: None, port=self.port)
        self.assertIn("BOARDS MAY BE UNPOWERED", str(ctx.exception))

    def test_bad_password(self):
        os.environ["NETBOOTER_PASS"] = "wrong"
        try:
            with self.assertRaises(netbooter.NetBooterError) as ctx:
                netbooter.states("127.0.0.1", port=self.port)
            self.assertIn("wrong credentials", str(ctx.exception))
            self.assertNotIn("wrong'", str(ctx.exception))
        finally:
            os.environ["NETBOOTER_PASS"] = "secret"

    def test_bad_outlet(self):
        with self.assertRaises(netbooter.NetBooterError):
            netbooter.power_cycle("127.0.0.1", [3], 0.1, log=lambda t: None, port=self.port)


if __name__ == "__main__":
    unittest.main()
