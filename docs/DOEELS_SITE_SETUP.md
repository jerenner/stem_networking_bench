# DoEELS / TLBBTC without mothership2 or lbl.gov

The system at a new site: the **Arista** switch, **igx-daq2** (supervisor, receivers, instrument service, master HTG
slow control), **igx-daq** (receiver ports, slave HTG slow control), the two **HTG-940** boards, the **camera head**,
and a **GUI computer**. The GUI computer is the DigitalMicrograph PC at the site; it is mocked by the Mac for now. It
is cabled to the camera head and is the supervisor's SSH jump host to it. Firmware loads stay at LBL (nersc_testbed).

Everything host-specific is in one **site file** (`site/*.json`, loaded by `scripts/doeels_site.py`). The GUI
(`--site` or `$DOEELS_SITE`), `scripts/fpga/tlbbtc_{coarse,full_bringup,liveness}.py` and
`scripts/site_supervisor_config.py` all read it.

## What stays the same

- HTG ↔ IGX 1G slow-control cables, 192.168.1.x (master .128 on igx-daq2 `enP1p53s0` .5, slave .129 on igx-daq .3).
- 100GE data network 192.168.3.x through the Arista, its static MAC entries and VLAN; boards .16-.23, IGX .3-.6.
- The supervisor container on igx-daq2, its dark/burst directories and the DoEELS instrument service.

## 1. Site file

```
cp site/example_new_site.json site/<site>.json
```

- `hosts.rx` / `hosts.aux`:
  - `address` = the IGX's **IPv4** address on the site network. (`.local` resolves to IPv6 link-local addresses on
    these IGXs, which is unreliable.)
  - `ssh` = an alias (see 3).
- `camera_head.jump`: the GUI computer's IPv4 address and login user.
- `daq_server.host: null`: no legacy stem4d_server.
- Check: `python3 scripts/doeels_site.py site/<site>.json`.

## 2. IGX network (both machines; needs sudo)

- **Site network port** (`enP1p3s0`): DHCP or a static address, per site rules. With DHCP, ask for a reservation,
  because the site file holds the addresses. The `lbl.gov` search domain disappears with the LBL network; nothing
  depends on it any more.
- **Names between the IGXs** (igx-daq2 runs the slave-board check and the liveness logger through igx-daq). Add to
  `/etc/hosts` on both:
  ```
  <rx address>   igx-daq2
  <aux address>  igx-daq
  ```
- **Time (done at LBL 2026-11-02 as the pattern for a new site):** igx-daq2 is the site time server with chrony
  (`apt-get install chrony`, which replaces systemd-timesyncd). `/etc/chrony/conf.d/tlbbtc.conf` on igx-daq2:
  ```
  allow <Arista management address>
  allow <igx-daq address>
  allow 192.168.3.0/24
  local stratum 10
  ```
  The default Ubuntu pool stays as upstream; `local stratum 10` makes it serve its own clock when there is no internet.
  igx-daq: chrony with `/etc/chrony/conf.d/tlbbtc.conf` = `server <igx-daq2 address> iburst prefer`. Arista:
  `ntp server <igx-daq2 address> prefer`, `write memory`. Check: `chronyc sources` (igx-daq shows `^* igx-daq2`),
  Arista `show ntp associations`. Time zones differ (igx-daq2 UTC, igx-daq US/Pacific): cosmetic.
- **/etc/hosts:** igx-daq2 had NO `/etc/hosts`, so `localhost` resolved only through the LBL DNS. Give it the standard lines
  (`127.0.0.1 localhost`, `127.0.1.1 igx-daq2`, `::1 localhost ip6-localhost ip6-loopback`) plus `<igx-daq address> igx-daq`;
  igx-daq gets `<igx-daq2 address> igx-daq2`. Also record igx-daq's host keys under the short name in igx-daq2's
  `~/.ssh/known_hosts` (compare the fingerprints with the ones already trusted).
- The slow-control (`slowctl`) and 100GE profiles are unchanged.

## 3. SSH

- **GUI computer → both IGXs** (board control, dark helper, alignment). `~/.ssh/config`:
  ```
  Host igx-daq2
      HostName <rx address>
      User daquser
      IdentityFile ~/.ssh/id_ed25519
  Host igx-daq
      HostName <aux address>
      User daquser
      IdentityFile ~/.ssh/id_ed25519
  ```
  Then `ssh-copy-id igx-daq2; ssh-copy-id igx-daq`.
- **igx-daq2 → igx-daq** (slave board check inside the supervisor, liveness). Already authorized. Add a
  `Host igx-daq` block with the new address to igx-daq2's `~/.ssh/config`.
  **Host keys by address:** `site_supervisor_config.py` writes igx-daq's *address* into the supervisor YAML as the
  slave board's `ssh_host`, and the container checks host keys strictly. So igx-daq2's `~/.ssh/known_hosts` must
  have igx-daq's keys under that address too, not only under its name; otherwise `detector.resync` ends with
  "ADC resync done but not every enabled tile has rx_valid: slave No ED25519 host key is known for <address>" and
  Full bring-up fails. Run once on igx-daq2 (check that the fingerprint is the one you already trust):
  `ssh -o StrictHostKeyChecking=accept-new daquser@<aux address> true`. The file is bind-mounted into the
  container, so no supervisor restart is needed as long as the file is appended to, not replaced.
- **igx-daq2 → GUI computer** (camera jump host; the supervisor uses igx-daq2's `~/.ssh/id_rsa`):
  1. On the GUI computer, allow SSH logins. On macOS: System Settings → General → Sharing → **Remote Login**.
  2. Append igx-daq2's `~/.ssh/id_rsa.pub` to the GUI computer's `~/.ssh/authorized_keys`.
  3. Run `ssh <user>@<gui address> true` **once on igx-daq2**. That records the host key in
     `~/.ssh/known_hosts`, which is mounted into the container.

## 4. Camera head on the GUI computer (mock: the Mac)

- USB Ethernet adapter → camera head, manual address `192.168.111.20`, mask `255.255.255.0`, no router. The camera
  head is 192.168.111.90.
- The Mac only forwards the TCP connection (SSH `-W`). The camera login, its legacy `ssh-rsa` host key and its
  password stay in the supervisor YAML on igx-daq2.

## 5. Supervisor (igx-daq2)

```
cd ~/claude_work/stem_networking_bench
python3 scripts/site_supervisor_config.py ~/claude_work/doeels_supervisor.yaml --site site/<site>.json
```

This writes the camera jump host and the slave board SSH host (keeps a `.bak`). Then restart:
`~/claude_work/run_supervisor_doeels`. The **Camera / detector** tab → *Read temperatures* proves the whole camera
path.

## 6. GUI computer

- Copy the repository (our branch) while still at LBL, e.g.
  `git clone daquser@mothership2.dhcp.lbl.gov:azriel/receiver_src/stem_networking_bench -b claude/take-dark`,
  or copy it from igx-daq2.
- Python ≥ 3.10:
  ```
  python3 -m venv ~/doeels-gui-venv
  ~/doeels-gui-venv/bin/pip install numpy pyqtgraph PySide6 pyzmq
  ```
- Run:
  ```
  cd stem_networking_bench/cpp_daqiri/gui
  DOEELS_SITE=../../site/<site>.json ~/doeels-gui-venv/bin/python stem_daq_gui.py --max-render-hz 1
  ```
- Check that the endpoints, board cabling and camera path are right: `python3 ../../scripts/doeels_site.py`.

## 7. Liveness logger (igx-daq2)

```
* * * * * flock -n /tmp/tlbbtc_liveness.lock timeout 55 python3 /home/daquser/claude_work/stem_networking_bench/scripts/fpga/tlbbtc_liveness.py --site /home/daquser/claude_work/stem_networking_bench/site/<site>.json >> /home/daquser/claude_work/liveness/cron.err 2>&1
```

Logs go to `~/claude_work/liveness/YYYYMMDD.log`, in the same format as the mothership2 logs. Remove the old
mothership2 cron line.

## 8. Arista

No data-plane change. Management interface: a site address, or console only. Set NTP and remove LBL DNS and
servers from its config if they are there.

**Checklist for the first boot on a network that is not lbl.gov** (TO CHECK; none of it has been tried off the LBL network):

- Console access works (serial) and the `enable` / admin credentials are known, in case the management network is unreachable.
- The running config was saved (`write memory`), so the startup config holds everything below. Compare `show running-config`
  with `show startup-config`.
- Management interface: DHCP or a static site address; default route and gateway for the new network; no dependency on an
  LBL address. Hostname and domain name.
- Remove or replace LBL services: NTP, DNS/name servers and search domain, syslog, SNMP, AAA (TACACS/RADIUS), eAPI/CloudVision.
  A switch whose NTP/DNS/AAA servers do not answer can boot slowly or lock out remote logins.
- Data plane must come up by itself with no management network: VLAN 300; FPGA ports Et11/13/15/17 (MTU 9000, speed forced
  100gfull, Reed-Solomon FEC); IGX ports Et53/51/49/47 with their static MAC entries (igx-daq .3 Et53/1, .4 Et51/1;
  igx-daq2 .5 Et49/1, .6 Et47/1). After the reboot: `show mac address-table static`, `show interfaces status`,
  `show interfaces <port> | include FEC`.
- Deep buffer / drops: after bring-up, check the VoQ drop counters on the IGX ports for one run.
- Licence / feature keys, if any, are valid without reaching an LBL licence server.

**Findings from `show running-config sanitized` of 2026-11-02** (switch-daq, DCS-7280QR-C72-F, EOS 4.31.7.1M, up 2 weeks 6 days):

- `show running-config diffs` is empty: the running config equals the startup config, static MAC entries included.
- The data plane lives entirely in the switch config and needs no management network: VLAN 300, `Vlan300` SVI 192.168.3.254/24
  (MTU 9000, `ip routing`), FPGA ports Et11/13/15/17/19/21/23/25 (MTU 9000, `speed forced 100gfull`, Reed-Solomon FEC), IGX ports
  Et47/49/51/53 (MTU 9000, forced 100G, no FEC) and the four static MACs (3c6d.6611.8e19 Et53/1, ...8e1a Et51/1, 3c6d.6635.1138
  Et49/1, ...1139 Et47/1).
- Management1 is `ip address dhcp`. No static LBL address, no `ip name-server`, no NTP, syslog, SNMP, TACACS/RADIUS or eAPI entries;
  AAA is local (`admin`, `daquser`).
- The only LBL-specific line: `dns domain dhcp.lbl.gov` (replace or remove: `no dns domain`).
- No NTP: clock source is local, timezone UTC, and the clock runs about 1 hour slow (02:13 UTC shown when it was about 03:1x). Add
  `ntp server <igx-daq2 or site NTP>` (chrony `allow` on igx-daq2) and optionally `clock timezone`.
- Ports Et55/57/59/61 are also in VLAN 300 (descriptions SERVER_TO_ARISTA3, ARISTA_TO_IGX, SERVER_TO_ARISTA2) and VLAN 200
  (SERVER_TO_IGX) is defined: at a new site make sure nothing unknown is cabled to them, or shut them down.
- Spanning tree is MSTP (default). The DAQ ports are edge ports; `spanning-tree portfast` on them would avoid STP delays after link flaps.
- `system l1 unsupported speed/error-correction action error`: a port with an unsupported speed or FEC setting goes to an error state
  instead of silently falling back.

## Not covered

- Firmware loads (Vivado/JTAG, x86 only: nersc_testbed at LBL).
- The legacy `stem4d_server` (replaced by the DoEELS instrument service: power up / ADC resync / power down).
