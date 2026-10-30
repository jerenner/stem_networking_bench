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
- **Time:** use the site's NTP if there is one (`timedatectl status`). Otherwise make igx-daq2 the time source for
  igx-daq and the Arista (chrony `allow` on igx-daq2).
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

## Not covered

- Firmware loads (Vivado/JTAG, x86 only: nersc_testbed at LBL).
- The legacy `stem4d_server` (replaced by the DoEELS instrument service: power up / ADC resync / power down).
