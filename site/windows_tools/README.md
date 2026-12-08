# Windows/PC operator tools (snapshot)

Snapshot of the double-click tools used at the DoEELS site from the DM/Gatan PC
(Windows Server 2019) between 2026-11-04 and 2026-12-08. The live working copy is
kept outside this repository (`mac_handoff_20261102/windows_tools` on the
developer's Mac) and is delivered to the PC through Google Drive together with the
repository (`deploy.sh push`, then `update_from_drive.bat` on the PC).

Conventions:
- A `name.bat` usually runs `name_remote.sh` (or a `.py`) on an IGX host over ssh.
  Read-only tools print their result to `*_results.txt` (the only file patterns
  `update_from_drive.bat` sends back are `*_results.txt`, `rx_*.txt`, `board_*.txt`,
  `*_status.txt`, `results.txt`, `gui_log.txt`).
- Tools that change something (receiver image deploy/rollback, YAML flags,
  NetBooter, camera ADC registers) keep a `.bak` and print a diff. Passwords are
  never stored: the camera and sudo passwords are typed at the prompt, and the
  NetBooter login is DPAPI-encrypted per Windows user (`netbooter_setup.bat`).
- Receiver image life cycle on igx-daq2 (offline build, no internet there):
  `igx_<tag>_stage.bat` -> `igx_<tag>_build.bat` -> `rx_stop_igxdaq2.bat` ->
  `igx_deploy_<tag>.bat` -> `rx_start_igxdaq2.bat`; rollback `igx_rollback_<tag>.bat`.
  Tags in order: cumulative, bpf, bpfc, bcnt, blrfix, remap (2026-11-12), nofilter
  (deployed 2026-12-08: software BitError filter removed; rollback -> remap). The bpf/bpfc
  tools were retired with the filter and are no longer here.
- `igx_update_instrument.bat`: copies the instrument service files into the bench
  folder mounted by the supervisor container (backups `*.bak_gain`); restart the
  container afterwards.
- `zlp_raw_check.bat`: read-only, ZLP (cols 0-767) vs CORE statistics of the newest raw
  bursts (zero / rail shares, noise, per 32-column group) and of the newest dark.
- `rx_zero_prefix.bat`: read-only, length of the all-zero block at the start of each
  bucket of the newest bursts (the 2^24-sample rx0 prefix seen before 2026-12-08).

Firmware bitstreams that were in the working folder are not included.
Many tools hardcode the site hosts (igx-daq2 = 192.168.111.12, camera head
192.168.111.90, Arista 192.168.111.254, NetBooter 192.168.111.231).
