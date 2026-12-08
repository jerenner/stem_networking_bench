Analysis of the 2026-11-09 ZLP-line sweep (see docs/reports/REPORT_zlp_sweep_map_20261109.pdf). Scripts were written to run in a scratch
folder with the reduced data (zlp_data.npz from zlp_extract.py) in /private/tmp; paths are hard-coded, adapt them before reuse.
zlp_extract.py / zlp_inventory.py run on igx-daq2 (via windows_tools/zlp_extract.bat); prep.py -> display frames with the receiver map;
diff.py -> burst-minus-previous images; line.py -> thin line; width.py / units.py / units2.py -> line width and the 64-column unit tests;
step.py -> exposure step; figs.py -> the report figures.

2026-11-10 scan: zlp_extract2.py/.sh (igx-daq2: reduce rx0 bursts, any list), zlp_seq.py (apply receiver-frame maps, difference images,
thin line, position/width per burst), energy.py + energy_log.json (spectrometer values from the logbook; position = -521 + 7.38*E under H4),
link1/2/3.py (the link 1344-1471 analysis), bow2.py / junction.py / groupv.py (row-flip analysis of 2026-11-09). Paths are hard-coded to scratch folders.
