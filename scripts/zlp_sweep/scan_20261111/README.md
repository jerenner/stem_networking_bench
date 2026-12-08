Intense-ZLP scan 2026-11-11 (rx0 files 4-32 = 63-91 eV, files 0,1,3 = no beam; energy_log.json from the logbook photo).
../zlp_native2.py/.sh (igx-daq2: ZLP block receiver cols 0-767, native rows, mean/median/hit counts) -> zlp_native2_results.txt.
a1 which bursts carry the line; a2/a3 line position vs energy in the receiver order and under H4; a4 per-column energy model and per-group residuals;
a5 slant / row-flip check and 4-column pieces; a6 per-group scoring of the options (id, reverse 16, flips of 8/4/2 columns, piece order);
a7 the H5 permutation (P5.npy) and the per-pass check. Result: H5 = H4 with display columns 0-15 reversed and each 4-column piece of 64-95 reversed
(rms residual vs the energy line 2.8 -> 1.8 columns). Paths are hard-coded to scratch folders.
