@echo off
rem READ-ONLY: why is the 16-column band (ADC channels 3/7) still bright after the bad-pixel filter? Per-channel noise, outlier rates, how many
rem outliers are NOT the quantized 0x7C words, low-bit signatures, jump sizes (bit 11?), BLR rows vs imaging rows, per-column rates.
rem BEFORE you double-click: BEAM OFF (dark-like, real electrons look like dots), filter ON (threshold as you like), then in the GUI arm
rem   1) one burst with stage raw_filtered (128 frames) and wait until it is written,
rem   2) one burst with stage raw (128 frames, same conditions) and wait until it is written  (optional but wanted: compares before/after).
rem Runs ON igx-daq2 (bursts are ~1 GB, not copied), about 3-6 min. Output -> band_<label>_results.txt (appears when it finishes).
rem Do NOT click inside this window while it runs (selection mode freezes it).
cd /d "%~dp0"
set LABEL=band
set /p LABEL=Label for this analysis (Enter for band, e.g. thr32): 
set MIN=30
set /p MIN=Use bursts written in the last how many minutes (Enter for 30): 
set TH=64
set /p TH=Outlier threshold in counts (Enter for 64): 
call :main > "%~dp0band_%LABEL%_results.txt" 2>&1
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/pc_tools"
scp -o BatchMode=yes band_analyze.py band_run.sh make_bad_pixel_mask.py igx-daq2:claude_work/pc_tools/
ssh -o BatchMode=yes igx-daq2 "sed -i 's/\r$//' ~/claude_work/pc_tools/band_run.sh; bash ~/claude_work/pc_tools/band_run.sh %LABEL% %MIN% %TH%"
exit /b
