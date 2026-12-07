@echo off
rem Tests the NEW image stem_daqiri:bpf (BAD-PIXEL FILTER) on igx-daq2:
rem   1. correctness: replays your newest raw rx0 burst through the receiver with the filter on and compares the raw_filtered burst BIT FOR BIT with the CPU
rem      reference; the unfiltered raw burst must equal the input; raw_filtered is refused when the filter is disabled
rem   2. speed (only when the production receiver is STOPPED): maximum rate, filter off vs on
rem Part 1 does not need the NIC and can run while production runs (it uses a little GPU for a few seconds). INTERACTIVE: type the daquser sudo password. ~5 min.
cd /d "%~dp0"
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/bpftest"
scp -o BatchMode=yes "%~dp0igx_bpf_test_remote.sh" "%~dp0compare_bad_pixel_burst.py" "%~dp0bad_pixel_filter_ref.py" "%~dp0make_bad_pixel_mask.py" igx-daq2:claude_work/bpftest/
ssh -t igx-daq2 "sed -i 's/\r$//' ~/claude_work/bpftest/*.sh ~/claude_work/bpftest/*.py; bash ~/claude_work/bpftest/igx_bpf_test_remote.sh"
ssh -o BatchMode=yes igx-daq2 "cp $(ls -t ~/claude_work/bpftest/test_*.log | head -1) ~/claude_work/bpftest/latest.log"
scp -o BatchMode=yes igx-daq2:claude_work/bpftest/latest.log "%~dp0igx_bpf_test_results.txt"
call "%~dp0update_from_drive.bat"
