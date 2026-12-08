@echo off
rem READ-ONLY: can this PC run Vivado / hw_server with a JTAG cable? OS, arch, RAM, disk, Xilinx installs, USB cable, network. Changes nothing. -> pc_vivado_results.txt
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0pc_vivado_check.ps1" > "%~dp0pc_vivado_results.txt" 2>&1
call "%~dp0update_from_drive.bat"
exit /b
