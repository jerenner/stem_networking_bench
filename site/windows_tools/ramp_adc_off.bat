@echo off
rem WRITES to the camera head ADCs: ramp test pattern OFF (dsh adc write all all 0x02 0x0000), then you MUST resync the ADCs:
rem GUI FPGA tab -> Full bring-up (power-cycle box UNticked). Skipping the resync can leave the links unsynced.
rem Same transport as ramp_adc_on.bat (you type the camera password at the ssh prompt; never stored or logged). -> ramp_adc_off_results.txt
cd /d "%~dp0"
echo About to send:  dsh adc write all all 0x02 0x0000   to the camera head 192.168.111.90 (ADC ramp pattern OFF).
choice /c YN /m "Send it now"
if errorlevel 2 (echo Cancelled, nothing sent. & pause & exit /b 1)
call :main > "%~dp0ramp_adc_off_results.txt" 2>&1
type "%~dp0ramp_adc_off_results.txt"
echo.
echo NEXT: GUI -^> FPGA tab -^> Full bring-up (power cycle box UNticked) to resync the ADCs.
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% === ramp OFF
(echo dsh adc write all all 0x02 0x0000) | ssh -o HostKeyAlgorithms=+ssh-rsa -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 root@192.168.111.90
echo ssh exit code %errorlevel%
exit /b
