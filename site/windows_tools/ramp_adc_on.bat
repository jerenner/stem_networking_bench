@echo off
rem WRITES to the camera head ADCs: turns the ADS52J90 RAMP test pattern ON (dsh adc write all all 0x02 0x0380; register 0x04 untouched).
rem The images become ramps until you restore with ramp_adc_off.bat + a resync (GUI Full bring-up, power-cycle box UNticked).
rem Sends one line over ssh to root@192.168.111.90 (works whether or not anyone is logged in there). The camera password is typed by you
rem at the ssh prompt (nothing shows); it is never stored, echoed or logged.  Result -> ramp_adc_on_results.txt
cd /d "%~dp0"
echo About to send:  dsh adc write all all 0x02 0x0380   to the camera head 192.168.111.90 (ADC ramp pattern ON).
choice /c YN /m "Send it now"
if errorlevel 2 (echo Cancelled, nothing sent. & pause & exit /b 1)
call :main > "%~dp0ramp_adc_on_results.txt" 2>&1
type "%~dp0ramp_adc_on_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% === ramp ON
(echo dsh adc write all all 0x02 0x0380) | ssh -o HostKeyAlgorithms=+ssh-rsa -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 root@192.168.111.90
echo ssh exit code %errorlevel%
exit /b
