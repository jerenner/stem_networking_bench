#!/bin/bash
# Read-only check: can this IGX machine run Vivado / hw_server, and is a JTAG cable visible?
# Run ON the IGX:   bash check_igx_vivado.sh
# Or from a machine that can reach it:   ssh igx-daq2 bash -s < check_igx_vivado.sh
# Changes nothing. Prints a verdict at the end.

echo "== host: $(hostname)"
ARCH=$(uname -m); echo "arch: $ARCH"
. /etc/os-release 2>/dev/null; echo "os: $PRETTY_NAME"
echo "kernel: $(uname -r)"
echo "cpus: $(nproc)   $(free -g | awk '/Mem:/{print "ram_GB: "$2}')"
echo "disk free (GB): / $(df -BG --output=avail / | tail -1 | tr -dc 0-9)   /home $(df -BG --output=avail /home 2>/dev/null | tail -1 | tr -dc 0-9)"

echo; echo "== Vivado / Vitis / hw_server already installed?"
FOUND=""
for p in /opt/Xilinx /opt/xilinx /tools/Xilinx /usr/local/Xilinx /home/*/xilinx* /home/*/Xilinx*; do
  [ -d "$p" ] && { echo "dir: $p"; FOUND=1; }
done
for b in vivado hw_server xsdb xsct program_flash openFPGALoader openocd djtag; do
  w=$(command -v $b 2>/dev/null); [ -n "$w" ] && echo "bin: $b -> $w"
done

echo; echo "== JTAG cable visible on USB? (Digilent 0x0403:6010 FTDI / Xilinx 0x03fd)"
if command -v lsusb >/dev/null; then
  lsusb | grep -i -E '0403:|03fd:|digilent|xilinx|ftdi' || echo "none of FTDI/Digilent/Xilinx found"
  echo "-- all USB devices:"; lsusb
else
  echo "lsusb not installed (apt install usbutils)"
fi
ls -l /dev/ttyUSB* /dev/bus/usb 2>/dev/null | head

echo; echo "== network: can IGX reach the HTG boards' network / any hw_server?"
for ip in 192.168.1.128 192.168.1.129; do
  ping -c1 -W1 $ip >/dev/null 2>&1 && echo "ping $ip: ok" || echo "ping $ip: no reply"
done

echo; echo "== other prerequisites"
command -v docker >/dev/null && echo "docker: yes (x86 emulation via qemu-user? $(ls /proc/sys/fs/binfmt_misc 2>/dev/null | grep -i x86 || echo no))" || echo "docker: no"
command -v qemu-x86_64-static >/dev/null && echo "qemu-x86_64-static: yes" || echo "qemu-x86_64-static: no"

echo; echo "== VERDICT"
if [ "$ARCH" = "x86_64" ]; then
  echo "x86_64: Vivado 2025.2 Lab/hardware manager can run here (needs ~25 GB for Lab edition, X libs; batch mode ok)."
else
  echo "$ARCH is not x86_64: AMD ships Vivado/hw_server for x86_64 Linux/Windows only, so native Vivado will NOT run."
  echo "Options: (a) openFPGALoader/openocd (open source, aarch64 builds exist) + USB cable on the IGX;"
  echo "         (b) cable on any x86 machine running hw_server, Vivado elsewhere connects over TCP 3121;"
  echo "         (c) x86 emulation (qemu-user) is possible but slow/unsupported for JTAG USB drivers."
fi
[ -z "$FOUND" ] && echo "No Xilinx install found on this host."
