# JTAG-load build10d (x4) into the SLAVE board only, from the open Vivado Hardware Manager. Run via Tools > Run Tcl Script
# (or: source <path>). RAM only: flash is NOT touched; a power cycle reverts the board to whatever its flash does.
# Guards: only target Digilent/210249B06C0C (= slave cable), device must not report programmed (the refresh message must say DONE status = 0), DNA (if readable)
# must be the slave's 40020000019676084D108285. Files next to this script: slave_10d_x4.bit / .ltx
set here [file dirname [file normalize [info script]]]
set bit  [file join $here slave_10d_x4.bit]
set ltx  [file join $here slave_10d_x4.ltx]
if {![file exists $bit] || [file size $bit] != 63565935} { puts "ABORT: bit file missing or wrong size ([expr {[file exists $bit] ? [file size $bit] : -1}], expected 63565935)"; return }
if {![file exists $ltx] || [file size $ltx] != 139008}   { puts "ABORT: ltx file missing or wrong size, expected 139008"; return }
if {[llength [get_hw_servers]] == 0} { open_hw_manager; connect_hw_server }
set tgt [get_hw_targets -quiet *210249B06C0C]
if {[llength $tgt] != 1} { puts "ABORT: target 210249B06C0C not found (targets: [get_hw_targets])"; return }
catch {open_hw_target $tgt}
current_hw_target $tgt
set dev [lindex [get_hw_devices -of_objects $tgt] 0]
current_hw_device $dev
refresh_hw_device -update_hw_probes false $dev
if {![catch {get_property PROGRAM.IS_DONE $dev} isdone] && $isdone} { puts "ABORT: $dev is already programmed - not touching it"; return }
set dna ""
catch {set dna [get_property REGISTER.EFUSE.FUSE_DNA $dev]}
puts "target=$tgt device=$dev DNA=$dna"
if {$dna ne "" && [string trim $dna 0] ne "" && $dna ne "40020000019676084D108285"} { puts "ABORT: DNA is not the slave's"; return }
puts "PROGRAM START [clock format [clock seconds] -format %T]"
set_property PROBES.FILE $ltx $dev
set_property FULL_PROBES.FILE $ltx $dev
set_property PROGRAM.FILE $bit $dev
program_hw_devices $dev
refresh_hw_device $dev
puts "PROGRAM DONE [clock format [clock seconds] -format %T] ILAs=[llength [get_hw_ilas -quiet]]"
