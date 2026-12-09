set_param general.maxThreads 4
set here [file dirname [file normalize [info script]]]
set placed [file join $here hw prefill_hw.runs impl_1 prefill_bd_wrapper_placed.dcp]
if {[llength $argv] > 0} {set placed [lindex $argv 0]}
open_checkpoint $placed
set old [get_clocks clk_fpga_0]
set pins [get_pins [get_property SOURCE_PINS $old]]
if {[llength $pins] != 1} {error "Expected one FCLK0 source pin"}
create_clock -name clk_fpga_0 -period 8.000 $pins
set fsm_enable [get_nets -quiet prefill_bd_i/projection/inst/ap_CS_fsm_state1]
if {[llength $fsm_enable] == 1} {
    phys_opt_design -force_replication_on_nets $fsm_enable
}
phys_opt_design -directive AggressiveExplore
route_design -directive Explore
report_timing_summary -file decode125_timing.rpt
report_utilization -file decode125_utilization.rpt
report_route_status -file decode125_route.rpt
set setup [get_property SLACK [get_timing_paths -delay_type max -max_paths 1]]
set hold [get_property SLACK [get_timing_paths -delay_type min -max_paths 1]]
puts "DECODE_125_SETUP $setup HOLD $hold"
if {$setup <= 0 || $hold <= 0} {error "Decode 125 MHz setup or hold violation"}
write_checkpoint -force decode125_routed.dcp
write_bitstream -force decode125.bit
