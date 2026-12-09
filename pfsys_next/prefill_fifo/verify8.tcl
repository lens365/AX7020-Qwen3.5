set here [file dirname [file normalize [info script]]]
set invocation_dir [pwd]
cd $here
open_project -reset [file join $here verify8_final]
set_top prefill_projection
add_files [file join $here prefill_projection.cpp] -cflags "-DQWEN_VERIFY8 -ffp-contract=off"
add_files -tb [file join $here projection_rtl_check.cpp] -cflags "-DQWEN_VERIFY8 -ffp-contract=off"
open_solution -reset solution -flow_target vivado
set_part xc7z020clg400-2
create_clock -period 8.000
source [file join $here .. .. tools hls_finish.tcl]
exit
