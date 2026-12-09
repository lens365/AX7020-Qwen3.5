set here [file dirname [file normalize [info script]]]
set invocation_dir [pwd]
cd $here
open_project -reset [file join $here decode_prj]
set_top decode_gemv
add_files [file join $here decode_gemv.cpp] -cflags "-ffp-contract=off"
add_files -tb [file join $here decode_gemv_test.cpp] -cflags "-ffp-contract=off"
open_solution -reset solution -flow_target vivado
set_part xc7z020clg400-2
create_clock -period 10.000
source [file join $here .. tools hls_finish.tcl]
exit
