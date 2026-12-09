set here [file dirname [file normalize [info script]]]
set invocation_dir [pwd]
cd $here
set build dual_weights
set flags "-ffp-contract=off"
if {[info exists ::env(QWEN_PREFILL8_WIDE)]} {
    set build $::env(QWEN_PREFILL8_WIDE)
    if {![regexp {^prefill8_(wide(_fabric)?|paired(_tight|_compact)?)$} $build]} {
        error "Unknown experimental Prefill build"
    }
    append flags " -DQWEN_PREFILL8_WIDE"
}
if {[string match "prefill8_paired*" $build]} {append flags " -DQWEN_PREFILL8_PAIRED"}
open_project -reset [file join $here $build]
set_top prefill_projection
add_files [file join $here prefill_projection.cpp] -cflags $flags
add_files -tb [file join $here projection_rtl_check.cpp] -cflags $flags
open_solution -reset solution -flow_target vivado
set_part xc7z020clg400-2
create_clock -period 8.000
source [file join $here .. .. tools hls_finish.tcl]
exit
