# Optional simulation reads real weights. A plain build only makes the IP.
set check ""
if {[info exists ::env(AX7020_HLS_CHECK)]} {
    set check $::env(AX7020_HLS_CHECK)
}
if {$check ni {"" csim cosim}} {
    error "AX7020_HLS_CHECK must be csim or cosim"
}
if {$check ne ""} {
    set release [file dirname [file dirname [file normalize [info script]]]]
    set weights [file join $release artifacts qwen35_weights_64k.bin]
    if {[info exists ::env(AX7020_WEIGHTS)]} {
        set weights [file normalize [file join $invocation_dir $::env(AX7020_WEIGHTS)]]
    }
    if {![file isfile $weights]} {
        error "Missing export $weights. Set AX7020_WEIGHTS to the staged weights file."
    }
    set test_args [list $weights]
    csim_design -argv $test_args
}
if {$check eq "csim"} {return}

csynth_design
if {$check eq "cosim"} {
    set opts [list -rtl verilog -tool xsim -argv $test_args]
    if {[info exists ::env(AX7020_HLS_LINKER)]} {
        lappend opts -ldflags "--ld-path=$::env(AX7020_HLS_LINKER)"
    }
    cosim_design {*}$opts
}
export_design -format ip_catalog
