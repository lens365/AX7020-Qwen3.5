set here [file dirname [file normalize [info script]]]
set part xc7z020clg400-2
set build dual_weights
if {[info exists ::env(PREFILL_HLS_BUILD)]} {
    set build $::env(PREFILL_HLS_BUILD)
}
set repo [file join $here $build solution impl ip]
if {![file isfile [file join $repo component.xml]]} {
    error "Build the pipelined HLS IP before generating the AX7020 bitstream"
}
source [file join $here .. .. tools ps7_params.tcl]
set directory [file join $here hw]
if {[info exists ::env(PREFILL_VIVADO_DIR)]} {
    set directory $::env(PREFILL_VIVADO_DIR)
}
create_project prefill_hw $directory -part $part -force
set_property ip_repo_paths [list $repo] [current_project]
update_ip_catalog
add_files -norecurse [file join $here prefill_perf.v]
create_bd_design prefill_bd

create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7 ps7
set settings {}
set available [list_property [get_bd_cells ps7]]
foreach {k v} $ps7_params {
    if {[lsearch -exact $available CONFIG.$k] >= 0} {
        lappend settings CONFIG.$k $v
    }
}
set_property -dict $settings [get_bd_cells ps7]
set_property -dict {
    CONFIG.PCW_USE_M_AXI_GP0 1
    CONFIG.PCW_USE_S_AXI_HP0 1
    CONFIG.PCW_USE_S_AXI_HP1 0
    CONFIG.PCW_USE_S_AXI_HP2 1
    CONFIG.PCW_S_AXI_HP0_DATA_WIDTH 64
    CONFIG.PCW_S_AXI_HP2_DATA_WIDTH 64
    CONFIG.PCW_EN_CLK0_PORT 1
    CONFIG.PCW_EN_CLK1_PORT 1
    CONFIG.PCW_EN_RST0_PORT 1
    CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ 125.0
    CONFIG.PCW_FCLK1_PERIPHERAL_CLKSRC {ARM PLL}
    CONFIG.PCW_FPGA1_PERIPHERAL_FREQMHZ 166.666667
} [get_bd_cells ps7]
make_bd_intf_pins_external [get_bd_intf_pins ps7/DDR]
make_bd_intf_pins_external [get_bd_intf_pins ps7/FIXED_IO]

create_bd_cell -type ip -vlnv xilinx.com:hls:prefill_projection:1.0 projection
create_bd_cell -type module -reference prefill_perf performance
if {$build eq "verify8_final"} {
    set_property CONFIG.SIGNATURE [expr {0x50465238}] [get_bd_cells performance]
} elseif {[string match "prefill8_paired*" $build]} {
    set_property CONFIG.SIGNATURE [expr {0x50463850}] [get_bd_cells performance]
}
create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset reset0
create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant locked
set_property -dict {CONFIG.C_EXT_RESET_HIGH 0} [get_bd_cells reset0]
set_property -dict {CONFIG.CONST_WIDTH 1 CONFIG.CONST_VAL 1} [get_bd_cells locked]
foreach {name inputs} {control_bus 1 weight_bus 1 activations_bus 3} {
    create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect $name
    set_property -dict [list CONFIG.NUM_SI $inputs CONFIG.NUM_MI 1] [get_bd_cells $name]
}

set_property CONFIG.NUM_MI 2 [get_bd_cells control_bus]

foreach name {weight_bus activations_bus} {
    set_property CONFIG.NUM_CLKS 2 [get_bd_cells $name]
}

connect_bd_net [get_bd_pins ps7/FCLK_CLK0] [get_bd_pins reset0/slowest_sync_clk] \
    [get_bd_pins projection/ap_clk] [get_bd_pins performance/s_axi_aclk] [get_bd_pins ps7/M_AXI_GP0_ACLK] \
    [get_bd_pins control_bus/aclk] [get_bd_pins weight_bus/aclk] [get_bd_pins activations_bus/aclk]
connect_bd_net [get_bd_pins ps7/FCLK_CLK1] \
    [get_bd_pins ps7/S_AXI_HP0_ACLK] [get_bd_pins ps7/S_AXI_HP2_ACLK] \
    [get_bd_pins weight_bus/aclk1] [get_bd_pins activations_bus/aclk1]
connect_bd_net [get_bd_pins ps7/FCLK_RESET0_N] [get_bd_pins reset0/ext_reset_in]
connect_bd_net [get_bd_pins locked/dout] [get_bd_pins reset0/dcm_locked]
connect_bd_net [get_bd_pins reset0/peripheral_aresetn] [get_bd_pins projection/ap_rst_n] [get_bd_pins performance/s_axi_aresetn] \
    [get_bd_pins control_bus/aresetn] [get_bd_pins weight_bus/aresetn] [get_bd_pins activations_bus/aresetn]

foreach {master slave} {
    ps7/M_AXI_GP0 control_bus/S00_AXI
    control_bus/M00_AXI projection/s_axi_control
    control_bus/M01_AXI performance/S_AXI
    projection/m_axi_weights0 weight_bus/S00_AXI
    weight_bus/M00_AXI ps7/S_AXI_HP0
    projection/m_axi_inputs activations_bus/S00_AXI
    projection/m_axi_outputs activations_bus/S01_AXI
    projection/m_axi_weights2 activations_bus/S02_AXI
    activations_bus/M00_AXI ps7/S_AXI_HP2
} {
    connect_bd_intf_net [get_bd_intf_pins $master] [get_bd_intf_pins $slave]
}
foreach {port bus} {0 weight_bus/S00_AXI 2 activations_bus/S02_AXI} {
    foreach signal {ARVALID ARREADY RVALID RREADY} {
        connect_bd_net [get_bd_pins projection/m_axi_weights${port}_${signal}] \
            [get_bd_pins ${bus}_[string tolower $signal]] \
            [get_bd_pins performance/hp${port}_[string tolower $signal]]
    }
}
foreach signal {compute_active compute_active_ap_vld} {
    connect_bd_net [get_bd_pins projection/$signal] [get_bd_pins performance/$signal]
}
assign_bd_address -offset 0x43C30000 -range 0x1000 -target_address_space \
    [get_bd_addr_spaces ps7/Data] [get_bd_addr_segs -of_objects [get_bd_intf_pins performance/S_AXI]]
set control [get_bd_addr_segs -of_objects [get_bd_intf_pins projection/s_axi_control]]
assign_bd_address -offset 0x43C20000 -range 0x10000 -target_address_space \
    [get_bd_addr_spaces ps7/Data] $control
assign_bd_address
validate_bd_design
foreach {path width hz} {
    projection/m_axi_weights0 128 125000000
    projection/m_axi_weights2 128 125000000
    ps7/S_AXI_HP0 64 166666667
    ps7/S_AXI_HP2 64 166666667
} {
    set interface [get_bd_intf_pins $path]
    set actual_width [get_property CONFIG.DATA_WIDTH $interface]
    set actual_hz [get_property CONFIG.FREQ_HZ $interface]
    puts "PREFILL_AXI $path width=$actual_width frequency=$actual_hz"
    if {$actual_width != $width || abs($actual_hz - $hz) > 1000} {
        error "Unexpected AXI width or clock on $path"
    }
}
save_bd_design

set bd [get_files prefill_bd.bd]
add_files [make_wrapper -files $bd -top]
set_property top prefill_bd_wrapper [current_fileset]
update_compile_order -fileset sources_1
if {[info exists ::env(PREFILL_SCRIPTS_ONLY)]} {
    launch_runs impl_1 -to_step write_bitstream -scripts_only
    exit
}
launch_runs impl_1 -to_step write_bitstream -jobs 2
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} {
    error "AX7020 implementation failed"
}
open_run impl_1
report_utilization -file [file join $here prefill_board_utilization.rpt]
report_timing_summary -file [file join $here prefill_board_timing.rpt]
set setup_slack [get_property SLACK [get_timing_paths -delay_type max -max_paths 1]]
set hold_slack [get_property SLACK [get_timing_paths -delay_type min -max_paths 1]]
puts "PREFILL_BOARD_WNS $setup_slack WHS $hold_slack"
if {$setup_slack < 0 || $hold_slack < 0} {
    error "AX7020 bitstream missed setup or hold timing"
}
write_hw_platform -fixed -include_bit -force [file join $here prefill_ax7020.xsa]


