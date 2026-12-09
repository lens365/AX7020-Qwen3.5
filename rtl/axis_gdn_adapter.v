// ==============================================================================
// axis_gdn_adapter.v
// Zero-latency AXI4-Stream adapter between gdn_inplace_state_core and AXI DMA S2MM
// Function:
//   - Extracts TLAST from bit 16 of gdn_inplace_state_core output
//   - Formats 16-bit Q2.14 payload into 32-bit word with zero-padding on upper bits
//   - Drives TKEEP = 4'b1111 for standard 32-bit AXI DMA S2MM engine
// ==============================================================================
`timescale 1ns / 1ps

module axis_gdn_adapter #(
    parameter integer DATA_WIDTH = 32
) (
    input  wire        clk,
    input  wire        rst_n,

    // Slave AXI-Stream interface (from gdn_inplace_state_core m_axis_out)
    input  wire [31:0] s_axis_tdata,
    input  wire        s_axis_tvalid,
    output wire        s_axis_tready,

    // Master AXI-Stream interface (to AXI DMA S_AXIS_S2MM)
    output wire [31:0] m_axis_tdata,
    output wire [3:0]  m_axis_tkeep,
    output wire        m_axis_tvalid,
    input  wire        m_axis_tready,
    output wire        m_axis_tlast
);

    // Pass through handshakes directly (0 cycle latency)
    assign s_axis_tready = m_axis_tready;
    assign m_axis_tvalid = s_axis_tvalid;

    // Bit 16 is out_pkt.last in gdn_inplace_state_core
    assign m_axis_tlast  = s_axis_tdata[16];

    // Payload: lower 16-bit is Q2.14 fixed-point result, upper 16-bit zero-padded
    assign m_axis_tdata  = {16'h0000, s_axis_tdata[15:0]};

    // Full 32-bit byte enables
    assign m_axis_tkeep  = 4'b1111;

endmodule
