// ==============================================================================
// gemm_axi_lite_ctrl.v
// Phase 3 unified_gemm_core AXI4-Lite Slave Control Interface
// Target: AMD Xilinx Zynq-7020 (XC7Z020-2CLG400I @ 180 MHz)
//
// Register Map:
//   0x00 : AP_CTRL
//          bit 0  - AP_START (R/W, self-clearing or cleared on start accept)
//          bit 1  - AP_DONE  (R/COR, asserted on calculation finish)
//          bit 2  - AP_IDLE  (R, 1 when engine is idle)
//          bit 3  - AP_READY (R, 1 when engine can accept next start)
//          bit 7  - AUTO_RESTART (R/W)
//   0x04 : GIER (Global Interrupt Enable, bit 0)
//   0x08 : IP_IER (IP Interrupt Enable, bit 0 = done interrupt enable)
//   0x0C : IP_ISR (IP Interrupt Status, bit 0 = done interrupt, write-1-to-clear)
//   0x10 : WEIGHT_BASE_ADDR_L (R/W, lower 32-bit DDR3 physical address)
//   0x14 : WEIGHT_BASE_ADDR_H (R/W, upper 32-bit DDR3 physical address, 0 on Zynq-7020)
//   0x1C : DIM_K (R/W, feature dimension K, e.g., 64, 1024)
//   0x24 : DIM_N (R/W, output dimension N, e.g., 64, 3584, 8192)
//   0x2C : MODE (R/W)
//          bit 0 - MTP Dual-Token Broadcast Enable (1 = dual-token, 0 = single-token)
//          bit 1 - Fixed-Point Output Format (0 = Q4.12, 1 = Q2.14)
//          bit 2 - Ping-Pong Bank Swap Trigger (W1P)
// ==============================================================================

`timescale 1ns / 1ps

module gemm_axi_lite_ctrl #(
    parameter integer C_S_AXI_DATA_WIDTH = 32,
    parameter integer C_S_AXI_ADDR_WIDTH = 6
) (
    input  wire                          clk,
    input  wire                          rst_n,

    // AXI4-Lite Write Address Channel
    input  wire [C_S_AXI_ADDR_WIDTH-1:0] s_axi_awaddr,
    input  wire                          s_axi_awvalid,
    output reg                           s_axi_awready,

    // AXI4-Lite Write Data Channel
    input  wire [C_S_AXI_DATA_WIDTH-1:0] s_axi_wdata,
    input  wire [(C_S_AXI_DATA_WIDTH/8)-1:0] s_axi_wstrb,
    input  wire                          s_axi_wvalid,
    output reg                           s_axi_wready,

    // AXI4-Lite Write Response Channel
    output reg  [1:0]                    s_axi_bresp,
    output reg                           s_axi_bvalid,
    input  wire                          s_axi_bready,

    // AXI4-Lite Read Address Channel
    input  wire [C_S_AXI_ADDR_WIDTH-1:0] s_axi_araddr,
    input  wire                          s_axi_arvalid,
    output reg                           s_axi_arready,

    // AXI4-Lite Read Data Channel
    output reg  [C_S_AXI_DATA_WIDTH-1:0] s_axi_rdata,
    output reg  [1:0]                    s_axi_rresp,
    output reg                           s_axi_rvalid,
    input  wire                          s_axi_rready,

    // Core Control Signals
    output wire                          ap_start,
    input  wire                          ap_done,
    input  wire                          ap_idle,
    input  wire                          ap_ready,
    output wire [31:0]                   weight_base_addr_l,
    output wire [31:0]                   weight_base_addr_h,
    output wire [31:0]                   dim_k,
    output wire [31:0]                   dim_n,
    output wire [31:0]                   mode_reg,
    output reg                           bank_swap_req,
    output wire                          interrupt
);

    // -------------------------------------------------------------------------
    // Internal Registers
    // -------------------------------------------------------------------------
    reg        reg_ap_start;
    reg        reg_ap_done;
    reg        reg_auto_restart;
    reg        reg_gier;
    reg        reg_ip_ier;
    reg        reg_ip_isr;
    reg [31:0] reg_weight_base_l;
    reg [31:0] reg_weight_base_h;
    reg [31:0] reg_dim_k;
    reg [31:0] reg_dim_n;
    reg [31:0] reg_mode;

    assign ap_start           = reg_ap_start;
    assign weight_base_addr_l = reg_weight_base_l;
    assign weight_base_addr_h = reg_weight_base_h;
    assign dim_k              = reg_dim_k;
    assign dim_n              = reg_dim_n;
    assign mode_reg           = reg_mode;
    assign interrupt          = reg_gier && reg_ip_ier && reg_ip_isr;

    // -------------------------------------------------------------------------
    // Write State Machine
    // -------------------------------------------------------------------------
    localparam WR_IDLE = 2'd0;
    localparam WR_DATA = 2'd1;
    localparam WR_RESP = 2'd2;

    reg [1:0] wr_state;
    reg [C_S_AXI_ADDR_WIDTH-1:0] wr_addr;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_state          <= WR_IDLE;
            s_axi_awready     <= 1'b0;
            s_axi_wready      <= 1'b0;
            s_axi_bvalid      <= 1'b0;
            s_axi_bresp       <= 2'b00;
            wr_addr           <= 6'd0;
            reg_ap_start      <= 1'b0;
            reg_auto_restart  <= 1'b0;
            reg_gier          <= 1'b0;
            reg_ip_ier        <= 1'b0;
            reg_ip_isr        <= 1'b0;
            reg_weight_base_l <= 32'h1000_0000; // UG585 non-zero DDR3 address baseline
            reg_weight_base_h <= 32'h0000_0000;
            reg_dim_k         <= 32'd64;
            reg_dim_n         <= 32'd64;
            reg_mode          <= 32'h0000_0001; // Default MTP dual-token broadcast enabled
            bank_swap_req     <= 1'b0;
        end else begin
            bank_swap_req <= 1'b0; // Single cycle strobe

            // Auto-clear ap_start once accepted
            if (ap_ready && reg_ap_start) begin
                if (!reg_auto_restart) begin
                    reg_ap_start <= 1'b0;
                end
            end

            // Capture ap_done pulse
            if (ap_done) begin
                reg_ap_done <= 1'b1;
                reg_ip_isr  <= 1'b1;
            end

            case (wr_state)
                WR_IDLE: begin
                    if (s_axi_awvalid) begin
                        wr_addr       <= s_axi_awaddr;
                        s_axi_awready <= 1'b1;
                        if (s_axi_wvalid) begin
                            s_axi_wready <= 1'b1;
                            s_axi_bvalid <= 1'b1;
                            s_axi_bresp  <= 2'b00;
                            wr_state     <= WR_RESP;
                            
                            // Apply write to targeted register
                            case (s_axi_awaddr[5:0])
                                6'h00: begin // AP_CTRL
                                    if (s_axi_wstrb[0]) begin
                                        reg_ap_start     <= s_axi_wdata[0];
                                        reg_auto_restart <= s_axi_wdata[7];
                                    end
                                    if (s_axi_wdata[1]) begin
                                        reg_ap_done <= 1'b0; // Write 1 to clear
                                    end
                                end
                                6'h04: begin // GIER
                                    if (s_axi_wstrb[0]) reg_gier <= s_axi_wdata[0];
                                end
                                6'h08: begin // IP_IER
                                    if (s_axi_wstrb[0]) reg_ip_ier <= s_axi_wdata[0];
                                end
                                6'h0C: begin // IP_ISR
                                    if (s_axi_wdata[0]) reg_ip_isr <= 1'b0; // Write 1 to clear
                                end
                                6'h10: begin // WEIGHT_BASE_ADDR_L
                                    if (s_axi_wstrb[0]) reg_weight_base_l[7:0]   <= s_axi_wdata[7:0];
                                    if (s_axi_wstrb[1]) reg_weight_base_l[15:8]  <= s_axi_wdata[15:8];
                                    if (s_axi_wstrb[2]) reg_weight_base_l[23:16] <= s_axi_wdata[23:16];
                                    if (s_axi_wstrb[3]) reg_weight_base_l[31:24] <= s_axi_wdata[31:24];
                                end
                                6'h14: begin // WEIGHT_BASE_ADDR_H
                                    if (s_axi_wstrb[0]) reg_weight_base_h[7:0]   <= s_axi_wdata[7:0];
                                    if (s_axi_wstrb[1]) reg_weight_base_h[15:8]  <= s_axi_wdata[15:8];
                                    if (s_axi_wstrb[2]) reg_weight_base_h[23:16] <= s_axi_wdata[23:16];
                                    if (s_axi_wstrb[3]) reg_weight_base_h[31:24] <= s_axi_wdata[31:24];
                                end
                                6'h1C: begin // DIM_K
                                    if (s_axi_wstrb[0]) reg_dim_k[7:0]   <= s_axi_wdata[7:0];
                                    if (s_axi_wstrb[1]) reg_dim_k[15:8]  <= s_axi_wdata[15:8];
                                    if (s_axi_wstrb[2]) reg_dim_k[23:16] <= s_axi_wdata[23:16];
                                    if (s_axi_wstrb[3]) reg_dim_k[31:24] <= s_axi_wdata[31:24];
                                end
                                6'h24: begin // DIM_N
                                    if (s_axi_wstrb[0]) reg_dim_n[7:0]   <= s_axi_wdata[7:0];
                                    if (s_axi_wstrb[1]) reg_dim_n[15:8]  <= s_axi_wdata[15:8];
                                    if (s_axi_wstrb[2]) reg_dim_n[23:16] <= s_axi_wdata[23:16];
                                    if (s_axi_wstrb[3]) reg_dim_n[31:24] <= s_axi_wdata[31:24];
                                end
                                6'h2C: begin // MODE
                                    if (s_axi_wstrb[0]) begin
                                        reg_mode[7:0] <= s_axi_wdata[7:0];
                                        if (s_axi_wdata[2]) bank_swap_req <= 1'b1;
                                    end
                                    if (s_axi_wstrb[1]) reg_mode[15:8]  <= s_axi_wdata[15:8];
                                    if (s_axi_wstrb[2]) reg_mode[23:16] <= s_axi_wdata[23:16];
                                    if (s_axi_wstrb[3]) reg_mode[31:24] <= s_axi_wdata[31:24];
                                end
                                default: ;
                            endcase
                        end else begin
                            wr_state <= WR_DATA;
                        end
                    end
                end

                WR_DATA: begin
                    s_axi_awready <= 1'b0;
                    if (s_axi_wvalid) begin
                        s_axi_wready <= 1'b1;
                        s_axi_bvalid <= 1'b1;
                        s_axi_bresp  <= 2'b00;
                        wr_state     <= WR_RESP;
                        
                        case (wr_addr[5:0])
                            6'h00: begin
                                if (s_axi_wstrb[0]) begin
                                    reg_ap_start     <= s_axi_wdata[0];
                                    reg_auto_restart <= s_axi_wdata[7];
                                end
                                if (s_axi_wdata[1]) reg_ap_done <= 1'b0;
                            end
                            6'h04: if (s_axi_wstrb[0]) reg_gier <= s_axi_wdata[0];
                            6'h08: if (s_axi_wstrb[0]) reg_ip_ier <= s_axi_wdata[0];
                            6'h0C: if (s_axi_wdata[0]) reg_ip_isr <= 1'b0;
                            6'h10: begin
                                if (s_axi_wstrb[0]) reg_weight_base_l[7:0]   <= s_axi_wdata[7:0];
                                if (s_axi_wstrb[1]) reg_weight_base_l[15:8]  <= s_axi_wdata[15:8];
                                if (s_axi_wstrb[2]) reg_weight_base_l[23:16] <= s_axi_wdata[23:16];
                                if (s_axi_wstrb[3]) reg_weight_base_l[31:24] <= s_axi_wdata[31:24];
                            end
                            6'h14: begin
                                if (s_axi_wstrb[0]) reg_weight_base_h[7:0]   <= s_axi_wdata[7:0];
                                if (s_axi_wstrb[1]) reg_weight_base_h[15:8]  <= s_axi_wdata[15:8];
                                if (s_axi_wstrb[2]) reg_weight_base_h[23:16] <= s_axi_wdata[23:16];
                                if (s_axi_wstrb[3]) reg_weight_base_h[31:24] <= s_axi_wdata[31:24];
                            end
                            6'h1C: begin
                                if (s_axi_wstrb[0]) reg_dim_k[7:0]   <= s_axi_wdata[7:0];
                                if (s_axi_wstrb[1]) reg_dim_k[15:8]  <= s_axi_wdata[15:8];
                                if (s_axi_wstrb[2]) reg_dim_k[23:16] <= s_axi_wdata[23:16];
                                if (s_axi_wstrb[3]) reg_dim_k[31:24] <= s_axi_wdata[31:24];
                            end
                            6'h24: begin
                                if (s_axi_wstrb[0]) reg_dim_n[7:0]   <= s_axi_wdata[7:0];
                                if (s_axi_wstrb[1]) reg_dim_n[15:8]  <= s_axi_wdata[15:8];
                                if (s_axi_wstrb[2]) reg_dim_n[23:16] <= s_axi_wdata[23:16];
                                if (s_axi_wstrb[3]) reg_dim_n[31:24] <= s_axi_wdata[31:24];
                            end
                            6'h2C: begin
                                if (s_axi_wstrb[0]) begin
                                    reg_mode[7:0] <= s_axi_wdata[7:0];
                                    if (s_axi_wdata[2]) bank_swap_req <= 1'b1;
                                end
                                if (s_axi_wstrb[1]) reg_mode[15:8]  <= s_axi_wdata[15:8];
                                if (s_axi_wstrb[2]) reg_mode[23:16] <= s_axi_wdata[23:16];
                                if (s_axi_wstrb[3]) reg_mode[31:24] <= s_axi_wdata[31:24];
                            end
                            default: ;
                        endcase
                    end
                end

                WR_RESP: begin
                    s_axi_awready <= 1'b0;
                    s_axi_wready  <= 1'b0;
                    if (s_axi_bvalid && s_axi_bready) begin
                        s_axi_bvalid <= 1'b0;
                        wr_state     <= WR_IDLE;
                    end
                end
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // Read State Machine
    // -------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s_axi_arready <= 1'b0;
            s_axi_rvalid  <= 1'b0;
            s_axi_rresp   <= 2'b00;
            s_axi_rdata   <= 32'd0;
            reg_ap_done   <= 1'b0;
        end else begin
            if (s_axi_arvalid && !s_axi_arready) begin
                s_axi_arready <= 1'b1;
                s_axi_rvalid  <= 1'b1;
                s_axi_rresp   <= 2'b00;

                case (s_axi_araddr[5:0])
                    6'h00: begin // AP_CTRL
                        s_axi_rdata <= {24'd0, reg_auto_restart, 3'd0, ap_ready, ap_idle, reg_ap_done, reg_ap_start};
                        reg_ap_done <= 1'b0; // Clear on read
                    end
                    6'h04: s_axi_rdata <= {31'd0, reg_gier};
                    6'h08: s_axi_rdata <= {31'd0, reg_ip_ier};
                    6'h0C: s_axi_rdata <= {31'd0, reg_ip_isr};
                    6'h10: s_axi_rdata <= reg_weight_base_l;
                    6'h14: s_axi_rdata <= reg_weight_base_h;
                    6'h1C: s_axi_rdata <= reg_dim_k;
                    6'h24: s_axi_rdata <= reg_dim_n;
                    6'h2C: s_axi_rdata <= reg_mode;
                    default: s_axi_rdata <= 32'hDEAD_BEEF;
                endcase
            end else begin
                s_axi_arready <= 1'b0;
                if (s_axi_rready && s_axi_rvalid) begin
                    s_axi_rvalid <= 1'b0;
                end
            end
        end
    end

endmodule
