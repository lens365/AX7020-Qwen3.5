// ==============================================================================
// unified_gemm_core.v
// Phase 3 Master unified_gemm_core Top-Level Module
// Target: AMD Xilinx Zynq-7020 (XC7Z020-2CLG400I @ 180 MHz)
//
// Key Architectural Features:
// 1. 128 DSP48E1 INT8xINT8 MAC Array:
//    - Lane 1: 64 DSP48E1s for Context Token xt
//    - Lane 2: 64 DSP48E1s for MTP Candidate Token \hat{x}_{t+1}
// 2. 22-bit Zero-Overflow Accumulator Architecture:
//    - Computes \sum_{i=0}^{63} M_{x,i} M_{w,i}
//    - Mathematical Zero-Overflow Guarantee: 64 * 128 * 128 = 2^20 < 2^21 - 1
//    - Single-cycle block exponent merger: E_block = Ex + Ew - 254
//    - Barrel-shift normalizer with rounding & saturation to 16-bit fixed point
// 3. MTP Double-Word Broadcasting:
//    - Single weight stream W fetched from Ping-Pong BRAM
//    - Broadcast simultaneously to Lane 1 and Lane 2, doubling arithmetic intensity to 4.63 FLOP/Byte
// 4. 44 BRAM36 Ping-Pong Buffering Architecture:
//    - Bank A (22 BRAM36 = 88 KB) for compute
//    - Bank B (22 BRAM36 = 88 KB) for AXI DMA prefetch from AXI_HP SoA layout
//    - Single-cycle 0-latency bank pointer swap
// 5. Control Interface:
//    - AXI4-Lite slave with registers:
//      0x00=AP_CTRL, 0x10=WEIGHT_BASE_ADDR_L, 0x14=WEIGHT_BASE_ADDR_H,
//      0x1C=DIM_K, 0x24=DIM_N, 0x2C=MODE
// ==============================================================================

`timescale 1ns / 1ps

module unified_gemm_core #(
    parameter integer C_S_AXI_DATA_WIDTH = 32,
    parameter integer C_S_AXI_ADDR_WIDTH = 6,
    parameter integer BLOCK_SIZE         = 64
) (
    // Clock and Reset
    input  wire                               clk,
    input  wire                               rst_n,

    // -------------------------------------------------------------------------
    // AXI4-Lite Slave Control Interface (s_axi_control @ 0x43C10000)
    // -------------------------------------------------------------------------
    input  wire [C_S_AXI_ADDR_WIDTH-1:0]     s_axi_control_awaddr,
    input  wire                              s_axi_control_awvalid,
    output wire                              s_axi_control_awready,
    input  wire [C_S_AXI_DATA_WIDTH-1:0]     s_axi_control_wdata,
    input  wire [(C_S_AXI_DATA_WIDTH/8)-1:0] s_axi_control_wstrb,
    input  wire                              s_axi_control_wvalid,
    output wire                              s_axi_control_wready,
    output wire [1:0]                        s_axi_control_bresp,
    output wire                              s_axi_control_bvalid,
    input  wire                              s_axi_control_bready,
    input  wire [C_S_AXI_ADDR_WIDTH-1:0]     s_axi_control_araddr,
    input  wire                              s_axi_control_arvalid,
    output wire                              s_axi_control_arready,
    output wire [C_S_AXI_DATA_WIDTH-1:0]     s_axi_control_rdata,
    output wire [1:0]                        s_axi_control_rresp,
    output wire                              s_axi_control_rvalid,
    input  wire                              s_axi_control_rready,

    // -------------------------------------------------------------------------
    // AXI4-Stream Weight Prefetch Interface (s_axis_weight from AXI_HP DMA)
    // 64-bit SoA stream: 8 beats of mantissas + packed exponents
    // -------------------------------------------------------------------------
    input  wire [63:0]                       s_axis_weight_tdata,
    input  wire [7:0]                        s_axis_weight_tuser,
    input  wire                              s_axis_weight_tvalid,
    output wire                              s_axis_weight_tready,
    input  wire                              s_axis_weight_tlast,

    // -------------------------------------------------------------------------
    // Direct Weight Write Port (for Rapid Preloading / Standalone TB)
    // -------------------------------------------------------------------------
    input  wire                              direct_wt_wr_en,
    input  wire                              direct_wt_wr_bank, // 0 = Bank A, 1 = Bank B
    input  wire [9:0]                        direct_wt_wr_addr,
    input  wire [511:0]                      direct_wt_wr_mant,
    input  wire [7:0]                        direct_wt_wr_exp,

    // -------------------------------------------------------------------------
    // AXI4-Stream Dual-Token Activation Input (s_axis_act)
    // 128-bit: [63:0]=Token 1 Mantissas, [127:64]=Token 2 Mantissas
    // tuser[15:0]: [7:0]=Token 1 Exponent Ex1, [15:8]=Token 2 Exponent Ex2
    // -------------------------------------------------------------------------
    input  wire [127:0]                      s_axis_act_tdata,
    input  wire [15:0]                       s_axis_act_tuser,
    input  wire                              s_axis_act_tvalid,
    output wire                              s_axis_act_tready,
    input  wire                              s_axis_act_tlast,

    // -------------------------------------------------------------------------
    // Direct Activation Inputs (for Direct Single-Cycle Ingestion / TB)
    // -------------------------------------------------------------------------
    input  wire                              direct_act_en,
    input  wire [511:0]                      direct_act_tok1_mant,
    input  wire [511:0]                      direct_act_tok2_mant,
    input  wire [7:0]                        direct_act_tok1_exp,
    input  wire [7:0]                        direct_act_tok2_exp,

    // -------------------------------------------------------------------------
    // AXI4-Stream Dual-Token Calculation Output (m_axis_gemm_out)
    // 128-bit: [15:0]=Token 1 Result, [79:64]=Token 2 Result
    // -------------------------------------------------------------------------
    output reg  [127:0]                      m_axis_gemm_out_tdata,
    output reg                               m_axis_gemm_out_tvalid,
    input  wire                              m_axis_gemm_out_tready,
    output reg                               m_axis_gemm_out_tlast,

    // -------------------------------------------------------------------------
    // Direct Probe Outputs (for Bit-Accurate Verification & Monitoring)
    // -------------------------------------------------------------------------
    output wire signed [15:0]                tok1_norm_out,
    output wire signed [15:0]                tok2_norm_out,
    output wire signed [21:0]                tok1_accum_22bit,
    output wire signed [21:0]                tok2_accum_22bit,
    output wire signed [9:0]                 tok1_exp_block,
    output wire signed [9:0]                 tok2_exp_block,
    output wire                              lane_out_valid,
    output wire                              active_bank_id,
    output wire                              interrupt
);

    // -------------------------------------------------------------------------
    // Control & Status Signals from AXI4-Lite
    // -------------------------------------------------------------------------
    wire        ap_start;
    reg         ap_done_reg;
    reg         ap_idle_reg;
    wire        ap_ready;
    wire [31:0] weight_base_addr_l;
    wire [31:0] weight_base_addr_h;
    wire [31:0] dim_k;
    wire [31:0] dim_n;
    wire [31:0] mode_reg;
    wire        bank_swap_req;

    wire mtp_dual_token_en = mode_reg[0]; // 1 = dual-token broadcast, 0 = single-token
    wire mode_q2_14        = mode_reg[1]; // 1 = Q2.14, 0 = Q4.12

    assign ap_ready = ap_idle_reg;

    gemm_axi_lite_ctrl #(
        .C_S_AXI_DATA_WIDTH(C_S_AXI_DATA_WIDTH),
        .C_S_AXI_ADDR_WIDTH(C_S_AXI_ADDR_WIDTH)
    ) u_axi_lite_ctrl (
        .clk               (clk),
        .rst_n             (rst_n),
        .s_axi_awaddr      (s_axi_control_awaddr),
        .s_axi_awvalid     (s_axi_control_awvalid),
        .s_axi_awready     (s_axi_control_awready),
        .s_axi_wdata       (s_axi_control_wdata),
        .s_axi_wstrb       (s_axi_control_wstrb),
        .s_axi_wvalid      (s_axi_control_wvalid),
        .s_axi_wready      (s_axi_control_wready),
        .s_axi_bresp       (s_axi_control_bresp),
        .s_axi_bvalid      (s_axi_control_bvalid),
        .s_axi_bready      (s_axi_control_bready),
        .s_axi_araddr      (s_axi_control_araddr),
        .s_axi_arvalid     (s_axi_control_arvalid),
        .s_axi_arready     (s_axi_control_arready),
        .s_axi_rdata       (s_axi_control_rdata),
        .s_axi_rresp       (s_axi_control_rresp),
        .s_axi_rvalid      (s_axi_control_rvalid),
        .s_axi_rready      (s_axi_control_rready),
        .ap_start          (ap_start),
        .ap_done           (ap_done_reg),
        .ap_idle           (ap_idle_reg),
        .ap_ready          (ap_ready),
        .weight_base_addr_l(weight_base_addr_l),
        .weight_base_addr_h(weight_base_addr_h),
        .dim_k             (dim_k),
        .dim_n             (dim_n),
        .mode_reg          (mode_reg),
        .bank_swap_req     (bank_swap_req),
        .interrupt         (interrupt)
    );

    // -------------------------------------------------------------------------
    // 44 BRAM36 Ping-Pong Buffers & MTP Double-Word Broadcast
    // -------------------------------------------------------------------------
    reg  [9:0]   bram_rd_addr;
    reg          bram_rd_en;
    wire [511:0] broadcast_wt_mant;
    wire [7:0]   broadcast_wt_exp;
    wire         broadcast_wt_valid;
    wire         swap_done_pulse;
    wire         prefetch_busy;
    reg          compute_done_pulse;

    gemm_pingpong_bram u_pingpong_bram (
        .clk               (clk),
        .rst_n             (rst_n),
        .rd_blk_addr       (bram_rd_addr),
        .rd_en             (bram_rd_en),
        .broadcast_wt_mant (broadcast_wt_mant),
        .broadcast_wt_exp  (broadcast_wt_exp),
        .broadcast_wt_valid(broadcast_wt_valid),
        .s_axis_tdata      (s_axis_weight_tdata),
        .s_axis_tuser      (s_axis_weight_tuser),
        .s_axis_tvalid     (s_axis_weight_tvalid),
        .s_axis_tready     (s_axis_weight_tready),
        .s_axis_tlast      (s_axis_weight_tlast),
        .direct_wr_en      (direct_wt_wr_en),
        .direct_wr_bank    (direct_wt_wr_bank),
        .direct_wr_addr    (direct_wt_wr_addr),
        .direct_wr_mant    (direct_wt_wr_mant),
        .direct_wr_exp     (direct_wt_wr_exp),
        .compute_done_pulse(compute_done_pulse),
        .force_swap        (bank_swap_req),
        .active_bank_out   (active_bank_id),
        .swap_done_pulse   (swap_done_pulse),
        .prefetch_busy     (prefetch_busy)
    );

    // -------------------------------------------------------------------------
    // Activation Stream Ingestion & Beat Assembler
    // 8 beats of 128-bit data assemble into 512 bits for Token 1 and Token 2
    // -------------------------------------------------------------------------
    reg [2:0]   act_beat_cnt;
    reg [511:0] act_buf_tok1;
    reg [511:0] act_buf_tok2;
    reg [7:0]   exp_buf_tok1;
    reg [7:0]   exp_buf_tok2;
    reg         act_block_valid;

    assign s_axis_act_tready = 1'b1;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            act_beat_cnt    <= 3'd0;
            act_buf_tok1    <= 512'd0;
            act_buf_tok2    <= 512'd0;
            exp_buf_tok1    <= 8'd0;
            exp_buf_tok2    <= 8'd0;
            act_block_valid <= 1'b0;
        end else begin
            act_block_valid <= 1'b0;
            if (direct_act_en) begin
                act_buf_tok1    <= direct_act_tok1_mant;
                act_buf_tok2    <= direct_act_tok2_mant;
                exp_buf_tok1    <= direct_act_tok1_exp;
                exp_buf_tok2    <= direct_act_tok2_exp;
                act_block_valid <= 1'b1;
            end else if (s_axis_act_tvalid && s_axis_act_tready) begin
                act_buf_tok1[act_beat_cnt*64 +: 64] <= s_axis_act_tdata[63:0];
                act_buf_tok2[act_beat_cnt*64 +: 64] <= s_axis_act_tdata[127:64];
                exp_buf_tok1 <= s_axis_act_tuser[7:0];
                exp_buf_tok2 <= s_axis_act_tuser[15:8];

                if (act_beat_cnt == 3'd7) begin
                    act_beat_cnt    <= 3'd0;
                    act_block_valid <= 1'b1;
                end else begin
                    act_beat_cnt <= act_beat_cnt + 3'd1;
                end
            end
        end
    end

    // -------------------------------------------------------------------------
    // Main Compute Control FSM
    // Coordinates BRAM weight reads and MAC array streaming
    // -------------------------------------------------------------------------
    localparam ST_IDLE    = 3'd0;
    localparam ST_READ_WT = 3'd1;
    localparam ST_COMPUTE = 3'd2;
    localparam ST_DRAIN   = 3'd3;
    localparam ST_DONE    = 3'd4;

    reg [2:0]  state;
    reg [9:0]  curr_block_idx;
    reg [9:0]  total_blocks;
    reg [3:0]  drain_cnt;

    // Registers to latch activation inputs for synchronous MAC execution
    reg [511:0] reg_tok1_mant;
    reg [511:0] reg_tok2_mant;
    reg [7:0]   reg_tok1_exp;
    reg [7:0]   reg_tok2_exp;
    reg         lane_input_valid;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state              <= ST_IDLE;
            ap_idle_reg        <= 1'b1;
            ap_done_reg        <= 1'b0;
            compute_done_pulse <= 1'b0;
            bram_rd_addr       <= 10'd0;
            bram_rd_en         <= 1'b0;
            curr_block_idx     <= 10'd0;
            total_blocks       <= 10'd1;
            drain_cnt          <= 4'd0;
            reg_tok1_mant      <= 512'd0;
            reg_tok2_mant      <= 512'd0;
            reg_tok1_exp       <= 8'd0;
            reg_tok2_exp       <= 8'd0;
            lane_input_valid   <= 1'b0;
        end else begin
            compute_done_pulse <= 1'b0;
            lane_input_valid   <= 1'b0;

            case (state)
                ST_IDLE: begin
                    ap_idle_reg  <= 1'b1;
                    ap_done_reg  <= 1'b0;
                    bram_rd_en   <= 1'b0;
                    bram_rd_addr <= 10'd0;

                    if (ap_start || direct_act_en || act_block_valid) begin
                        ap_idle_reg    <= 1'b0;
                        curr_block_idx <= 10'd0;
                        // total_blocks = (DIM_K / 64) * DIM_N
                        total_blocks   <= (dim_k[9:6] == 4'd0) ? 10'd1 : dim_k[9:6];

                        // Latch activation inputs directly if direct_act_en is high
                        if (direct_act_en) begin
                            reg_tok1_mant  <= direct_act_tok1_mant;
                            reg_tok2_mant  <= direct_act_tok2_mant;
                            reg_tok1_exp   <= direct_act_tok1_exp;
                            reg_tok2_exp   <= direct_act_tok2_exp;
                        end else begin
                            reg_tok1_mant  <= act_buf_tok1;
                            reg_tok2_mant  <= act_buf_tok2;
                            reg_tok1_exp   <= exp_buf_tok1;
                            reg_tok2_exp   <= exp_buf_tok2;
                        end

                        // Trigger BRAM read for first weight block
                        bram_rd_addr   <= 10'd0;
                        bram_rd_en     <= 1'b1;
                        state          <= ST_READ_WT;
                    end
                end

                ST_READ_WT: begin
                    // BRAM has 1 cycle read latency; weights available next cycle
                    bram_rd_en <= 1'b0;
                    state      <= ST_COMPUTE;
                end

                ST_COMPUTE: begin
                    // Weights are now valid from BRAM; fire MAC array
                    lane_input_valid <= 1'b1;

                    if (curr_block_idx + 10'd1 < total_blocks) begin
                        curr_block_idx <= curr_block_idx + 10'd1;
                        bram_rd_addr   <= curr_block_idx + 10'd1;
                        bram_rd_en     <= 1'b1;
                        state          <= ST_READ_WT;
                    end else begin
                        drain_cnt <= 4'd10; // Wait for 7-stage MAC + 2-stage normalizer pipeline
                        state     <= ST_DRAIN;
                    end
                end

                ST_DRAIN: begin
                    if (drain_cnt > 4'd0) begin
                        drain_cnt <= drain_cnt - 4'd1;
                    end else begin
                        state <= ST_DONE;
                    end
                end

                ST_DONE: begin
                    ap_done_reg        <= 1'b1;
                    ap_idle_reg        <= 1'b1;
                    compute_done_pulse <= 1'b1;
                    state              <= ST_IDLE;
                end
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // Lane 1: Context Token xt (64 DSP48E1 INT8xINT8 MACs)
    // -------------------------------------------------------------------------
    wire [21:0] lane1_accum_raw;
    wire [9:0]  lane1_exp_raw;
    wire        lane1_valid_raw;

    gemm_mac_lane #(
        .BLOCK_SIZE(BLOCK_SIZE)
    ) u_mac_lane_1 (
        .clk              (clk),
        .rst_n            (rst_n),
        .lane_en          (1'b1),
        .act_mantissa_in  (reg_tok1_mant),
        .wt_mantissa_in   (broadcast_wt_mant), // Broadcast weights
        .act_exp_in       (reg_tok1_exp),
        .wt_exp_in        (broadcast_wt_exp),  // Broadcast exponent
        .in_valid         (lane_input_valid),
        .in_ready         (),
        .accum_out        (lane1_accum_raw),
        .exp_block_out    (lane1_exp_raw),
        .out_valid        (lane1_valid_raw)
    );

    // -------------------------------------------------------------------------
    // Lane 2: MTP Speculative Token \hat{x}_{t+1} (64 DSP48E1 INT8xINT8 MACs)
    // Clock-gated / disabled when mtp_dual_token_en = 0
    // -------------------------------------------------------------------------
    wire [21:0] lane2_accum_raw;
    wire [9:0]  lane2_exp_raw;
    wire        lane2_valid_raw;

    gemm_mac_lane #(
        .BLOCK_SIZE(BLOCK_SIZE)
    ) u_mac_lane_2 (
        .clk              (clk),
        .rst_n            (rst_n),
        .lane_en          (mtp_dual_token_en),
        .act_mantissa_in  (reg_tok2_mant),
        .wt_mantissa_in   (broadcast_wt_mant), // Same weight broadcast!
        .act_exp_in       (reg_tok2_exp),
        .wt_exp_in        (broadcast_wt_exp),  // Same exponent broadcast!
        .in_valid         (lane_input_valid && mtp_dual_token_en),
        .in_ready         (),
        .accum_out        (lane2_accum_raw),
        .exp_block_out    (lane2_exp_raw),
        .out_valid        (lane2_valid_raw)
    );

    // -------------------------------------------------------------------------
    // Lane 1 & Lane 2 Barrel-Shift Normalizers
    // -------------------------------------------------------------------------
    wire signed [15:0] norm1_out;
    wire               norm1_valid;

    gemm_normalizer u_normalizer_1 (
        .clk          (clk),
        .rst_n        (rst_n),
        .norm_en      (1'b1),
        .mode_q2_14   (mode_q2_14),
        .accum_in     (lane1_accum_raw),
        .exp_block_in (lane1_exp_raw),
        .in_valid     (lane1_valid_raw),
        .norm_out     (norm1_out),
        .out_valid    (norm1_valid)
    );

    wire signed [15:0] norm2_out;
    wire               norm2_valid;

    gemm_normalizer u_normalizer_2 (
        .clk          (clk),
        .rst_n        (rst_n),
        .norm_en      (mtp_dual_token_en),
        .mode_q2_14   (mode_q2_14),
        .accum_in     (lane2_accum_raw),
        .exp_block_in (lane2_exp_raw),
        .in_valid     (lane2_valid_raw),
        .norm_out     (norm2_out),
        .out_valid    (norm2_valid)
    );

    // Assign direct probe outputs
    assign tok1_norm_out    = norm1_out;
    assign tok2_norm_out    = norm2_out;
    assign tok1_accum_22bit = lane1_accum_raw;
    assign tok2_accum_22bit = lane2_accum_raw;
    assign tok1_exp_block   = lane1_exp_raw;
    assign tok2_exp_block   = lane2_exp_raw;
    assign lane_out_valid   = norm1_valid;

    // -------------------------------------------------------------------------
    // AXI4-Stream Output Driver
    // Interleaves / packs Dual-Token projection results into m_axis_gemm_out
    // -------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            m_axis_gemm_out_tdata  <= 128'd0;
            m_axis_gemm_out_tvalid <= 1'b0;
            m_axis_gemm_out_tlast  <= 1'b0;
        end else begin
            if (norm1_valid) begin
                m_axis_gemm_out_tvalid <= 1'b1;
                m_axis_gemm_out_tlast  <= (curr_block_idx == total_blocks);
                m_axis_gemm_out_tdata  <= {
                    48'd0, norm2_out, // High 64-bit contains Token 2 result
                    48'd0, norm1_out  // Low 64-bit contains Token 1 result
                };
            end else if (m_axis_gemm_out_tready && m_axis_gemm_out_tvalid) begin
                m_axis_gemm_out_tvalid <= 1'b0;
                m_axis_gemm_out_tlast  <= 1'b0;
            end
        end
    end

endmodule
