// ==============================================================================
// gemm_mac_lane.v
// Phase 3 unified_gemm_core 64-MAC INT8xINT8 Compute Lane
// Target: AMD Xilinx Zynq-7020 (XC7Z020-2CLG400I @ 180 MHz)
//
// Key Specifications:
// - 64 parallel DSP48E1 INT8xINT8 signed multipliers (infers DSP48E1 primitives)
// - 6-stage pipelined binary adder tree producing 22-bit signed accumulator
// - Mathematical Zero-Overflow Guarantee:
//     64 * (+16384) = +1,048,576 = +2^20
//     64 * (-16256) = -1,040,384 > -2^20
//     Accumulator dynamic range: [-2^21, +2^21 - 1] = [-2,097,152, +2,097,151]
//     Exactly 1 full sign guard bit, strict zero overflow guaranteed.
// - Pipeline latency: 1 (multiplier) + 6 (adder tree) = 7 clock cycles
// - Pipeline throughput: II = 1 (1 block of 64 MACs per cycle)
// ==============================================================================

`timescale 1ns / 1ps

module gemm_mac_lane #(
    parameter integer BLOCK_SIZE = 64
) (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        lane_en,

    // Block-64 INT8 Mantissas: 64 elements * 8 bits = 512 bits
    input  wire [511:0] act_mantissa_in,   // 64 signed INT8 activations
    input  wire [511:0] wt_mantissa_in,    // 64 signed INT8 weights (broadcast)

    // Block Exponents (8-bit unsigned, bias 127)
    input  wire [7:0]   act_exp_in,        // Ex
    input  wire [7:0]   wt_exp_in,         // Ew

    // Handshake
    input  wire         in_valid,
    output wire         in_ready,

    // Output 22-bit Accumulator & Exponent
    output reg  [21:0]  accum_out,         // Signed 22-bit mantissa sum
    output reg  [9:0]   exp_block_out,     // Signed 10-bit block exponent (Ex + Ew - 254)
    output reg          out_valid
);

    assign in_ready = 1'b1; // Fully pipelined II=1, always ready when enabled

    // --------------------------------------------------------------------------
    // Unpack 512-bit input buses into 64 signed INT8 signals
    // --------------------------------------------------------------------------
    wire signed [7:0] act_m [0:BLOCK_SIZE-1];
    wire signed [7:0] wt_m  [0:BLOCK_SIZE-1];

    genvar g;
    generate
        for (g = 0; g < BLOCK_SIZE; g = g + 1) begin : gen_unpack
            assign act_m[g] = $signed(act_mantissa_in[g*8 +: 8]);
            assign wt_m[g]  = $signed(wt_mantissa_in[g*8 +: 8]);
        end
    endgenerate

    // --------------------------------------------------------------------------
    // Stage 0: 64x INT8xINT8 Multipliers (maps to DSP48E1 slices)
    // Dynamic range of single product: [-16,256, +16,384] -> 16-bit signed
    // --------------------------------------------------------------------------
    (* use_dsp = "yes" *) reg signed [15:0] prod_s0 [0:BLOCK_SIZE-1];
    reg [7:0] act_exp_s0;
    reg [7:0] wt_exp_s0;
    reg       val_s0;

    integer i0;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            val_s0     <= 1'b0;
            act_exp_s0 <= 8'd0;
            wt_exp_s0  <= 8'd0;
            for (i0 = 0; i0 < BLOCK_SIZE; i0 = i0 + 1) begin
                prod_s0[i0] <= 16'sd0;
            end
        end else if (lane_en) begin
            val_s0     <= in_valid;
            act_exp_s0 <= act_exp_in;
            wt_exp_s0  <= wt_exp_in;
            for (i0 = 0; i0 < BLOCK_SIZE; i0 = i0 + 1) begin
                prod_s0[i0] <= act_m[i0] * wt_m[i0];
            end
        end
    end

    // --------------------------------------------------------------------------
    // Stage 1: 32 Pairwise Adders (16-bit + 16-bit -> 17-bit signed)
    // Max: +32,768, Min: -32,512
    // --------------------------------------------------------------------------
    reg signed [16:0] sum_s1 [0:31];
    reg [7:0] act_exp_s1;
    reg [7:0] wt_exp_s1;
    reg       val_s1;

    integer i1;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            val_s1     <= 1'b0;
            act_exp_s1 <= 8'd0;
            wt_exp_s1  <= 8'd0;
            for (i1 = 0; i1 < 32; i1 = i1 + 1) begin
                sum_s1[i1] <= 17'sd0;
            end
        end else if (lane_en) begin
            val_s1     <= val_s0;
            act_exp_s1 <= act_exp_s0;
            wt_exp_s1  <= wt_exp_s0;
            for (i1 = 0; i1 < 32; i1 = i1 + 1) begin
                sum_s1[i1] <= $signed(prod_s0[2*i1]) + $signed(prod_s0[2*i1 + 1]);
            end
        end
    end

    // --------------------------------------------------------------------------
    // Stage 2: 16 Pairwise Adders (17-bit + 17-bit -> 18-bit signed)
    // Max: +65,536, Min: -65,024
    // --------------------------------------------------------------------------
    reg signed [17:0] sum_s2 [0:15];
    reg [7:0] act_exp_s2;
    reg [7:0] wt_exp_s2;
    reg       val_s2;

    integer i2;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            val_s2     <= 1'b0;
            act_exp_s2 <= 8'd0;
            wt_exp_s2  <= 8'd0;
            for (i2 = 0; i2 < 16; i2 = i2 + 1) begin
                sum_s2[i2] <= 18'sd0;
            end
        end else if (lane_en) begin
            val_s2     <= val_s1;
            act_exp_s2 <= act_exp_s1;
            wt_exp_s2  <= wt_exp_s1;
            for (i2 = 0; i2 < 16; i2 = i2 + 1) begin
                sum_s2[i2] <= $signed(sum_s1[2*i2]) + $signed(sum_s1[2*i2 + 1]);
            end
        end
    end

    // --------------------------------------------------------------------------
    // Stage 3: 8 Pairwise Adders (18-bit + 18-bit -> 19-bit signed)
    // Max: +131,072, Min: -130,048
    // --------------------------------------------------------------------------
    reg signed [18:0] sum_s3 [0:7];
    reg [7:0] act_exp_s3;
    reg [7:0] wt_exp_s3;
    reg       val_s3;

    integer i3;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            val_s3     <= 1'b0;
            act_exp_s3 <= 8'd0;
            wt_exp_s3  <= 8'd0;
            for (i3 = 0; i3 < 8; i3 = i3 + 1) begin
                sum_s3[i3] <= 19'sd0;
            end
        end else if (lane_en) begin
            val_s3     <= val_s2;
            act_exp_s3 <= act_exp_s2;
            wt_exp_s3  <= wt_exp_s2;
            for (i3 = 0; i3 < 8; i3 = i3 + 1) begin
                sum_s3[i3] <= $signed(sum_s2[2*i3]) + $signed(sum_s2[2*i3 + 1]);
            end
        end
    end

    // --------------------------------------------------------------------------
    // Stage 4: 4 Pairwise Adders (19-bit + 19-bit -> 20-bit signed)
    // Max: +262,144, Min: -260,096
    // --------------------------------------------------------------------------
    reg signed [19:0] sum_s4 [0:3];
    reg [7:0] act_exp_s4;
    reg [7:0] wt_exp_s4;
    reg       val_s4;

    integer i4;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            val_s4     <= 1'b0;
            act_exp_s4 <= 8'd0;
            wt_exp_s4  <= 8'd0;
            for (i4 = 0; i4 < 4; i4 = i4 + 1) begin
                sum_s4[i4] <= 20'sd0;
            end
        end else if (lane_en) begin
            val_s4     <= val_s3;
            act_exp_s4 <= act_exp_s3;
            wt_exp_s4  <= wt_exp_s3;
            for (i4 = 0; i4 < 4; i4 = i4 + 1) begin
                sum_s4[i4] <= $signed(sum_s3[2*i4]) + $signed(sum_s3[2*i4 + 1]);
            end
        end
    end

    // --------------------------------------------------------------------------
    // Stage 5: 2 Pairwise Adders (20-bit + 20-bit -> 21-bit signed)
    // Max: +524,288, Min: -520,192
    // --------------------------------------------------------------------------
    reg signed [20:0] sum_s5 [0:1];
    reg [7:0] act_exp_s5;
    reg [7:0] wt_exp_s5;
    reg       val_s5;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            val_s5     <= 1'b0;
            act_exp_s5 <= 8'd0;
            wt_exp_s5  <= 8'd0;
            sum_s5[0]  <= 21'sd0;
            sum_s5[1]  <= 21'sd0;
        end else if (lane_en) begin
            val_s5     <= val_s4;
            act_exp_s5 <= act_exp_s4;
            wt_exp_s5  <= wt_exp_s4;
            sum_s5[0]  <= $signed(sum_s4[0]) + $signed(sum_s4[1]);
            sum_s5[1]  <= $signed(sum_s4[2]) + $signed(sum_s4[3]);
        end
    end

    // --------------------------------------------------------------------------
    // Stage 6: Final 22-Bit Accumulator + Block Exponent Calculation
    // Max: +1,048,576 (= +2^20), Min: -1,040,384 (> -2^20)
    // Range of 22-bit signed: [-2,097,152, +2,097,151]
    // Mathematical zero-overflow guaranteed (1-bit headroom).
    // E_block = Ex + Ew - 254 (10-bit signed)
    // --------------------------------------------------------------------------
    wire signed [9:0] exp_block_calc = $signed({2'b00, act_exp_s5}) +
                                       $signed({2'b00, wt_exp_s5}) - 10'sd254;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid     <= 1'b0;
            accum_out     <= 22'sd0;
            exp_block_out <= 10'sd0;
        end else if (lane_en) begin
            out_valid     <= val_s5;
            accum_out     <= $signed(sum_s5[0]) + $signed(sum_s5[1]);
            exp_block_out <= exp_block_calc;
        end
    end

endmodule
