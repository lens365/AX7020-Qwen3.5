// ==============================================================================
// gemm_normalizer.v
// Phase 3 unified_gemm_core Block Exponent Barrel-Shift Normalizer
// Target: AMD Xilinx Zynq-7020 (XC7Z020-2CLG400I @ 180 MHz)
//
// Key Specifications:
// - Takes 22-bit mantissa sum S and 10-bit block exponent E_block = Ex + Ew - 254
// - Net scaling: S * 2^(E_block + FRAC_BITS)
// - Supports Q4.12 (FRAC_BITS=12) and Q2.14 (FRAC_BITS=14) output modes
// - Single/dual-cycle pipelined barrel shifter with round-to-nearest and saturation
// - Output: 16-bit signed fixed-point clamped to [-32768, +32767]
// - Pipeline throughput: II = 1
// ==============================================================================

`timescale 1ns / 1ps

module gemm_normalizer #(
    parameter integer DEFAULT_FRAC_BITS = 12 // Default Q4.12
) (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        norm_en,

    // Mode: 0 = Q4.12 (FRAC_BITS=12), 1 = Q2.14 (FRAC_BITS=14)
    input  wire        mode_q2_14,

    // Inputs from MAC Lane
    input  wire signed [21:0] accum_in,       // 22-bit signed mantissa sum
    input  wire signed [9:0]  exp_block_in,   // 10-bit signed block exponent
    input  wire               in_valid,

    // Output normalized fixed-point
    output reg  signed [15:0] norm_out,       // 16-bit signed output
    output reg                out_valid
);

    // --------------------------------------------------------------------------
    // Stage 1: Shift amount calculation and barrel shift with rounding
    // --------------------------------------------------------------------------
    wire signed [4:0] frac_bits = mode_q2_14 ? 5'sd14 : 5'sd12;
    wire signed [10:0] net_shift = $signed(exp_block_in) + $signed({6'b0, frac_bits});

    reg signed [37:0] shifted_s1;
    reg               is_sat_pos_s1;
    reg               is_sat_neg_s1;
    reg               val_s1;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            val_s1        <= 1'b0;
            shifted_s1    <= 38'sd0;
            is_sat_pos_s1 <= 1'b0;
            is_sat_neg_s1 <= 1'b0;
        end else if (norm_en) begin
            val_s1 <= in_valid;

            if (in_valid) begin
                if (net_shift >= 11'sd16) begin
                    // Definite saturation if non-zero
                    if (accum_in > 22'sd0) begin
                        is_sat_pos_s1 <= 1'b1;
                        is_sat_neg_s1 <= 1'b0;
                        shifted_s1    <= 38'sd32767;
                    end else if (accum_in < 22'sd0) begin
                        is_sat_pos_s1 <= 1'b0;
                        is_sat_neg_s1 <= 1'b1;
                        shifted_s1    <= -38'sd32768;
                    end else begin
                        is_sat_pos_s1 <= 1'b0;
                        is_sat_neg_s1 <= 1'b0;
                        shifted_s1    <= 38'sd0;
                    end
                end else if (net_shift >= 11'sd0) begin
                    // Left shift by net_shift [0 .. 15]
                    is_sat_pos_s1 <= 1'b0;
                    is_sat_neg_s1 <= 1'b0;
                    shifted_s1    <= {{16{accum_in[21]}}, accum_in} <<< net_shift[3:0];
                end else begin
                    // Right shift by (-net_shift) with rounding
                    is_sat_pos_s1 <= 1'b0;
                    is_sat_neg_s1 <= 1'b0;
                    if ((-net_shift) >= 11'sd23) begin
                        // Complete underflow
                        shifted_s1 <= 38'sd0;
                    end else begin
                        // Round-to-nearest: add half LSB (1 << (rshift - 1)) then right shift
                        shifted_s1 <= ($signed({{16{accum_in[21]}}, accum_in}) + 
                                       ($signed(38'sd1) <<< ((-net_shift) - 11'sd1))) >>> (-net_shift);
                    end
                end
            end else begin
                is_sat_pos_s1 <= 1'b0;
                is_sat_neg_s1 <= 1'b0;
                shifted_s1    <= 38'sd0;
            end
        end
    end

    // --------------------------------------------------------------------------
    // Stage 2: Final 16-bit Saturation Clamping [-32768, +32767]
    // --------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            norm_out  <= 16'sd0;
            out_valid <= 1'b0;
        end else if (norm_en) begin
            out_valid <= val_s1;
            if (val_s1) begin
                if (is_sat_pos_s1 || shifted_s1 > 38'sd32767) begin
                    norm_out <= 16'sh7FFF; // Saturate to +32767
                end else if (is_sat_neg_s1 || shifted_s1 < -38'sd32768) begin
                    norm_out <= 16'sh8000; // Saturate to -32768
                end else begin
                    norm_out <= shifted_s1[15:0];
                end
            end else begin
                norm_out <= 16'sd0;
            end
        end
    end

endmodule
