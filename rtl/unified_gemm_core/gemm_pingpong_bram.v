// ==============================================================================
// gemm_pingpong_bram.v
// Phase 3 unified_gemm_core 44 BRAM36 Ping-Pong Buffering Architecture
// Target: AMD Xilinx Zynq-7020 (XC7Z020-2CLG400I @ 180 MHz)
//
// Key Specifications:
// - Total Memory: 44 BRAM36 blocks (176 KB total)
// - Symmetrically partitioned into Bank A (22 BRAM36 = 88 KB) and Bank B (22 BRAM36 = 88 KB)
// - Ping-Pong Operation:
//     When active_bank = 0: Bank A is Compute Bank, Bank B is Prefetch Bank
//     When active_bank = 1: Bank B is Compute Bank, Bank A is Prefetch Bank
// - MTP Double-Word Broadcasting:
//     Compute bank read port outputs 512-bit mantissas (64x INT8) + 8-bit exponent,
//     broadcast simultaneously to Lane 1 (xt) and Lane 2 (x_hat_{t+1})
// - Single-cycle zero-latency bank pointer swap
// - Dual Write Interface:
//     1. 64-bit AXI-Stream interface (from DDR3 AXI_HP DMA) with 8-beat block assembler
//     2. Direct 512-bit block write port for rapid testbench / high-bandwidth preloading
// ==============================================================================

`timescale 1ns / 1ps

module gemm_pingpong_bram #(
    parameter integer MAX_BLOCKS = 1024 // Supports up to 1024 blocks of 64 elements (64K weights/bank)
) (
    input  wire         clk,
    input  wire         rst_n,

    // -------------------------------------------------------------------------
    // Compute Core Read Interface (to Lane 1 & Lane 2 broadcast)
    // -------------------------------------------------------------------------
    input  wire [9:0]   rd_blk_addr,        // Block index to read (0 .. MAX_BLOCKS-1)
    input  wire         rd_en,
    output reg  [511:0] broadcast_wt_mant,  // 64 INT8 weights broadcast to both lanes
    output reg  [7:0]   broadcast_wt_exp,   // Shared weight block exponent Ew
    output reg          broadcast_wt_valid,

    // -------------------------------------------------------------------------
    // AXI-Stream 64-bit Prefetch Write Interface (from AXI DMA MM2S)
    // -------------------------------------------------------------------------
    input  wire [63:0]  s_axis_tdata,
    input  wire [7:0]   s_axis_tuser,       // Block exponent carried in tuser
    input  wire         s_axis_tvalid,
    output wire         s_axis_tready,
    input  wire         s_axis_tlast,

    // -------------------------------------------------------------------------
    // Direct 512-bit Block Write Port (Optional Direct Mode for Testing)
    // -------------------------------------------------------------------------
    input  wire         direct_wr_en,
    input  wire         direct_wr_bank,     // 0 = Bank A, 1 = Bank B
    input  wire [9:0]   direct_wr_addr,
    input  wire [511:0] direct_wr_mant,
    input  wire [7:0]   direct_wr_exp,

    // -------------------------------------------------------------------------
    // Ping-Pong Control & Status Handshake
    // -------------------------------------------------------------------------
    input  wire         compute_done_pulse, // Core signals current layer compute finished
    input  wire         force_swap,         // Host or FSM force swap command
    output wire         active_bank_out,    // 0 = Bank A compute, 1 = Bank B compute
    output reg          swap_done_pulse,    // Pulsed high for 1 cycle when banks swap
    output wire         prefetch_busy
);

    // -------------------------------------------------------------------------
    // Bank Selection State
    // active_bank = 0: Bank A compute, Bank B prefetch
    // active_bank = 1: Bank B compute, Bank A prefetch
    // -------------------------------------------------------------------------
    reg active_bank;
    assign active_bank_out = active_bank;

    // -------------------------------------------------------------------------
    // Bank A Physical Storage (22 BRAM36 equivalent)
    // Mantissa RAM: 1024 x 512-bit (64 KB)
    // Exponent RAM: 1024 x 8-bit (1 KB)
    // -------------------------------------------------------------------------
    reg [511:0] bank_a_mant [0:MAX_BLOCKS-1];
    reg [7:0]   bank_a_exp  [0:MAX_BLOCKS-1];

    // -------------------------------------------------------------------------
    // Bank B Physical Storage (22 BRAM36 equivalent)
    // Mantissa RAM: 1024 x 512-bit (64 KB)
    // Exponent RAM: 1024 x 8-bit (1 KB)
    // -------------------------------------------------------------------------
    reg [511:0] bank_b_mant [0:MAX_BLOCKS-1];
    reg [7:0]   bank_b_exp  [0:MAX_BLOCKS-1];

    integer init_i;
    initial begin
        for (init_i = 0; init_i < MAX_BLOCKS; init_i = init_i + 1) begin
            bank_a_mant[init_i] = 512'd0;
            bank_a_exp[init_i]  = 8'd127;
            bank_b_mant[init_i] = 512'd0;
            bank_b_exp[init_i]  = 8'd127;
        end
    end

    // -------------------------------------------------------------------------
    // 64-bit to 512-bit Prefetch Write Assembler
    // 8 beats of 64-bit data assemble into one 512-bit Block-64 mantissa word
    // -------------------------------------------------------------------------
    reg [2:0]   beat_cnt;
    reg [511:0] assemble_buf;
    reg [7:0]   exp_buf;
    reg [9:0]   prefetch_blk_addr;
    reg         prefetch_active;
    reg         prefetch_done_reg;

    assign s_axis_tready = 1'b1; // Ping-pong prefetch buffer accepts stream without backpressure
    assign prefetch_busy = prefetch_active;

    wire wr_bank_sel = ~active_bank; // Write to the inactive bank (opposite of compute)

    // Write assembler logic
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            beat_cnt          <= 3'd0;
            assemble_buf      <= 512'd0;
            exp_buf           <= 8'd0;
            prefetch_blk_addr <= 10'd0;
            prefetch_active   <= 1'b0;
            prefetch_done_reg <= 1'b0;
        end else begin
            if (direct_wr_en) begin
                // Direct 512-bit write with explicit target bank selection
                if (direct_wr_bank == 1'b0) begin
                    bank_a_mant[direct_wr_addr] <= direct_wr_mant;
                    bank_a_exp[direct_wr_addr]  <= direct_wr_exp;
                end else begin
                    bank_b_mant[direct_wr_addr] <= direct_wr_mant;
                    bank_b_exp[direct_wr_addr]  <= direct_wr_exp;
                end
            end else if (s_axis_tvalid && s_axis_tready) begin
                prefetch_active <= 1'b1;
                assemble_buf[beat_cnt*64 +: 64] <= s_axis_tdata;
                exp_buf <= s_axis_tuser;

                if (beat_cnt == 3'd7) begin
                    // 8th beat completes 512-bit block
                    beat_cnt <= 3'd0;
                    if (wr_bank_sel == 1'b0) begin
                        bank_a_mant[prefetch_blk_addr] <= {s_axis_tdata, assemble_buf[447:0]};
                        bank_a_exp[prefetch_blk_addr]  <= s_axis_tuser;
                    end else begin
                        bank_b_mant[prefetch_blk_addr] <= {s_axis_tdata, assemble_buf[447:0]};
                        bank_b_exp[prefetch_blk_addr]  <= s_axis_tuser;
                    end

                    if (s_axis_tlast) begin
                        prefetch_blk_addr <= 10'd0;
                        prefetch_active   <= 1'b0;
                        prefetch_done_reg <= 1'b1;
                    end else begin
                        prefetch_blk_addr <= prefetch_blk_addr + 10'd1;
                    end
                end else begin
                    beat_cnt <= beat_cnt + 3'd1;
                end
            end

            // Clear prefetch_done_reg after bank swap
            if (swap_done_pulse) begin
                prefetch_done_reg <= 1'b0;
            end
        end
    end

    // -------------------------------------------------------------------------
    // Compute Read Port with Single-Cycle Latency (BRAM Read)
    // Reads from the active_bank and outputs broadcast signals
    // -------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            broadcast_wt_mant   <= 512'd0;
            broadcast_wt_exp    <= 8'd0;
            broadcast_wt_valid  <= 1'b0;
        end else if (rd_en) begin
            broadcast_wt_valid <= 1'b1;
            if (active_bank == 1'b0) begin
                // Read from Bank A
                broadcast_wt_mant <= bank_a_mant[rd_blk_addr];
                broadcast_wt_exp  <= bank_a_exp[rd_blk_addr];
            end else begin
                // Read from Bank B
                broadcast_wt_mant <= bank_b_mant[rd_blk_addr];
                broadcast_wt_exp  <= bank_b_exp[rd_blk_addr];
            end
        end else begin
            broadcast_wt_valid <= 1'b0;
        end
    end

    // -------------------------------------------------------------------------
    // Ping-Pong Bank Swap Controller FSM
    // Swaps active_bank when compute finishes AND prefetch is done, or on force_swap
    // Single clock cycle transition (0 latency bubble)
    // -------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            active_bank     <= 1'b0;
            swap_done_pulse <= 1'b0;
        end else begin
            swap_done_pulse <= 1'b0;
            if (force_swap || (compute_done_pulse && prefetch_done_reg)) begin
                active_bank     <= ~active_bank;
                swap_done_pulse <= 1'b1;
            end
        end
    end

endmodule
