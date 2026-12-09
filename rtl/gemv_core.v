// gemv_core.v -- BFP8 块点积引擎（6 级流水），支持片上反量化与整行累加。
//
// 接口极简：只有一对 AXI4-Stream，没有任何 AXI-Lite。
// 配置信息用流的第一个 beat 传（header）。
//
// 流格式（一次 GEMV）：
//   1) header  1 beat   : bits[15:0]  = x_beats
//                         bits[23:16] = beats_per_row - 1
//                         bits[30:24] = exp_beats_per_row - 1
//                         bit[31]     = dequant_en (1: 启用片上 2^(e-134) 移位与行累加输出成品 y[m];
//                                                   0: 兼容旧模式输出每块原始 int32 点积)
//   2) x       x_beats  : 每 beat 8 个 int16（128-bit）
//   3) 若 dequant_en == 1:
//        每行开头: exp_beats 拍指数 (每 beat 16 个 uint8 指数)
//        紧接着:   beats_per_row 拍权重 (每 beat 16 个 int8)
//      若 dequant_en == 0:
//        仅权重流 (每 beat 16 个 int8)，最后一拍 s_axis_tlast=1
//
// 输出：
//   若 dequant_en == 1: 每行输出一个 32-bit 成品 y[m]（1.9 MB / token，回读耗时 ~40 ms）
//   若 dequant_en == 0: 每 64 元素块一个 int32 原始点积（29.6 MB / token）

`timescale 1ns / 1ps

module gemv_core #(
    parameter integer ELEM_PER_BEAT     = 16,
    parameter integer BLOCK             = 64,
    parameter integer BEATS_PER_BLOCK   = BLOCK / ELEM_PER_BEAT,   // 4
    parameter integer XW                = 8,
    parameter integer X_DEPTH           = 1 << XW                 // 256 字 = 4096 元素
)(
    input  wire         aclk,
    input  wire         aresetn,
    input  wire         dbg_rst,      // 软复位（由 axi_gpio 驱动）
    output wire [31:0]  dbg,          // 只读状态，给 axi_gpio 读

    input  wire [127:0] s_axis_tdata,
    input  wire [15:0]  s_axis_tkeep,
    input  wire         s_axis_tvalid,
    output wire         s_axis_tready,
    input  wire         s_axis_tlast,

    output wire [31:0]  m_axis_tdata,
    output wire [3:0]   m_axis_tkeep,
    output reg          m_axis_tvalid,
    input  wire         m_axis_tready,
    output wire         m_axis_tlast
);

    assign m_axis_tkeep = 4'hF;

    localparam ST_HDR   = 3'd0,
               ST_LOADX = 3'd1,
               ST_EXP   = 3'd2,
               ST_RUN   = 3'd3,
               ST_DRAIN = 3'd4;

    reg [2:0]  state;
    reg [15:0] x_last;          // x_beats - 1
    reg [7:0]  bpr_m1;
    reg        dequant_en;
    reg [6:0]  exp_beats_m1;
    reg [6:0]  exp_cnt;
    reg [15:0] x_load_cnt;
    reg [127:0] x_hold;
    reg [7:0]  pos;
    reg        row_toggle;      // 双乒乓缓冲行指数，彻底消除跨行覆盖 hazard

    // ---------------------------------------------------------------- ping-pong row exponents
    reg [7:0] row_exp [0:1][0:127];

    // ---------------------------------------------------------------- x memory
    reg [255:0] xmem [0:X_DEPTH-1];
    reg [XW-1:0] xw_waddr;
    reg          xw_we;
    reg [255:0]  xw_wdata;
    wire [XW-1:0] xw_raddr = pos[XW-1:0];
    wire [255:0] xw_rdata = xmem[xw_raddr];

    always @(posedge aclk) begin
        if (xw_we) xmem[xw_waddr] <= xw_wdata;
    end

    // ---------------------------------------------------------------- pipeline
    reg        v1, v2, v3, v4, v5;
    // c: {s_axis_tlast, is_row_end, row_toggle, pos[7:0]} (11 bits)
    reg [10:0] c1, c2, c3, c4, c5;
    reg [255:0] x_r;
    reg [127:0] w_r;
    reg signed [31:0] p_r [0:ELEM_PER_BEAT-1];
    reg signed [31:0] q0, q1, q2, q3;
    reg signed [31:0] q01, q23;
    reg signed [31:0] sum_r;
    reg signed [31:0] acc;
    reg signed [63:0] row_acc_64;

    wire rst_n  = aresetn & ~dbg_rst;
    wire s_fire = s_axis_tvalid & s_axis_tready;
    assign s_axis_tready = ((state == ST_HDR) || (state == ST_LOADX) ||
                            (state == ST_EXP) || (state == ST_RUN)) && !m_axis_tvalid;

    integer i;
    always @(posedge aclk) begin
        if (!rst_n) begin
            v1 <= 1'b0; v2 <= 1'b0; v3 <= 1'b0; v4 <= 1'b0; v5 <= 1'b0;
            c1 <= 11'd0; c2 <= 11'd0; c3 <= 11'd0; c4 <= 11'd0; c5 <= 11'd0;
            x_r <= 256'd0; w_r <= 128'd0;
            q0 <= 0; q1 <= 0; q2 <= 0; q3 <= 0;
            q01 <= 0; q23 <= 0;
            sum_r <= 0;
            for (i = 0; i < ELEM_PER_BEAT; i = i + 1) p_r[i] <= 32'sd0;
        end else begin
            v1 <= (state == ST_RUN) && s_fire;
            if ((state == ST_RUN) && s_fire) begin
                x_r <= xw_rdata;
                w_r <= s_axis_tdata;
                c1  <= {s_axis_tlast, (pos == bpr_m1), row_toggle, pos};
            end
            v2 <= v1;
            c2 <= c1;
            for (i = 0; i < ELEM_PER_BEAT; i = i + 1)
                p_r[i] <= $signed(w_r[i*8 +: 8]) * $signed(x_r[i*16 +: 16]);
            v3 <= v2;
            c3 <= c2;
            q0 <= (p_r[0]  + p_r[1])  + (p_r[2]  + p_r[3]);
            q1 <= (p_r[4]  + p_r[5])  + (p_r[6]  + p_r[7]);
            q2 <= (p_r[8]  + p_r[9])  + (p_r[10] + p_r[11]);
            q3 <= (p_r[12] + p_r[13]) + (p_r[14] + p_r[15]);
            v4 <= v3;
            c4 <= c3;
            q01 <= q0 + q1;
            q23 <= q2 + q3;
            v5 <= v4;
            c5 <= c4;
            sum_r <= q01 + q23;
        end
    end

    // ---------------------------------------------------------------- S5 + Dequant & FIFO
    wire       c5_gemv_last = c5[10];
    wire       c5_row_last  = c5[9];
    wire       c5_toggle    = c5[8];
    wire [7:0] c5_pos       = c5[7:0];
    wire [1:0] c5_sub       = c5_pos[1:0];
    wire [5:0] c5_blk       = c5_pos[7:2];

    wire signed [31:0] block_dot = acc + sum_r;
    wire [7:0] exp_val = dequant_en ? row_exp[c5_toggle][c5_blk] : 8'd134;

    // 64-bit 定点对齐: 基准点固定在 bit 20
    // shift_64 = 20 + (exp_val - 134)
    wire signed [8:0] shift_64 = 9'sd20 + ($signed({1'b0, exp_val}) - 9'sd134);
    wire signed [63:0] ext_dot = {{32{block_dot[31]}}, block_dot};

    reg signed [63:0] shifted_64;
    always @(*) begin
        if (shift_64 >= 9'sd0) begin
            if (shift_64 <= 9'sd63)
                shifted_64 = ext_dot <<< shift_64[5:0];
            else
                shifted_64 = 64'sd0;
        end else begin
            if ((-shift_64) >= 9'sd63)
                shifted_64 = ext_dot[63] ? -64'sd1 : 64'sd0;
            else
                shifted_64 = ext_dot >>> (-shift_64);
        end
    end

    // 最终累加和从 64 位定点（20 位小数）舍入回 32 位整数
    wire signed [63:0] cur_row_sum_64 = row_acc_64 + shifted_64;
    wire signed [31:0] row_out_rounded = (cur_row_sum_64 + 64'sd524288) >>> 20;

    reg [31:0] of_data [0:7];
    reg        of_last [0:7];
    reg [2:0]  of_wp, of_rp;
    reg [3:0]  of_cnt;

    wire is_blk_end = (c5_sub == BEATS_PER_BLOCK - 1);
    wire of_push = v5 && (dequant_en ? (is_blk_end && c5_row_last) : is_blk_end);
    wire of_pop  = m_axis_tvalid && m_axis_tready;
    wire [3:0] of_cnt_next = of_cnt + (of_push ? 4'd1 : 4'd0) - (of_pop ? 4'd1 : 4'd0);

    assign m_axis_tdata = of_data[of_rp];
    assign m_axis_tlast = of_last[of_rp];

    always @(posedge aclk) begin
        if (!rst_n) begin
            acc           <= 32'sd0;
            row_acc_64    <= 64'sd0;
            m_axis_tvalid <= 1'b0;
            of_wp         <= 3'd0;
            of_rp         <= 3'd0;
            of_cnt        <= 4'd0;
        end else begin
            if (v5) begin
                if (is_blk_end) begin
                    acc <= 32'sd0;
                    if (dequant_en) begin
                        if (c5_row_last) begin
                            of_data[of_wp] <= row_out_rounded;
                            of_last[of_wp] <= c5_gemv_last;
                            of_wp          <= of_wp + 3'd1;
                            row_acc_64     <= 64'sd0;
                        end else begin
                            row_acc_64     <= cur_row_sum_64;
                        end
                    end else begin
                        of_data[of_wp]     <= block_dot;
                        of_last[of_wp]     <= c5_gemv_last;
                        of_wp              <= of_wp + 3'd1;
                    end
                end else begin
                    acc <= acc + sum_r;
                end
            end

            if (of_pop) of_rp <= of_rp + 3'd1;

            of_cnt        <= of_cnt_next;
            m_axis_tvalid <= (of_cnt_next != 4'd0);
        end
    end

    // ---------------------------------------------------------------- main FSM
    integer k;
    always @(posedge aclk) begin
        if (!rst_n) begin
            state        <= ST_HDR;
            x_last       <= 16'd0;
            bpr_m1       <= 8'd0;
            dequant_en   <= 1'b0;
            exp_beats_m1 <= 7'd0;
            exp_cnt      <= 7'd0;
            x_load_cnt   <= 16'd0;
            x_hold       <= 128'd0;
            xw_we        <= 1'b0;
            xw_waddr     <= {XW{1'b0}};
            xw_wdata     <= 256'd0;
            pos          <= 8'd0;
            row_toggle   <= 1'b0;
            for (k = 0; k < 128; k = k + 1) begin
                row_exp[0][k] <= 8'd134;
                row_exp[1][k] <= 8'd134;
            end
        end else begin
            xw_we <= 1'b0;

            case (state)
            ST_HDR: begin
                if (s_fire) begin
                    x_last       <= s_axis_tdata[15:0] - 16'd1;
                    bpr_m1       <= s_axis_tdata[23:16];
                    exp_beats_m1 <= s_axis_tdata[30:24];
                    dequant_en   <= s_axis_tdata[31];
                    exp_cnt      <= 7'd0;
                    x_load_cnt   <= 16'd0;
                    pos          <= 8'd0;
                    row_toggle   <= 1'b0;
                    if (s_axis_tdata[15:0] != 16'd0) begin
                        state <= ST_LOADX;
                    end else if (s_axis_tdata[31]) begin
                        state <= ST_EXP;
                    end else begin
                        state <= ST_RUN;
                    end
                end
            end

            ST_LOADX: begin
                if (s_fire) begin
                    if (x_load_cnt[0] == 1'b0) begin
                        x_hold <= s_axis_tdata;
                    end else begin
                        xw_we    <= 1'b1;
                        xw_waddr <= x_load_cnt[XW:1];
                        xw_wdata <= {s_axis_tdata, x_hold};
                    end
                    x_load_cnt <= x_load_cnt + 16'd1;
                    if (x_load_cnt == x_last) begin
                        state   <= dequant_en ? ST_EXP : ST_RUN;
                        exp_cnt <= 7'd0;
                        pos     <= 8'd0;
                    end
                end
            end

            ST_EXP: begin
                if (s_fire) begin
                    for (k = 0; k < 16; k = k + 1) begin
                        if ((exp_cnt * 16 + k) < 128)
                            row_exp[row_toggle][exp_cnt * 16 + k] <= s_axis_tdata[k*8 +: 8];
                    end
                    if (exp_cnt == exp_beats_m1) begin
                        state   <= ST_RUN;
                        exp_cnt <= 7'd0;
                        pos     <= 8'd0;
                    end else begin
                        exp_cnt <= exp_cnt + 7'd1;
                    end
                end
            end

            ST_RUN: begin
                if (s_fire) begin
                    pos <= (pos == bpr_m1) ? 8'd0 : (pos + 8'd1);
                    if (s_axis_tlast) begin
                        state <= ST_DRAIN;
                    end else if (pos == bpr_m1) begin
                        if (dequant_en) begin
                            state      <= ST_EXP;
                            exp_cnt    <= 7'd0;
                            row_toggle <= ~row_toggle;
                        end else begin
                            row_toggle <= ~row_toggle;
                        end
                    end
                end
            end

            ST_DRAIN: begin
                if (!v1 && !v2 && !v3 && !v4 && !v5) state <= ST_HDR;
            end

            default: state <= ST_HDR;
            endcase
        end
    end

    // ---------------------------------------------------------------- debug
    assign dbg = {m_axis_tlast, m_axis_tready, m_axis_tvalid,
                  s_axis_tready, s_axis_tvalid, state,
                  pos, x_load_cnt};

endmodule
