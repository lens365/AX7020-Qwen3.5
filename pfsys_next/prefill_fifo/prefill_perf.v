/* Core-side AXI counters. Each accepted R beat is one full 128-bit word.
 * Poll the projection's completion before reading the cumulative counters. */
module prefill_perf #(
  parameter [31:0] SIGNATURE = 32'h50463350
) (
  (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF S_AXI, ASSOCIATED_RESET s_axi_aresetn" *)
  input wire s_axi_aclk,
  (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
  input wire s_axi_aresetn,
  input wire [5:0] s_axi_awaddr,
  input wire [2:0] s_axi_awprot,
  input wire s_axi_awvalid,
  output wire s_axi_awready,
  input wire [31:0] s_axi_wdata,
  input wire [3:0] s_axi_wstrb,
  input wire s_axi_wvalid,
  output wire s_axi_wready,
  output wire [1:0] s_axi_bresp,
  output reg s_axi_bvalid,
  input wire s_axi_bready,
  input wire [5:0] s_axi_araddr,
  input wire [2:0] s_axi_arprot,
  input wire s_axi_arvalid,
  output wire s_axi_arready,
  output reg [31:0] s_axi_rdata,
  output reg [1:0] s_axi_rresp,
  output reg s_axi_rvalid,
  input wire s_axi_rready,
  input wire hp0_arvalid, input wire hp0_arready,
  input wire hp0_rvalid,  input wire hp0_rready,
  input wire hp2_arvalid, input wire hp2_arready,
  input wire hp2_rvalid,  input wire hp2_rready,
  input wire compute_active, input wire compute_active_ap_vld
);
  reg saw_aw, saw_w, computing;
  reg [31:0] ar0, bytes0, ar2, bytes2, compute_cycles, overlap_cycles;
  wire read0 = hp0_rvalid && hp0_rready;
  wire read2 = hp2_rvalid && hp2_rready;
  assign s_axi_awready = !saw_aw && !s_axi_bvalid;
  assign s_axi_wready = !saw_w && !s_axi_bvalid;
  assign s_axi_bresp = 2'b10;
  assign s_axi_arready = !s_axi_rvalid;
  always @(posedge s_axi_aclk) begin
    if (!s_axi_aresetn) begin
      ar0 <= 0; bytes0 <= 0; ar2 <= 0; bytes2 <= 0;
      compute_cycles <= 0; overlap_cycles <= 0; computing <= 0;
      saw_aw <= 0; saw_w <= 0; s_axi_bvalid <= 0;
      s_axi_rdata <= 0; s_axi_rresp <= 0; s_axi_rvalid <= 0;
    end else begin
      if (hp0_arvalid && hp0_arready) ar0 <= ar0 + 1;
      if (hp2_arvalid && hp2_arready) ar2 <= ar2 + 1;
      if (read0) bytes0 <= bytes0 + 16;
      if (read2) bytes2 <= bytes2 + 16;
      if (compute_active_ap_vld) computing <= compute_active;
      if (computing) begin
        compute_cycles <= compute_cycles + 1;
        if (read0 || read2) overlap_cycles <= overlap_cycles + 1;
      end
      if (s_axi_awvalid && s_axi_awready) saw_aw <= 1;
      if (s_axi_wvalid && s_axi_wready) saw_w <= 1;
      if (saw_aw && saw_w) begin
        saw_aw <= 0;
        saw_w <= 0;
        s_axi_bvalid <= 1;
      end else if (s_axi_bready) s_axi_bvalid <= 0;
      if (s_axi_arvalid && s_axi_arready) begin
        s_axi_rvalid <= 1;
        s_axi_rresp <= 0;
        case (s_axi_araddr)
          6'h00: s_axi_rdata <= SIGNATURE;
          6'h04: s_axi_rdata <= ar0;
          6'h08: s_axi_rdata <= bytes0;
          6'h0c: s_axi_rdata <= ar2;
          6'h10: s_axi_rdata <= bytes2;
          6'h14: s_axi_rdata <= compute_cycles;
          6'h18: s_axi_rdata <= overlap_cycles;
          default: begin s_axi_rdata <= 0; s_axi_rresp <= 2'b11; end
        endcase
      end else if (s_axi_rready) s_axi_rvalid <= 0;
    end
  end
endmodule
