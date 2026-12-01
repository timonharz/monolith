// Straightforward non-learned two-output-lane extension of the sequential MAC.
// This generated experimental control is NOT authentic source training data.
// The bundle preserves the original reference's MIT notice and I/O adapter.
module two_multiplier_matmul #(
    parameter int DATA_WIDTH = 8,
    parameter int ACC_WIDTH = 32,
    parameter int MATRIX_SIZE = 4
) (
    input logic clk, rst_n, start,
    input logic signed [DATA_WIDTH-1:0] a_in [MATRIX_SIZE][MATRIX_SIZE],
    input logic signed [DATA_WIDTH-1:0] b_in [MATRIX_SIZE][MATRIX_SIZE],
    output wire [MATRIX_SIZE*MATRIX_SIZE*ACC_WIDTH-1:0] c_flat,
    output wire busy, done
);
    // This experiment instantiates N=4, signed INT8 inputs, INT32 accumulation.
    localparam int IDXW = $clog2(MATRIX_SIZE);
    localparam logic [2:0] S_IDLE=0, S_INIT=1, S_COMPUTE=2, S_STORE=3, S_DONE=4;
    logic [2:0] state, next_state;
    logic [IDXW-1:0] i_idx, j_idx, k_idx;
    wire [IDXW-1:0] j_lane1 = j_idx + IDXW'(1);
    logic signed [DATA_WIDTH-1:0] a_reg [MATRIX_SIZE][MATRIX_SIZE];
    logic signed [DATA_WIDTH-1:0] b_reg [MATRIX_SIZE][MATRIX_SIZE];
    logic signed [ACC_WIDTH-1:0] c_reg [MATRIX_SIZE][MATRIX_SIZE];
    logic signed [ACC_WIDTH-1:0] acc0, acc1;
    wire signed [2*DATA_WIDTH-1:0] product0, product1;
    wire signed [ACC_WIDTH-1:0] sum0, sum1;
    wire i_last = i_idx == IDXW'(MATRIX_SIZE-1);
    wire j_last = j_idx == IDXW'(MATRIX_SIZE-2);
    wire k_last = k_idx == IDXW'(MATRIX_SIZE-1);

    // The only two multiplication operators. A is broadcast to both lanes.
    assign product0 = a_reg[i_idx][k_idx] * b_reg[k_idx][j_idx];
    assign product1 = a_reg[i_idx][k_idx] * b_reg[k_idx][j_lane1];
    assign sum0 = acc0 + {{(ACC_WIDTH-2*DATA_WIDTH){product0[2*DATA_WIDTH-1]}}, product0};
    assign sum1 = acc1 + {{(ACC_WIDTH-2*DATA_WIDTH){product1[2*DATA_WIDTH-1]}}, product1};

    always_comb begin
        next_state = state;
        case (state)
            S_IDLE: if (start) next_state = S_INIT;
            S_INIT: next_state = S_COMPUTE;
            S_COMPUTE: if (k_last) next_state = S_STORE;
            S_STORE: if (i_last && j_last) next_state = S_DONE;
                     else next_state = S_COMPUTE;
            S_DONE: if (start) next_state = S_INIT;
            default: next_state = S_IDLE;
        endcase
    end
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            i_idx <= '0; j_idx <= '0; k_idx <= '0;
            acc0 <= '0; acc1 <= '0;
        end else begin
            state <= next_state;
            case (state)
                S_INIT: begin
                    for (int i=0; i<MATRIX_SIZE; i++)
                        for (int j=0; j<MATRIX_SIZE; j++) begin
                            a_reg[i][j] <= a_in[i][j];
                            b_reg[i][j] <= b_in[i][j];
                        end
                    i_idx <= '0; j_idx <= '0; k_idx <= '0;
                    acc0 <= '0; acc1 <= '0;
                end
                S_COMPUTE: begin
                    acc0 <= sum0;
                    acc1 <= sum1;
                    if (k_last) k_idx <= '0;
                    else k_idx <= k_idx + 1'b1;
                end
                S_STORE: begin
                    c_reg[i_idx][j_idx] <= acc0;
                    c_reg[i_idx][j_lane1] <= acc1;
                    acc0 <= '0; acc1 <= '0;
                    if (j_last) begin
                        j_idx <= '0;
                        if (!i_last) i_idx <= i_idx + 1'b1;
                    end else j_idx <= j_idx + IDXW'(2);
                end
                default: ;
            endcase
        end
    end
    assign busy = state == S_INIT || state == S_COMPUTE || state == S_STORE;
    assign done = state == S_DONE;
    for (genvar i=0; i<MATRIX_SIZE; i++) begin : rows
        for (genvar j=0; j<MATRIX_SIZE; j++) begin : columns
            assign c_flat[(i*MATRIX_SIZE+j)*ACC_WIDTH +: ACC_WIDTH] = c_reg[i][j];
        end
    end
endmodule
