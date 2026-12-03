"""Response-reaching source SAT checks for three specified divisor values, with arbitrary dividend and opcode."""
import argparse
from pathlib import Path

from screen import EDA, HERE, checked, execute, pins, read, ref, save


PROPERTY = r"""
module check(input clk, input [31:0] symbolic_a, input [1:0] symbolic_op,
             output done_ok, output reg [5:0] phase = 0, output reg bad = 0,
             output reg cv_seen = 0, pc_seen = 0, output reg [31:0] current_a,
             output reg [1:0] current_op);
  localparam [31:0] B = 32'hDIVISOR;
  wire reset_n = (phase >= 5);
  wire launch = (phase == 6);
  wire cv_valid, pc_valid, pc_write, cv_idle_ready;
  wire pc_req = (phase >= 6) && !pc_seen && !pc_valid;
  wire [31:0] cv_word, pc_word;
  divider_pair dut(.clk(clk), .rst_n(reset_n), .cv_req(launch), .pc_req(pc_req),
                   .op(current_op), .a(current_a), .b(B), .cv_idle_ready(cv_idle_ready),
                   .cv_valid(cv_valid), .pc_valid(pc_valid), .pc_write(pc_write), .cv_word(cv_word), .pc_word(pc_word));
  wire [31:0] unsigned_max_q = (current_a == 32'hffffffff) ? 32'd1 : 32'd0;
  wire [31:0] unsigned_max_r = (current_a == 32'hffffffff) ? 32'd0 : current_a;
  wire [31:0] expected = B == 0 ? (current_op[1] ? current_a : 32'hffffffff)
                       : B == 1 ? (current_op[1] ? 32'd0 : current_a)
                       : current_op[0] ? (current_op[1] ? 32'd0 : -current_a)
                                       : (current_op[1] ? unsigned_max_r : unsigned_max_q);
  always @(posedge clk) begin
    phase <= phase + 1'b1;
    if (phase == 5) begin
      current_a <= symbolic_a; current_op <= symbolic_op;
      if (!cv_idle_ready || cv_valid || pc_valid) bad <= 1;
    end
    if (phase >= 6) begin
      if (cv_valid) begin
        if (phase == 6 || cv_seen || (cv_word ^ 32'dMUTCV) != expected) bad <= 1;
        cv_seen <= 1;
      end
      if (pc_valid) begin
        if (phase == 6 || pc_seen || !pc_write || (pc_word ^ 32'dMUTPC) != expected) bad <= 1;
        pc_seen <= 1;
      end
    end
  end
  assign done_ok = (phase == 45) && cv_seen && pc_seen && !bad;
endmodule
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--screen", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    screen_path = a.screen.resolve() / "result.json"
    prior = read(screen_path)
    files, versions = pins()
    if prior["status"] != "passed_finite_source_screen" or prior["source_pins"] != versions or checked(prior["wrapper"]) != HERE / "interfaces.sv":
        raise ValueError("Pinned native source screen is required")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = {"driver": ref(Path(__file__)), "screen": ref(screen_path), "steps": 46, "cases": {},
              "arithmetic_scope": "All 32-bit dividends and four RV32M division opcodes for the named divisor only",
              "temporal_scope": "Five sampled reset edges, one isolated operation, responses checked once by step 46, no stalls or flushes",
              "final_map_proved": False, "training_eligible": False, "performance_labels": 0}
    for divisor, mutate in ((0, 0), (0, 1), (0, 2), (1, 0), (0xffffffff, 0)):
        name = f"b-{divisor:08x}-mut{mutate}"
        folder = out / name
        folder.mkdir()
        prop = folder / "check.sv"
        prop.write_text(PROPERTY.replace("DIVISOR", f"{divisor:08x}").replace("MUTCV", str(int(mutate == 1)))
                        .replace("MUTPC", str(int(mutate == 2))))
        listing = folder / "sources.f"
        listing.write_text("\n".join(["--top", "check", *map(str, [*files, HERE / "interfaces.sv", prop])]) + "\n")
        script = folder / "run.ys"
        script.write_text("read_slang -F sources.f\nprep -top check -flatten\nasync2sync\ndffunmap\nopt_clean\n"
                          "sat -seq 46 -prove-skip 45 -set-def-inputs -prove done_ok 1 -timeout 12 -verify "
                          "-show phase -show current_a -show current_op -show cv_seen -show pc_seen -show bad -dump_vcd witness.vcd\n")
        sol = execute([EDA / "yosys", "-m", "slang", "-s", script.name], folder, "solver.log", 32)
        log = (folder / sol["log"]).read_text()
        if sol["status"] == "finished" and "no model found: SUCCESS!" in log:
            outcome = "proved"
        elif "model found: FAIL!" in log and (folder / "witness.vcd").exists():
            outcome = "counterexample"
        elif sol["status"] == "timeout" or "proof did time out" in log.lower() or "solver timeout" in log.lower():
            outcome = "timeout"
        else:
            outcome = "unresolved_tool_result"
        case = {"status": outcome, "divisor": divisor, "output_bit_mutation": mutate, "solver": sol, "script": ref(script),
                "property": ref(prop), "file_list": ref(listing), "log": ref(folder / sol["log"])}
        if outcome == "counterexample":
            case["witness"] = ref(folder / "witness.vcd")
        save(folder / "result.json", case)
        report["cases"][name] = {"status": outcome, "receipt": ref(folder / "result.json")}
        save(out / "result.json", report)
        print(name, outcome, flush=True)
    report["status"] = "case_split_classified"
    save(out / "result.json", report)


if __name__ == "__main__":
    main()
