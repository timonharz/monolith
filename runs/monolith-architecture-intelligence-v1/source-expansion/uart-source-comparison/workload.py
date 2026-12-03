"""Replay native source and mapped UART waveforms against an independent byte/frame oracle."""
import argparse
import json
import random
from pathlib import Path

from inputs import CELLS, CORES, EDA, FRAME, RECOVERY, checked, execute, ref, save


def stimuli(recovery):
    rng = random.Random(204891)
    entries = []
    def idle(count):
        entries.extend((0, 0, rng.randrange(256)) for _ in range(count))
    def reset():
        entries.append((1, 1, rng.randrange(256)))
        idle(recovery)
    reset()
    bytes_in = list(range(256))
    rng.shuffle(bytes_in)
    for data in bytes_in:
        entries.append((0, 1, data))
        entries.extend((0, 1, rng.randrange(256)) for _ in range(FRAME - 1))
    idle(5)
    for offset in range(1, FRAME + 1):
        entries.append((0, 1, rng.randrange(256)))
        entries.extend((0, rng.randrange(2), rng.randrange(256)) for _ in range(offset - 1))
        reset()
    for i in range(4096):
        entries.append((int(i in (320, 321, 1500)), rng.randrange(2), rng.randrange(256)))
    idle(FRAME + 1)
    return entries


def oracle(entries, recovery, actual):
    next_accept = None
    active = None
    previous_busy = 1
    epoch = 0
    accepted = []
    completed = set()
    abort_offsets = set()
    startup = []
    last_reset = None
    for cycle, ((reset, wr, data), (busy, tx)) in enumerate(zip(entries, actual, strict=True)):
        if reset:
            if active is not None and cycle - active[0] <= FRAME:
                abort_offsets.add(cycle - active[0])
            active = None
            next_accept = cycle + recovery + 1
            last_reset = cycle
            epoch += 1
        elif wr and previous_busy == 0:
            active = (cycle, data)
            accepted.append((epoch, cycle))
            next_accept = cycle + FRAME
        if next_accept is None:
            raise ValueError("Workload must start with sampled reset")
        expected_busy = int(cycle < next_accept - 1)
        expected_tx = 1
        if active is not None:
            age = cycle - active[0]
            if age < FRAME:
                frame = (1 << 9) | (active[1] << 1)
                expected_tx = (frame >> (age // 8)) & 1
                if age == FRAME - 1:
                    completed.add(active[1])
        if (busy, tx) != (expected_busy, expected_tx):
            return {"status": "counterexample", "cycle": cycle, "input": [reset, wr, data],
                    "expected_busy_tx": [expected_busy, expected_tx], "observed_busy_tx": [busy, tx],
                    "accepted_cycle_and_byte": active}
        if busy == 0 and last_reset is not None:
            startup.append(cycle - last_reset)
            last_reset = None
        previous_busy = busy
    intervals = [y - x for (a, x), (b, y) in zip(accepted, accepted[1:]) if a == b]
    if set(startup) != {recovery} or len(completed) != 256 or min(intervals) != 80:
        raise ValueError("Required wakeup, complete byte or throughput coverage absent")
    if abort_offsets != set(range(1, FRAME + 1)):
        raise ValueError("Reset did not cover all specified frame offsets")
    return {"status": "passed", "checked_edges": len(entries), "accepted_bytes": len(accepted),
            "distinct_completed_bytes": len(completed), "observed_minimum_ii_edges": min(intervals),
            "consecutive_pairs_at_minimum_ii": intervals.count(min(intervals)),
            "reset_exercised_after_accept_offsets": sorted(abort_offsets),
            "observed_recovery_edges": sorted(set(startup)), "frame_clocks_checked": FRAME}


def simulate(folder, name, files, vector_file, count):
    folder.mkdir()
    tb = folder / "test.sv"
    tb.write_text(f"""module test;
reg clk=0,rst=0,wr=0; reg [7:0] data=0; wire tx,busy;
reg [9:0] stimulus[0:{count-1}]; integer i;
uart_{name} dut(.clk(clk),.rst(rst),.wr(wr),.data(data),.tx(tx),.busy(busy));
always #5 clk=~clk;
initial begin
 $readmemh("{vector_file}",stimulus);
 for(i=0;i<{count};i=i+1) begin
  @(negedge clk); {{rst,wr,data}}=stimulus[i];
  @(posedge clk); #1; $display("OBS %b%b",busy,tx);
 end
 $finish;
end
endmodule
""")
    build = execute([EDA / "iverilog", "-g2012", "-s", "test", "-o", "test.vvp", *files, tb],
                    folder, "build.log", 30)
    if build["status"] != "finished":
        raise RuntimeError(folder / "build.log")
    run = execute([EDA / "vvp", "test.vvp"], folder, "simulation.log", 45)
    if run["status"] != "finished":
        raise RuntimeError(folder / "simulation.log")
    trace = [line.split()[1] for line in (folder / "simulation.log").read_text().splitlines()
             if line.startswith("OBS ")]
    if len(trace) != count or any(len(w) != 2 or set(w) - set("01") for w in trace):
        raise ValueError("Incomplete or undefined observed UART waveform")
    return [(int(w[0]), int(w[1])) for w in trace], {"build": build, "run": run, "bench": ref(tb)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    models = json.loads((args.models / "result.json").read_text())
    report = {"driver": ref(Path(__file__)), "models": ref(args.models.resolve() / "result.json"),
              "cell_simulation_library": ref(CELLS), "cases": {}}
    for name in CORES:
        entries = stimuli(RECOVERY[name])
        vectors = out / (name + ".hex")
        vectors.write_text("".join(f"{r*512+w*256+v:03x}\n" for r, w, v in entries))
        design = models["designs"][name]
        net = checked(design["netlist"])
        top = "uart_" + name
        original = net.read_text()
        inner = original.replace("module " + top + "(", "module preserved(", 1)
        if inner == original:
            raise ValueError("Could not locate physical top for mutation")
        mutation = out / (name + "_mutant.v")
        mutation.write_text(inner + f"\nmodule {top}(input clk,rst,wr,input [7:0] data,output tx,busy);\n"
                            "preserved impl(.clk(clk),.rst(rst),.wr(wr),.data(data^8'h01),.tx(tx),.busy(busy));\nendmodule\n")
        implementations = {"source": [checked(design["source"]), checked(design["wrapper"])],
                           "mapped": [CELLS, net], "mapped_mutant": [CELLS, mutation]}
        for kind, files in implementations.items():
            label = name + "_" + kind
            trace, outputs = simulate(out / label, name, files, vectors, len(entries))
            result = oracle(entries, RECOVERY[name], trace)
            outputs.update(result, files=[ref(f) for f in files], vectors=ref(vectors))
            wanted = "counterexample" if kind.endswith("mutant") else "passed"
            save(out / label / "result.json", outputs)
            report["cases"][label] = {"status": result["status"], "receipt": ref(out / label / "result.json")}
            save(out / "result.json", report)
            print(label, result["status"], result.get("checked_edges", result.get("cycle")), flush=True)
            if result["status"] != wanted:
                raise RuntimeError(f"Unexpected UART behavior for {label}")


if __name__ == "__main__":
    main()
