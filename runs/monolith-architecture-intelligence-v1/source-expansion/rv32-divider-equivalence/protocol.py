"""Explore the reachable request, reset, iteration and response control states for arbitrarily many transactions."""
import argparse
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from models import HERE, checked, read, ref, save


@dataclass(frozen=True)
class Native:
    stage: str = "idle"
    count: int = -1
    decoded: int = -1
    wait: bool = False
    previous_wait: bool = False
    result_valid: bool = False


@dataclass(frozen=True)
class Tracker:
    op: int = -1
    age: int = 0
    loads: int = 0
    digits: int = 0
    required: int = 0


def forward(name, state, request, op, length):
    if name == "cva6":
        load = state.stage == "idle" and request
        iterates = state.stage == "digits"
        if load:
            following = Native("fast", result_valid=True) if length == 0 else Native("digits", length-1)
        elif iterates:
            following = Native("done", result_valid=True) if state.count == 0 else Native("digits", state.count-1)
        else:
            following = Native()
        return following, load, iterates, load or state.stage != "idle"
    start = state.wait and not state.previous_wait
    running = state.stage == "digits"
    finish = running and state.count == -1 and not start
    iterates = running and state.count >= 0 and not start
    new_busy = start or (running and not finish)
    following = Native(stage="digits" if new_busy else "idle", count=31 if start else state.count-1 if iterates else -1,
                       decoded=op if request and not state.result_valid else -1,
                       wait=state.decoded != -1, previous_wait=state.wait, result_valid=finish)
    return following, start, iterates, finish


def explore(name):
    initial = (Native(), Tracker())
    agenda, seen = deque([initial]), {initial}
    latency, endings, shifts = set(), set(), set()
    edges = Counter()
    bound = 36 if name == "picorv32" else 33
    while agenda:
        ns, t = agenda.popleft()
        # Native reset_base proves that every prestate projects to initial. Unreset
        # operand bits in PicoRV32 are unobservable and overwritten before use.
        edges["sampled_reset_to_initial"] += 1
        if ns.result_valid:
            if t.op < 0 or t.loads != 1 or t.digits != t.required or not 1 <= t.age <= bound:
                raise ValueError(f"{name} spurious, out-of-order or incomplete response: {(ns, t)}")
            latency.add(t.age)
            endings.add((t.op, t.required))
            choices = [(False, 0, 0)]
        elif t.op >= 0:
            if t.age >= bound:
                raise ValueError(f"{name} exceeded its deadline")
            choices = [(True, t.op, t.required)]
        else:
            sizes = (32,) if name == "picorv32" else range(33)
            choices = [(False,0,0)] + [(True,op,n) for op in range(4) for n in sizes]
        for request, op, length in choices:
            edge_name = "turnaround" if ns.result_valid else "accept" if t.op < 0 and request else "hold" if request else "idle"
            edges[edge_name] += 1
            start = Tracker(op=op, required=length) if edge_name == "accept" else t
            following, load, digit, finish = forward(name, ns, request, op, length)
            if ns.result_valid:
                after = Tracker()
            elif start.op != -1:
                after = Tracker(start.op, start.age+1, start.loads+int(load), start.digits+int(digit), start.required)
            else:
                after = Tracker()
            if load and (not request or start.op < 0 or start.loads or (name == "picorv32" and ns.decoded != start.op)):
                raise ValueError(f"{name} loaded the wrong transaction")
            if digit:
                if start.loads != 1 or ns.count != start.required-start.digits-1:
                    raise ValueError(f"{name} skipped or repeated a quotient weight")
                shifts.add(ns.count)
            if name == "picorv32" and finish and ns.decoded != start.op:
                raise ValueError("PicoRV32 selected the wrong return operation")
            nxt = (following, after)
            if nxt not in seen:
                agenda.append(nxt)
                seen.add(nxt)
    required = {32} if name == "picorv32" else set(range(33))
    expected_latency = {36} if name == "picorv32" else set(range(1,34))
    if endings != {(o,n) for o in range(4) for n in required} or latency != expected_latency or shifts != set(range(32)):
        raise ValueError(f"{name} incomplete response coverage")
    return {"reachable_control_and_scoreboard_states":len(seen), "transitions":edges, "return_op_and_digit_count_cases":len(endings),
            "response_available_edges":sorted(latency), "verified_weight_positions":sorted(shifts),
            "turnaround_edges":1, "longest_latency_edges":bound}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source","mapped","arithmetic","out"):
        p.add_argument("--"+k, type=Path, required=True)
    a = p.parse_args()
    paths = [d.resolve() / "result.json" for d in (a.source,a.mapped,a.arithmetic)]
    if any(read(f)["status"] != "passed" for f in paths):
        raise ValueError("Unresolved arithmetic or hardware transition evidence")
    if a.out.exists():
        raise FileExistsError(a.out)
    result = {"status":"passed","driver":ref(Path(__file__)),"contract":ref(HERE / "contract.md"),
              "source":ref(paths[0]),"mapped":ref(paths[1]),"arithmetic":ref(paths[2]),"designs":{}}
    for name in ("cva6","picorv32"):
        result["designs"][name] = explore(name)
    save(a.out, result)
    print({k:v["reachable_control_and_scoreboard_states"] for k,v in result["designs"].items()})


if __name__ == "__main__":
    main()
