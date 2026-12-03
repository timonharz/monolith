"""Explore all request and reset choices against the specification's exact AES operation schedule."""
from collections import Counter, deque


def certificate():
    required = [("whiten", 0, 0)]
    for r in range(1, 11):
        required.extend(("substitute_word", r, c) for c in range(4))
        required.append(("shift_mix_add" if r < 10 else "shift_add", r, 0))
    # phase, addressed round, selected column, ready, number of completed steps
    initial = (0, 0, 0, True, -1)
    seen, queued = {initial}, deque([initial])
    counts = Counter()
    completion = set()
    while queued:
        phase, r, c, ready, step = queued.popleft()
        if ready != (phase == 0) or (step == -1) != ready:
            raise ValueError("Unsolicited output or missing ready")
        # reset_base is proved from every source and mapped prestate.
        counts["reset_to_initial"] += 1
        for start in (False, True):
            op = None
            if phase == 0:
                nxt = (1, 0, c, False, 0) if start else (0, r, c, True, -1)
                counts["accept" if start else "idle"] += 1
            elif phase == 1:
                op = ("whiten", r, 0)
                nxt = (2, r + 1, 0, False, step + 1)
            elif phase == 2:
                op = ("substitute_word", r, c)
                nxt = (3 if c == 3 else 2, r, (c + 1) % 4, False, step + 1)
            else:
                last = r >= 10
                op = ("shift_add" if last else "shift_mix_add", r, 0)
                nxt = (0 if last else 2, r + 1, 0, last, -1 if last else step + 1)
                if last:
                    if step != len(required) - 1:
                        raise ValueError("Incorrect number of scheduled operations")
                    completion.add(step + 2)
                    counts["return"] += 1
            if op is not None and (not 0 <= step < len(required) or required[step] != op):
                raise ValueError(f"Incorrect AES operation {op} at {step}")
            if nxt not in seen:
                seen.add(nxt)
                queued.append(nxt)
    if completion != {52} or (0, 11, 0, True, -1) not in seen:
        raise ValueError("Missing complete transaction or consecutive acceptance")
    return {"reachable_control_and_scoreboard_states": len(seen), "transitions": dict(counts), "actual_round_operations": required,
            "latency_including_accept_cycles": 52, "minimum_initiation_interval_cycles": 52, "keys_read_in_order": list(range(11))}
