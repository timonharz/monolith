"""Fit and decode a shared, grammar-masked action policy using verified non-AES programs."""
import json
import math
from collections import defaultdict

import torch
from torch import nn


def action_token(action):
    return json.dumps(action, sort_keys=True, separators=(",", ":"))


def canonical(family, program):
    if program[-1]["op"].lower() != "stop":
        raise ValueError("Missing terminator")
    actions = program[:-1]
    if family == "crc":
        split, left, right = actions
        compact = [split] + [a for a in (left, right) if a["style"] != "LOOP"]
        defaults = {i: {"op": "set_xor_style", "stage": i, "style": "LOOP"} for i in (0, 1)}
        defaults.update({a["stage"]: a for a in compact[1:]})
        if [compact[0], defaults[0], defaults[1]] != actions:
            raise ValueError("CRC default expansion changed a measured design")
        actions = compact
    return tuple(action_token(a) for a in [*actions, {"op": "STOP"}])


def action_order(token):
    obj = json.loads(token)
    return (obj["op"] != "STOP", obj["op"],
            next((obj[k] for k in ("column", "unsigned_value", "after_lsb_bits", "stage") if k in obj), -1))


def prefix_features(programs, vectors):
    prefixes = defaultdict(lambda: defaultdict(list))
    for key, program in programs.items():
        for i, action in enumerate(program):
            prefixes[program[:i]][action].append(key)
    depth = max(map(len, programs.values()))
    groups = {}
    for prefix, choices in prefixes.items():
        actions = sorted(choices, key=action_order)
        ids = sorted(key for keys in choices.values() for key in keys)
        parent = torch.stack([vectors[k] for k in ids]).mean(0)
        features = []
        for i, action in enumerate(actions):
            members = choices[action]
            avg = torch.stack([vectors[k] for k in sorted(members)]).mean(0)
            extra = [float(json.loads(action)["op"] == "STOP"), len(prefix)/depth,
                     len(members)/len(ids), i/max(1, len(actions)-1)]
            features.append(torch.cat([avg-parent, parent.new_tensor(extra)]))
        groups[prefix] = (actions, torch.stack(features))
    return groups


def select_targets(records, incumbents):
    parent_area = min(v[1] for v in incumbents)
    period = min(v[2] for v in incumbents)
    improved = [k for k, v in records.items() if v["metrics"]["area"] < parent_area]
    feasible = [k for k in improved if records[k]["metrics"]["operating_period_ns"] <= period]
    def cost(k):
        m = records[k]["metrics"]
        return m["area"], m["operating_period_ns"]
    if feasible:
        order, pool, rule = cost, feasible, "area_saving_within_clock"
    else:
        def dominated(k):
            a, t = cost(k)
            return any(b <= a and s <= t and (b < a or s < t) for b, s in map(cost, improved))
        order = lambda k: tuple(reversed(cost(k)))
        pool = [k for k in improved if not dominated(k)]
        rule = "area_saving_pareto_clock_tradeoff"
    if not pool:
        raise ValueError("No verified positive examples")
    pool.sort(key=lambda k: (*order(k), k))
    cutoff = order(pool[math.ceil(len(pool)/4)-1])
    return {"rule": rule, "incumbent_area": parent_area, "incumbent_period_ns": period,
            "pool": pool, "targets": [k for k in pool if order(k) <= cutoff]}


def fit(groups, programs, targets, dev, checkpoint):
    fit_groups = [value[1] for family in targets for value in groups[family].values() if len(value[0]) > 1]
    all_x = torch.cat(fit_groups)
    center = all_x.mean(0)
    std = all_x.std(0, unbiased=False)
    scale = torch.where(std > 1e-6, std, torch.ones_like(std))
    keep = std > 1e-6
    def normalized(x):
        return (((x-center)/scale).clamp(-5, 5)*keep).to(dev)
    rows = []
    for family, spec in targets.items():
        for key in spec["targets"]:
            program = programs[family][key]
            terms = []
            for i, action in enumerate(program):
                choices, x = groups[family][program[:i]]
                if len(choices) > 1:
                    terms.append((normalized(x), choices.index(action)))
            if not terms:
                raise ValueError("Success program has no learning decisions")
            for x, label in terms:
                rows.append((x, label, 1/(len(targets)*len(spec["targets"])*len(terms))))
    torch.manual_seed(20261203)
    head = nn.Sequential(nn.Linear(center.numel(), 16), nn.Tanh(), nn.Linear(16, 1)).to(dev)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.003, weight_decay=.01)
    history = []
    for _ in range(64):
        optimizer.zero_grad(set_to_none=True)
        loss = sum(-w * head(x).flatten().log_softmax(0)[label] for x, label, w in rows)
        loss.backward()
        if any(p.grad is None or p.grad.device.type != "mps" for p in head.parameters()):
            raise ValueError("Edit-imitation gradient device mismatch")
        optimizer.step()
        history.append(loss.detach())
    losses = torch.stack(history).cpu().tolist()
    if not all(map(math.isfinite, losses)):
        raise ValueError("Nonfinite imitation loss")
    torch.save({"state_dict": {k: v.detach().cpu() for k,v in head.state_dict().items()}, "center": center,
                "scale": scale, "keep": keep, "updates": 64, "seed": 20261203, "targets": targets,
                "input_dimension": center.numel(), "hidden": 16, "loss": losses}, checkpoint)
    head.eval()
    traces, probabilities = [], {}
    with torch.inference_mode():
        for prefix, (options, x) in groups["aes"].items():
            ps = head(normalized(x)).flatten().softmax(0).cpu().tolist()
            traces.append({"prefix": list(prefix), "legal_actions": options, "probabilities": ps})
            probabilities[prefix] = dict(zip(options, ps, strict=True))
    joint = {k: math.prod(probabilities[p[:i]][a] for i,a in enumerate(p)) for k,p in programs["aes"].items()}
    if not math.isclose(sum(joint.values()), 1, abs_tol=1e-5):
        raise ValueError("Incomplete program distribution")
    return joint, traces, losses
