"""Versioned typed source-edit catalog; original decoder dimensions stay fixed."""
import torch
from torch.nn import functional as F
from common import TRAIN
from typed_edit_decoder import TypedEditDecoder

SCHEMA = "monolith-source-edit-catalog-v1"
ORIGINAL = TRAIN / "typed-edit-decoder-pilot/checkpoint.pt"


def initialize(seed):
    saved = torch.load(ORIGINAL, map_location="cpu", weights_only=False)
    config = saved["model_config"]
    model = TypedEditDecoder(**config)
    model.load_state_dict(saved["model_state"], strict=True)
    # Argument identities refer to source transformations in this adapter, not
    # to the historical N=2 architecture catalog. Reinitialize these rows only.
    generator = torch.Generator(device="cpu").manual_seed(seed + 810)
    with torch.no_grad():
        for weight in (model.machine_arguments.weight, model.hierarchy_arguments.weight):
            weight.copy_(torch.randn(weight.shape, generator=generator) * .02)
        model.objective_embedding.weight[1].copy_(torch.randn(model.hidden, generator=generator) * .02)
    return model, config


def task_of(program):
    op = program[0]["op"]
    return "aes" if op == "share_column_parity" else "crc" if op == "split_byte_update" else "uart" if op == "set_parameter" else None


def actions(program):
    values = []
    for op in program:
        if op["op"].lower() == "stop": values.append((2, -1))
        elif op["op"] == "share_column_parity": values.append((0, op["column"]))
        elif op["op"] == "set_parameter": values.append((0, op["unsigned_value"] - 4))
        elif op["op"] == "split_byte_update": values.append((0, op["after_lsb_bits"] - 1))
        elif op["op"] == "set_xor_style": values.append((1, 2 * op["stage"] + int(op["style"] == "REDUCTION")))
        else: raise ValueError("Unsupported typed source edit")
    if not values or values[-1] != (2, -1): raise ValueError("A typed script must terminate")
    return values


def grammar(task, prefix):
    if prefix and prefix[-1][0] == 2: return {}, []
    if task in {"aes", "sha3"}:
        previous = prefix[-1][1] if prefix else -1
        options = list(range(previous + 1, 4 if task == "aes" else 5))
        return ({0: options} if options else {}), ([0, 2] if options else [2])
    if task == "uart": return ({0: list(range(20))}, [0, 2]) if not prefix else ({}, [2])
    if task == "crc":
        if not prefix: return {0: list(range(7))}, [0, 2]
        if len(prefix) == 1: return {1: [0, 1]}, [1]
        if len(prefix) == 2: return {1: [2, 3]}, [1]
        return {}, [2]
    raise ValueError("Unknown functional source-edit catalog")


def score(model, memory, mask, objective, program, task=None):
    target = actions(program); task = task or task_of(program)
    device = memory.device
    prefix = [(3, -1)] + target[:-1]
    ops = torch.tensor([[v[0] for v in prefix]], device=device)
    args = torch.tensor([[v[1] for v in prefix]], device=device)
    out = model(memory, mask, torch.tensor([objective], device=device), ops, args)
    losses = []
    for i, (op, argument) in enumerate(target):
        options, valid_ops = grammar(task, target[:i])
        if op not in valid_ops or (op != 2 and argument not in options[op]): raise ValueError("Illegal teacher-forced target")
        losses.append(-F.log_softmax(out["op_logits"][0, i, valid_ops], dim=-1)[valid_ops.index(op)])
        if op != 2:
            logits = out["machine_logits"] if op == 0 else out["hierarchy_logits"]
            losses.append(-F.log_softmax(logits[0, i, options[op]], dim=-1)[options[op].index(argument)])
    # Sum is the actual constrained sequence NLL. Use normalized NLL for training
    # so six-token scripts do not silently dominate two-token scripts.
    return torch.stack(losses).sum(), len(losses)
