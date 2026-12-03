"""Exact query-chunked attention with activation recomputation, unchanged weights."""
import math
from types import MethodType
import torch
from torch.utils.checkpoint import checkpoint


def chunk_attention(query, key, value, bias, valid):
    scores = query @ key.transpose(-2, -1) / math.sqrt(query.shape[-1]) + bias
    scores = scores.masked_fill(~valid[:, None, None, :], -1e4)
    return torch.softmax(scores, dim=-1) @ value


def forward(self, x, bias, valid_mask):
    batch, length, _ = x.shape
    q, k, v = self.qkv(self.norm_attention(x)).view(batch, length, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
    pieces = []
    for start in range(0, length, 128):
        args = (q[:, :, start:start + 128], k, v, bias[:, :, start:start + 128], valid_mask)
        # Recompute only attention activations. Full nodes, edges, hierarchy and
        # readout remain present; there is no PPA graph crop or approximation.
        piece = checkpoint(chunk_attention, *args, use_reentrant=False) if torch.is_grad_enabled() else chunk_attention(*args)
        pieces.append(piece)
    attended = torch.cat(pieces, dim=2).transpose(1, 2).reshape(batch, length, self.hidden)
    x = x + self.dropout(self.output(attended))
    x = x + self.dropout(self.ffn(self.norm_ffn(x)))
    return x * valid_mask[..., None]


def install(model):
    for block in [*model.node_blocks, *model.group_blocks]:
        block.forward = MethodType(forward, block)
    return model
