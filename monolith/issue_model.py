"""Small shared scorer of legal issue choices on observed accelerator states."""
from __future__ import annotations

import torch
from torch import nn

from .issue_choices import FEATURE_NAMES, action_features, legal_actions, legality


class IssueChoiceScorer(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.hidden = hidden
        self.network = nn.Sequential(nn.Linear(len(FEATURE_NAMES), hidden), nn.SiLU(),
                                     nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, candidate_features):
        return self.network(candidate_features).squeeze(-1)

    def score_actions(self, state, actions):
        """Illegal actions get -inf and cannot participate in selection or loss."""
        device = next(self.parameters()).device
        valid = [legality(state, action)["legal"] for action in actions]
        features = [action_features(state, action) if ok else [0.] * len(FEATURE_NAMES)
                    for action, ok in zip(actions, valid)]
        logits = self(torch.tensor(features, dtype=torch.float32, device=device))
        return logits.masked_fill(~torch.tensor(valid, dtype=torch.bool, device=device), -torch.inf)

    @torch.no_grad()
    def choose(self, state):
        actions = legal_actions(state)
        if not actions:
            raise ValueError("No legal issue action")
        scores = self.score_actions(state, actions)
        return {"action": actions[int(scores.argmax())], "actions": actions,
                "scores": scores.cpu().tolist()}


def equivalence_class_loss(logits, positive_class_mask):
    """One source choice supervises its entire interchangeable action class."""
    positive = torch.as_tensor(positive_class_mask, dtype=torch.bool, device=logits.device)
    if logits.ndim != 1 or positive.shape != logits.shape or not positive.any():
        raise ValueError("Expected one legal candidate vector and a nonempty equivalent target class")
    return torch.logsumexp(logits, 0) - torch.logsumexp(logits[positive], 0)
