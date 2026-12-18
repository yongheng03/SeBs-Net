"""Past-only within-station variable-lag messages; no prediction head.

An independent adaptation of graph/temporal dependency factorization, not a
reproduction of Graph WaveNet or MTGNN. Experimental until a controlled fit.
"""
import torch
from torch import nn


class LaggedStateMessage(nn.Module):
    def __init__(self):
        super().__init__()
        self.lags = (0, 1, 3, 6)
        # Adding this module must not perturb subsequent A0 initial tensors.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2026)
            self.query = nn.Linear(64, 4*8)
            self.key = nn.Linear(64, 8)
            self.value = nn.Linear(6, 64, bias=False)
            self.output = nn.Linear(64, 64)
            nn.init.zeros_(self.output.weight)
            nn.init.zeros_(self.output.bias)
        self.latest = {}

    def lag_differences(self, anomaly, mask, loc, scale):
        # Mask first: poison at missing observations cannot affect a valid pair.
        normalized = torch.where(mask, (anomaly-loc[:, None])/scale[:, None], 0)
        differences = []
        for lag in self.lags:
            if lag == 0:
                delayed, available = normalized, mask
            else:
                delayed = torch.cat([torch.zeros_like(normalized[:, :lag]), normalized[:, :-lag]], 1)
                available = torch.cat([torch.zeros_like(mask[:, :lag]), mask[:, :-lag]], 1)
            differences.append(torch.where(mask & available, delayed-normalized, 0))
        # [batch, source variable, historical patch, lag, six values]
        return torch.stack(differences, 3).permute(0, 2, 1, 3).reshape(
            len(anomaly), 9, 10, 6, 4).transpose(-1, -2)

    def forward(self, anomaly, mask, loc, scale, summary, graph):
        n = len(anomaly)
        assert anomaly.shape == mask.shape == (n, 60, 9)
        assert summary.shape == (n, 9, 64) and graph.shape == (n, 9, 9)
        query = self.query(summary).reshape(n, 9, 4, 8)
        key = self.key(summary)
        scores = torch.einsum('bcli,bji->bcjl', query, key)/(8**.5)
        probability = scores.softmax(-1)
        values = self.value(self.lag_differences(anomaly, mask, loc, scale))
        messages = torch.einsum('bcj,bcjl,bjpld->bcpd', graph, probability, values)
        output = self.output(messages)
        # Global token is unchanged; only historical representations are updated.
        output = torch.cat([output, torch.zeros_like(output[:, :, :1])], 2)
        self.latest = dict(lag_probability=probability.detach(), lag_update=output.detach())
        return output
