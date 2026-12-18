"""Isolated interaction replacements for the encoder-only SeProT-Net backbone.

The original per-token normalization and FFN are retained in every variant.
STAR is the unmodified class extracted from the pinned official SOFTS source.
Neither replacement adds explicit concentration descriptors outside the encoder.
"""
import torch
from torch import nn
from softs_star import STAR


class InteractionReplacement(nn.Module):
    def __init__(self, donor, mode, seed):
        super().__init__()
        assert mode in ['none', 'rsli_rezero', 'star_rezero']
        self.mode = mode
        self.norm = donor.norm
        self.ffn = donor.ffn
        self.latest = {}
        if mode != 'none':
            self.cross_alpha = nn.Parameter(torch.zeros(()))
        if mode == 'rsli_rezero':
            self.q, self.k, self.v = donor.q, donor.k, donor.v
            self.output = donor.output
            self.lagged_state = donor.lagged_state
            self.register_buffer('allowed', donor.allowed)
        elif mode == 'star_rezero':
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed + 71001)
                self.star = STAR(64, 32)

    def forward(self, tokens, anomaly, mask, loc, scale, weather, descriptors):
        if self.mode == 'none':
            processed = tokens
            self.latest = {}
        elif self.mode == 'rsli_rezero':
            # Exact original RSLI increment, with one additional ReZero scalar.
            stats = descriptors.interaction_condition(anomaly, mask, loc, scale, weather)
            summary = self.norm(tokens.mean(2) + stats)
            logits = self.q(summary) @ self.k(summary).transpose(-2, -1) / 8
            reliability = mask.float().mean(1)
            allowed = self.allowed[None] & (reliability[:, None, :] > 0)
            allowed = allowed | torch.eye(9, device=tokens.device, dtype=torch.bool)[None]
            logits = logits + reliability[:, None, :].clamp_min(.001).log()
            chosen = logits.masked_fill(~allowed, -1e6).topk(3, dim=-1).indices
            selected = torch.zeros_like(allowed).scatter_(-1, chosen, True) & allowed
            weight = logits.masked_fill(~selected, -1e6).softmax(-1)
            message = torch.einsum('bcj,bjpd->bcpd', weight, self.v(tokens))
            delta = self.output(message) + self.lagged_state(anomaly, mask, loc, scale, summary, weight)
            processed = tokens + self.cross_alpha * delta
            self.latest = dict(variable_attention=weight.detach(), observation_reliability=reliability.detach(),
                               cross_alpha=self.cross_alpha.detach(), **self.lagged_state.latest)
        else:
            n, channels, patches, hidden = tokens.shape
            assert (channels, patches, hidden) == (9, 11, 64)
            # Exchange channels at the same historical patch; leave global token
            # unchanged by STAR. The shared per-token FFN still processes it.
            inputs = self.norm(tokens[:, :, :10]).permute(0, 2, 1, 3).reshape(n * 10, 9, 64)
            delta, _ = self.star(inputs)
            delta = delta.reshape(n, 10, 9, 64).permute(0, 2, 1, 3)
            delta = torch.cat([delta, torch.zeros_like(tokens[:, :, 10:])], 2)
            processed = tokens + self.cross_alpha * delta
            self.latest = dict(cross_alpha=self.cross_alpha.detach())
        return processed + self.ffn(self.norm(processed))
