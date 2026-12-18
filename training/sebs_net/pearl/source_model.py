"""Forecast-bearing seasonal/process framework with no standalone base forecast.

The process mapping produces all 42 anomaly values. Its framework replacement
is a learned fixed temporal projection, not zero output or an untrained deletion.
"""
import math
import torch
from torch import nn

import reference_model as reference

CONFIG = reference.CONFIG


class ConditionalTrajectoryMapping(nn.Module):
    """State-selected bank of complete historical-to-future operators.

    A global-gate bank is the capacity control. A single learned projection is
    the declared whole-mapping replacement. Only the selected path is evaluated.
    """
    def __init__(self, donor, mode, experts=4):
        super().__init__()
        assert mode in ['conditional', 'fixed_bank', 'generic']
        self.mode = mode
        self.experts = experts
        self.raw_patch = donor.raw_patch
        self.norm = donor.norm
        self.calendar = donor.calendar
        # [expert, horizon, flattened historical feature]
        weights = torch.randn(experts, 42, 11 * 64) * .002
        self.weight_bank = nn.Parameter(weights)
        self.bias_bank = nn.Parameter(torch.zeros(experts, 42))
        self.fixed_logits = nn.Parameter(torch.zeros(9, 42, experts))
        self.state_norm = nn.LayerNorm(64)
        self.state_gate = nn.Linear(64, 42 * experts)
        self.calendar_gate = nn.Linear(10, experts, bias=False)
        nn.init.zeros_(self.state_gate.weight)
        nn.init.zeros_(self.state_gate.bias)
        nn.init.zeros_(self.calendar_gate.weight)
        self.generic = nn.Linear(11 * 64, 42)
        with torch.no_grad():
            self.generic.weight.copy_(self.weight_bank.mean(0))
            self.generic.bias.copy_(self.bias_bank.mean(0))
        self.latest = {}

    def forward(self, tokens, anomaly, mask, loc, scale, future_calendar, horizon, descriptors):
        n = len(tokens)
        normalized = torch.where(mask, (anomaly - loc[:, None]) / scale[:, None], 0)
        raw = self.raw_patch(normalized.transpose(1, 2).reshape(n, 9, 10, 6))
        state = descriptors.future_condition(anomaly, mask, loc, scale)
        tokens = tokens + torch.cat([raw, state[:, :, None]], 2)
        features = self.norm(tokens).flatten(-2)
        date = torch.cat([future_calendar, horizon[None].expand(n, -1, -1)], -1)
        if self.mode == 'generic':
            future = self.generic(features)
            diagnostics = {}
        else:
            operators = torch.einsum('bcd,khd->bchk', features, self.weight_bank)
            operators = operators + self.bias_bank.T[None, None]
            logits = self.fixed_logits[None].expand(n, -1, -1, -1)
            if self.mode == 'conditional':
                context = self.state_norm(tokens.mean(2) + state)
                strength = CONFIG.get('gate_strength', 1.0)
                logits = logits + strength * self.state_gate(context).reshape(n, 9, 42, self.experts)
                logits = logits + strength * self.calendar_gate(date)[:, None]
            gate = logits.softmax(-1)
            future = (operators * gate).sum(-1)
            diagnostics = dict(trajectory_gate=gate.detach())
        future = future.transpose(1, 2) + self.calendar(date)
        out = loc[:, None] + scale[:, None] * future
        self.latest = dict(**diagnostics, predicted_anomaly=out.detach())
        return out

    def inactive_prefixes(self, prefix):
        if self.mode == 'generic':
            return [prefix + name for name in ['weight_bank', 'bias_bank', 'fixed_logits',
                                               'state_norm.', 'state_gate.', 'calendar_gate.']]
        result = [prefix + 'generic.']
        if self.mode == 'fixed_bank':
            result += [prefix + name for name in ['state_norm.', 'state_gate.', 'calendar_gate.']]
        return result


class ProcessPredictionModule(nn.Module):
    """One owner of process descriptors, historical interactions and forecast map."""
    def __init__(self, donor, mode):
        super().__init__()
        self.descriptors = donor.pdm
        self.interaction = donor.processor
        self.mapping = ConditionalTrajectoryMapping(donor.decoder, mode)
        self.latest = {}

    def organize_history(self, tokens, anomaly, mask, loc, scale, weather):
        return self.interaction(tokens, anomaly, mask, loc, scale, weather, self.descriptors)

    def forward(self, tokens, anomaly, mask, loc, scale, future_calendar, horizon):
        prediction = self.mapping(tokens, anomaly, mask, loc, scale,
                                  future_calendar, horizon, self.descriptors)
        self.latest = dict(**self.interaction.latest, **self.mapping.latest)
        return prediction


class WaterStateLite(nn.Module):
    def __init__(self, stations, initial=None):
        super().__init__()
        # Source constructor preserves the original TimeXer architecture and
        # all historical descriptor definitions. The old decoder is not kept
        # as a separate forecast path.
        donor = reference.WaterStateLite(stations, initial)
        self.core = donor.core
        self.srm = donor.srm
        self.station = donor.station
        self.variable = donor.variable
        self.register_buffer('horizon', donor.horizon)
        self.process = ProcessPredictionModule(donor, CONFIG['trajectory_mode'])
        self.latest = {}

    def forward(self, batch):
        x = batch['x']
        mask = batch['observed_mask'].bool()
        n = len(x)
        fallback, _ = reference.state(x, mask, 60)
        clean = torch.where(mask, x, fallback[:, None])
        anomaly, seasonal, hc, fc, phase = self.srm.prepare_history(
            clean, mask, batch['station_index'], batch['history_calendar'], batch['future_calendar'])
        station = self.station(batch['station_index'])
        variable = self.variable.weight[None].expand(n, -1, -1)
        tokens, loc, scale = self.core(anomaly, mask, batch['weather'], hc,
                                       station, variable, self.process.descriptors)
        tokens = self.process.organize_history(tokens, anomaly, mask, loc, scale, batch['weather'])
        base = self.process(tokens, anomaly, mask, loc, scale, fc, self.horizon)
        prediction = self.srm.restore_future(base, seasonal)
        self.latest = dict(**self.process.latest, seasonal_background=seasonal.detach())
        return dict(prediction=prediction, base=base, seasonal=seasonal)

    def auxiliary_loss(self, batch, out):
        return out['prediction'].sum() * 0

    def active_parameter_count(self):
        excluded = self.process.mapping.inactive_prefixes('process.mapping.')
        return sum(p.numel() for name, p in self.named_parameters()
                   if not any(name.startswith(k) for k in excluded))
