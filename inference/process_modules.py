"""Explicit seasonal coordinates and the three tested process-descriptor sites.

The first version intentionally preserves the old feature definitions and
projection weights. This is an implementation refactor, not a new accuracy claim.
"""
import math
import torch
from torch import nn


def observed_state(x, mask, length):
    values = torch.where(mask[:, -length:], x[:, -length:], 0)
    count = mask[:, -length:].sum(1).clamp_min(1)
    mean = values.sum(1) / count
    variance = torch.where(
        mask[:, -length:], (x[:, -length:] - mean[:, None]).square(), 0
    ).sum(1) / count
    return mean, (variance + 1e-5).sqrt().clamp_min(.05)


def fixed_phase_calendar(calendar, phase):
    result = [calendar[..., 0]]
    for index, harmonic in [(1, 1), (3, 2)]:
        angle = phase[:, None] * harmonic
        sine, cosine = calendar[..., index], calendar[..., index + 1]
        result.extend([
            sine * angle.cos() + cosine * angle.sin(),
            cosine * angle.cos() - sine * angle.sin(),
        ])
    result.extend([calendar[..., 5], calendar[..., 6]])
    return torch.stack(result, -1)


class SeasonalReferenceModule(nn.Module):
    """One owner for historical subtraction and future background restoration."""
    def __init__(self, season, enabled=True):
        super().__init__()
        self.register_buffer('season', season)
        self.enabled = bool(enabled)
        if not self.enabled:
            self.season.zero_()  # Matches the original S0 construction.

    def prepare_history(self, x, mask, station_index, history, future):
        # The caller retains the original observed-only input fallback.
        coefficients = self.season[station_index]
        if not self.enabled:
            coefficients = torch.zeros_like(coefficients)
        provisional = x - torch.einsum('btk,bck->btc', history, coefficients)
        # Preserve the original fixed-zero phase arithmetic/calendar path.
        phase = (provisional[:, -1, 0] * 0).tanh() * (21 * 2 * math.pi / 365.2425)
        hc = fixed_phase_calendar(history, phase)
        fc = fixed_phase_calendar(future, phase)
        background = torch.einsum('btk,bck->btc', hc, coefficients)
        seasonal = torch.einsum('btk,bck->btc', fc, coefficients)
        return x - background, seasonal, hc, fc, phase

    def restore_future(self, anomaly_prediction, seasonal):
        return seasonal + anomaly_prediction


class ProcessDescriptorModule(nn.Module):
    """Multi-site explicit descriptors; identities/coverage/weather are retained.

    Disabling this module removes the tested numerical input coordinates, not
    the projections, raw history, normalisation, graph, or prediction head.
    """
    COORDINATES = {
        'encoder': (0, 1, 2, 3),
        'interaction': (0, 1, 3, 4, 6, 7, 9, 10, 14, 15),
        'future': (0, 1, 3, 4, 5, 7, 8, 9, 11),
    }

    def __init__(self, encoder, interaction, future, enabled=True, sites=None):
        super().__init__()
        # Adopt existing projections; do not consume random numbers or copy weights.
        self.encoder_projection = encoder
        self.interaction_projection = interaction
        self.future_projection = future
        self.enabled = bool(enabled)
        self.sites = dict(encoder=True, interaction=True, future=True)
        if sites is not None:
            if set(sites) - set(self.sites):
                raise ValueError('Unknown process descriptor injection site')
            self.sites.update(sites)

    def _select(self, feature, site):
        if self.enabled and self.sites[site]:
            return feature
        keep = torch.ones_like(feature)
        keep[..., self.COORDINATES[site]] = 0
        return feature * keep

    def encoder_condition(self, anomaly, mask, scale, station, variable):
        n = len(anomaly)
        m6, _ = observed_state(anomaly, mask, 6)
        m18, _ = observed_state(anomaly, mask, 18)
        feature = torch.stack([anomaly[:, -1], m6, m6 - m18, scale.log()], -1)
        feature = torch.cat([feature, station[:, None].expand(-1, 9, -1), variable], -1)
        return self.encoder_projection(self._select(feature, 'encoder')).reshape(n * 9, 1, 64)

    def interaction_condition(self, anomaly, mask, loc, scale, weather):
        fields = []
        for length in [6, 18, 60]:
            mean, std = observed_state(anomaly, mask, length)
            fields.extend([
                (mean - loc) / scale, torch.log(std / scale),
                mask[:, -length:].float().mean(1),
            ])
        fields.extend([
            torch.asinh(loc), scale.log(), weather.mean((1, 2))[:, None].expand(-1, 9),
            weather[:, -6:].mean((1, 2))[:, None].expand(-1, 9),
            mask[:, -6:].float().mean(1) - mask.float().mean(1),
            torch.asinh(anomaly[:, -1]), torch.asinh(anomaly[:, -1] - loc),
        ])
        return self.interaction_projection(self._select(torch.stack(fields, -1), 'interaction'))

    def future_condition(self, anomaly, mask, loc, scale):
        moments = []
        for length in [6, 18, 60]:
            mean, std = observed_state(anomaly, mask, length)
            fraction = mask[:, -length:].to(anomaly.dtype).mean(1)
            moments.extend([
                (mean - loc) / scale, torch.log(std / scale), fraction,
                torch.asinh(mean),
            ])
        return self.future_projection(self._select(torch.stack(moments, -1), 'future'))


PREFIX_MAP = {
    'core.state_condition.': 'pdm.encoder_projection.',
    'processor.state_map.': 'pdm.interaction_projection.',
    'decoder.statistics.': 'pdm.future_projection.',
}


def convert_state_dict(values, reverse=False):
    """Lossless, explicit checkpoint-key conversion; tensors are not altered."""
    mapping = {v: k for k, v in PREFIX_MAP.items()} if reverse else PREFIX_MAP
    result = {}
    for key, value in values.items():
        if key == ('srm.season' if reverse else 'season'):
            target = 'season' if reverse else 'srm.season'
        else:
            target = key
            for before, after in mapping.items():
                if key.startswith(before):
                    target = after + key[len(before):]
                    break
        if target in result:
            raise ValueError('Duplicate converted checkpoint key: ' + target)
        result[target] = value
    return result
