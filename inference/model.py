"""Selected SeProT-Net inference graph with shared season and encoder state."""
from pathlib import Path
from types import SimpleNamespace
import math
import sys
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent/'vendor/TSL'))
from models.TimeXer import Model as OfficialTimeXer
from process_modules import SeasonalReferenceModule, ProcessDescriptorModule, observed_state
from reliability_attention import ReliabilityAttention, historical_key_reliability


class HistoricalEncoder(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        config = SimpleNamespace(task_name='long_term_forecast', features='M', seq_len=60,
            pred_len=378, enc_in=9, d_model=64, d_ff=128, n_heads=4, e_layers=2,
            dropout=dropout, factor=3, activation='gelu', embed='timeF', freq='h',
            use_norm=False, patch_len=6)
        self.network = OfficialTimeXer(config)
        self.network.head = nn.Identity()
        self.mask_patch = nn.Linear(6, 64, bias=False)
        nn.init.zeros_(self.mask_patch.weight)
        for layer in self.network.encoder.layers:
            layer.self_attention.inner_attention = ReliabilityAttention(heads=4, dropout=dropout)

    def forward(self, anomaly, mask, weather, calendar, station, variable, descriptors):
        n = len(anomaly)
        loc, scale = observed_state(anomaly, mask, 60)
        loc, scale = loc.detach(), scale.detach()
        normalized = torch.where(mask, (anomaly-loc[:, None])/scale[:, None], 0)
        tokens, variables = self.network.en_embedding(torch.asinh(normalized).transpose(1, 2))
        patchmask = mask.transpose(1, 2).reshape(n*9, 10, 6).to(anomaly.dtype)
        condition = descriptors.encoder_condition(anomaly, mask, scale, station, variable)
        tokens = torch.cat([tokens[:, :10]+self.mask_patch(patchmask), tokens[:, 10:]+condition], 1)
        context = torch.cat([torch.asinh(normalized), mask.to(anomaly.dtype), weather, calendar[..., 1:]], -1)
        cross = self.network.ex_embedding(context, None)
        encoded = self.network.encoder(tokens, cross, x_mask=historical_key_reliability(mask))
        return encoded.reshape(n, variables, 11, 64), loc, scale


class TokenFeedForward(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(64)
        self.ffn = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 64))

    def forward(self, tokens):
        return tokens+self.ffn(self.norm(tokens))


class TrajectoryMapping(nn.Module):
    def __init__(self, gate_strength):
        super().__init__()
        self.gate_strength = gate_strength
        self.raw_patch = nn.Linear(6, 64, bias=False)
        self.norm = nn.LayerNorm(64)
        self.calendar = nn.Linear(10, 1, bias=False)
        self.weight_bank = nn.Parameter(torch.randn(4, 42, 11*64)*.002)
        self.bias_bank = nn.Parameter(torch.zeros(4, 42))
        self.fixed_logits = nn.Parameter(torch.zeros(9, 42, 4))
        self.state_norm = nn.LayerNorm(64)
        self.state_gate = nn.Linear(64, 42*4)
        self.calendar_gate = nn.Linear(10, 4, bias=False)
        nn.init.zeros_(self.state_gate.weight)
        nn.init.zeros_(self.state_gate.bias)
        nn.init.zeros_(self.calendar_gate.weight)
        nn.init.zeros_(self.calendar.weight)

    def forward(self, tokens, anomaly, mask, loc, scale, calendar, horizon, descriptors):
        n = len(tokens)
        normalized = torch.where(mask, (anomaly-loc[:, None])/scale[:, None], 0)
        raw = self.raw_patch(normalized.transpose(1, 2).reshape(n, 9, 10, 6))
        state = descriptors.future_condition(anomaly, mask, loc, scale)
        tokens = tokens+torch.cat([raw, state[:, :, None]], 2)
        features = self.norm(tokens).flatten(-2)
        date = torch.cat([calendar, horizon[None].expand(n, -1, -1)], -1)
        candidates = torch.einsum('bcd,khd->bchk', features, self.weight_bank)
        candidates = candidates+self.bias_bank.T[None, None]
        logits = self.fixed_logits[None].expand(n, -1, -1, -1)
        context = self.state_norm(tokens.mean(2)+state)
        logits = logits+self.gate_strength*self.state_gate(context).reshape(n, 9, 42, 4)
        logits = logits+self.gate_strength*self.calendar_gate(date)[:, None]
        weights = logits.softmax(-1)
        future = (candidates*weights).sum(-1).transpose(1, 2)+self.calendar(date)
        return loc[:, None]+scale[:, None]*future


class ProcessPrediction(nn.Module):
    def __init__(self, config):
        super().__init__()
        encoder_projection = nn.Sequential(nn.LayerNorm(20), nn.Linear(20, 32), nn.GELU(), nn.Linear(32, 64))
        nn.init.zeros_(encoder_projection[-1].weight)
        nn.init.zeros_(encoder_projection[-1].bias)
        future_projection = nn.Sequential(nn.Linear(12, 32), nn.GELU(), nn.Linear(32, 64))
        self.descriptors = ProcessDescriptorModule(encoder_projection, None, future_projection,
            enabled=config['factor_descriptors'], sites=config['descriptor_sites'])
        self.interaction = TokenFeedForward(config['dropout'])
        self.mapping = TrajectoryMapping(config['gate_strength'])


class SeProTNet(nn.Module):
    """Use the compact checkpoint; fresh RNG initialization differs from archived training."""
    def __init__(self, config, seasonal_coefficients=None):
        super().__init__()
        self.core = HistoricalEncoder(config['dropout'])
        season = torch.zeros(config['expected_stations'], 9, 7)
        if seasonal_coefficients is not None:
            season.copy_(torch.as_tensor(seasonal_coefficients))
        self.srm = SeasonalReferenceModule(season, config['factor_season'])
        self.station = nn.Embedding(config['expected_stations'], 8)
        self.variable = nn.Embedding(9, 8)
        h = torch.arange(1., 43.)
        self.register_buffer('horizon', torch.stack([h/42, torch.log1p(h)/math.log(43), 1/(h+1)], -1))
        self.process = ProcessPrediction(config)

    def forward(self, batch):
        x, mask = batch['x'], batch['observed_mask'].bool()
        fallback, _ = observed_state(x, mask, 60)
        clean = torch.where(mask, x, fallback[:, None])
        anomaly, seasonal, history, future, _ = self.srm.prepare_history(clean, mask,
            batch['station_index'], batch['history_calendar'], batch['future_calendar'])
        station = self.station(batch['station_index'])
        variable = self.variable.weight[None].expand(len(x), -1, -1)
        tokens, loc, scale = self.core(anomaly, mask, batch['weather'], history,
                                       station, variable, self.process.descriptors)
        tokens = self.process.interaction(tokens)
        base = self.process.mapping(tokens, anomaly, mask, loc, scale, future,
                                    self.horizon, self.process.descriptors)
        return dict(prediction=self.srm.restore_future(base, seasonal), base=base, seasonal=seasonal)

    def active_parameter_count(self):
        return sum(p.numel() for p in self.parameters())
