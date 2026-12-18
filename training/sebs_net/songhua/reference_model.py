"""SRM/PDM refactor of the frozen point forecaster; accuracy not re-estimated."""
import math
from process_modules import SeasonalReferenceModule, ProcessDescriptorModule, convert_state_dict
from lagged_state_message import LaggedStateMessage
from reliability_attention import ReliabilityAttention,historical_key_reliability
import json
CONFIG=json.loads((__import__("pathlib").Path(__file__).resolve().parent/"config.json").read_text())
import sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent/"vendor/TSL"))
from models.TimeXer import Model as OfficialTimeXer
import torch
from torch import nn


def phase_calendar(calendar,phase):
    result=[calendar[...,0]]
    for i,harmonic in [(1,1),(3,2)]:
        angle=phase[:,None]*harmonic
        sine,cosine=calendar[...,i],calendar[...,i+1]
        result.extend([sine*angle.cos()+cosine*angle.sin(),cosine*angle.cos()-sine*angle.sin()])
    result.extend([calendar[...,5],calendar[...,6]])
    return torch.stack(result,-1)


def state(x,mask,length):
    values=torch.where(mask[:,-length:],x[:,-length:],0)
    count=mask[:,-length:].sum(1).clamp_min(1)
    mean=values.sum(1)/count
    var=torch.where(mask[:,-length:],(x[:,-length:]-mean[:,None]).square(),0).sum(1)/count
    return mean,(var+1e-5).sqrt().clamp_min(.05)


class TimeXerFeatures(nn.Module):
    """Official TimeXer encoder, water endogenous tokens, historical-only context.

    Remove the official forecast head and return historical features only.
    Missing water values are mean-filled in anomaly coordinates; observed masks
    enter both patch embeddings and exogenous inverted tokens explicitly.
    """
    def __init__(self):
        super().__init__()
        config=SimpleNamespace(task_name='long_term_forecast',features='M',seq_len=60,
            pred_len=378,enc_in=9,d_model=64,d_ff=128,n_heads=4,e_layers=2,
            dropout=.1,factor=3,activation='gelu',embed='timeF',freq='h',use_norm=False,patch_len=6)
        self.network=OfficialTimeXer(config)
        self.network.head=nn.Identity()  # Encoding backbone is retained; old forecast head removed.
        self.state_condition=nn.Sequential(nn.LayerNorm(20),nn.Linear(20,32),nn.GELU(),nn.Linear(32,64))
        nn.init.zeros_(self.state_condition[-1].weight);nn.init.zeros_(self.state_condition[-1].bias)
        self.mask_patch=nn.Linear(6,64,bias=False)
        nn.init.zeros_(self.mask_patch.weight)
        for layer in self.network.encoder.layers:
            layer.self_attention.inner_attention=ReliabilityAttention(heads=4,dropout=.1)

    def forward(self,anomaly,mask,weather,calendar,station,variable,descriptors):
        n=len(anomaly)
        loc,scale=state(anomaly,mask,60);loc=loc.detach();scale=scale.detach()
        normalized=torch.where(mask,(anomaly-loc[:,None])/scale[:,None],0)
        net=self.network
        tokens,n_vars=net.en_embedding(torch.asinh(normalized).transpose(1,2))
        patchmask=mask.transpose(1,2).reshape(n*9,10,6).to(anomaly.dtype)
        condition=descriptors.encoder_condition(anomaly,mask,scale,station,variable)
        tokens=torch.cat([tokens[:,:10]+self.mask_patch(patchmask),tokens[:,10:]+condition],1)
        # Inverted embedding produces one token per historical context variable.
        context=torch.cat([torch.asinh(normalized),mask.to(anomaly.dtype),weather,calendar[...,1:]],-1)
        cross=net.ex_embedding(context,None)
        encoded=net.encoder(tokens,cross,x_mask=historical_key_reliability(mask)).reshape(n,n_vars,11,64)
        return encoded,loc,scale

class VariableStateProcessor(nn.Module):
    """Learned directed Top3 variable messages; nodes are variables, not stations."""
    def __init__(self):
        super().__init__();self.qkv=nn.Linear(64,192);self.output=nn.Linear(64,64)
        self.norm1=nn.LayerNorm(64);self.norm2=nn.LayerNorm(64)
        self.ffn=nn.Sequential(nn.Linear(64,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,64))
        self.dropout=nn.Dropout(.1);self.latest={}
        allowed=torch.ones(9,9,dtype=torch.bool);allowed[0]=False;allowed[0,0]=True
        self.register_buffer('allowed',allowed)
    def forward(self,tokens):
        n=len(tokens)
        # Process every patch/global token over variables; no raw token bypass.
        current=tokens.transpose(1,2).reshape(n*11,9,64)
        q,k,v=self.qkv(self.norm1(current)).chunk(3,-1)
        q,k,v=[a.reshape(-1,9,4,16).transpose(1,2) for a in [q,k,v]]
        logits=(q@k.transpose(-2,-1))/4
        logits=logits.masked_fill(~self.allowed[None,None],-1e6)
        chosen=logits.topk(3,dim=-1).indices
        selected=torch.zeros_like(logits,dtype=torch.bool).scatter_(-1,chosen,True)&self.allowed[None,None]
        weight=logits.masked_fill(~selected,-1e6).softmax(-1)
        message=(weight@v).transpose(1,2).reshape(-1,9,64)
        processed=current+self.dropout(self.output(message))
        processed=processed+self.dropout(self.ffn(self.norm2(processed)))
        self.latest={'variable_attention':weight.detach().reshape(n,11,4,9,9)}
        return processed.reshape(n,11,9,64).transpose(1,2)


class StateDynamics(nn.Module):
    """Input-conditioned feature separation followed by learned TX -> TY maps.

    Inspired by KUMA separation and PRO-DYN design principles. Not Koopman
    identification, not a stability claim, and not an implementation of either.
    """
    def __init__(self):
        super().__init__()
        self.basis=nn.Linear(64,64*8)
        self.coordinate=nn.Linear(64,8)
        self.norm=nn.LayerNorm(64)
        self.main=nn.Linear(11*64,42)
        self.detail=nn.Linear(11*64,42)
        self.state_coeff=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,32),nn.GELU(),nn.Linear(32,12))
        self.time_basis=nn.Parameter(torch.randn(2,6,42)*.02)
        self.calendar=nn.Linear(10,1,bias=False)
        self.raw_patch=nn.Linear(6,64,bias=False)
        self.statistics=nn.Sequential(nn.Linear(12,32),nn.GELU(),nn.Linear(32,64))
        for head in [self.main,self.detail]:
            nn.init.normal_(head.weight,std=.002);nn.init.zeros_(head.bias)
        nn.init.zeros_(self.calendar.weight)
        self.latest={}
    def forward(self,tokens,anomaly,mask,loc,scale,calendar,horizon,descriptors):
        n=len(tokens)
        normalized=torch.where(mask,(anomaly-loc[:,None])/scale[:,None],0)
        if CONFIG['amplitude_state']:
            # Uncompressed, genuinely observed normalized anomalies only.
            patch=normalized.transpose(1,2).reshape(n,9,10,6)
            raw=self.raw_patch(patch)
            stats=descriptors.future_condition(anomaly,mask,loc,scale)
            tokens=tokens+torch.cat([raw,stats[:,:,None]],2)
        h=self.norm(tokens)
        basis=self.basis(h).reshape(n,9,11,64,8)
        weights=self.coordinate(h).softmax(-1)
        dominant=(basis*weights[...,None,:]).sum(-1)
        residual=tokens-dominant
        a=self.main(dominant.flatten(-2))
        b=self.detail(residual.flatten(-2))
        coef=self.state_coeff(tokens.mean(2)).reshape(n,9,2,6)
        modulation=torch.einsum('bcir,irh->bcih',coef,self.time_basis)
        # Each component itself maps historical features directly to 42 values.
        a=a+modulation[:,:,0];b=b+modulation[:,:,1]
        date=torch.cat([calendar,horizon[None].expand(n,-1,-1)],-1)
        future=(a+b).transpose(1,2)+self.calendar(date)
        output=loc[:,None]+scale[:,None]*future
        self.latest=dict(dynamic_component=a.detach().transpose(1,2),
                         disturbance_component=b.detach().transpose(1,2),
                         state_mode_weights=weights.detach(),
                         dynamics_norm=dominant.detach().norm(dim=-1),
                         disturbance_norm=residual.detach().norm(dim=-1))
        return output

class ReliableStateProcessor(nn.Module):
    """Query/key depend on observed seasonal state; no inferred causal edges."""
    def __init__(self):
        super().__init__()
        self.state_map=nn.Sequential(nn.Linear(16,32),nn.GELU(),nn.Linear(32,64))
        self.q=nn.Linear(64,64);self.k=nn.Linear(64,64);self.v=nn.Linear(64,64)
        self.output=nn.Linear(64,64);self.norm=nn.LayerNorm(64)
        self.ffn=nn.Sequential(nn.Linear(64,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,64))
        allowed=torch.ones(9,9,dtype=torch.bool);allowed[0]=False;allowed[0,0]=True
        self.register_buffer('allowed',allowed);self.latest={}
        self.lagged_state=LaggedStateMessage()
    def forward(self,tokens,anomaly,mask,loc,scale,weather,descriptors):
        stats=descriptors.interaction_condition(anomaly,mask,loc,scale,weather)
        summary=self.norm(tokens.mean(2)+stats)
        logits=self.q(summary)@self.k(summary).transpose(-2,-1)/8
        reliability=mask.float().mean(1)
        allowed=self.allowed[None]& (reliability[:,None,:]>0)
        # Always keep a self edge, including the all-missing finite fallback.
        allowed=allowed|torch.eye(9,device=tokens.device,dtype=torch.bool)[None]
        logits=logits+reliability[:,None,:].clamp_min(.001).log()
        chosen=logits.masked_fill(~allowed,-1e6).topk(3,dim=-1).indices
        selected=torch.zeros_like(allowed).scatter_(-1,chosen,True)&allowed
        weight=logits.masked_fill(~selected,-1e6).softmax(-1)
        message=torch.einsum('bcj,bjpd->bcpd',weight,self.v(tokens))
        processed=tokens+self.output(message)+self.lagged_state(anomaly,mask,loc,scale,summary,weight)
        processed=processed+self.ffn(self.norm(processed))
        self.latest=dict(variable_attention=weight.detach(),observation_reliability=reliability.detach(),**self.lagged_state.latest)
        return processed

class WaterStateLite(nn.Module):
    def __init__(self,stations,initial=None):
        super().__init__();self.core=TimeXerFeatures();self.processor=ReliableStateProcessor() if CONFIG["reliable_relations"] else VariableStateProcessor();self.decoder=StateDynamics()
        self.register_buffer('season',torch.zeros(stations,9,7))
        if initial is not None:self.season.copy_(torch.as_tensor(initial))
        self.station=nn.Embedding(stations,8);nn.init.zeros_(self.station.weight)
        self.variable=nn.Embedding(9,8);nn.init.normal_(self.variable.weight,std=.02)
        self.phase=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,32),nn.GELU(),nn.Linear(32,1))
        nn.init.zeros_(self.phase[-1].weight);nn.init.zeros_(self.phase[-1].bias)
        h=torch.arange(1.,43.)
        self.register_buffer('horizon',torch.stack([h/42,torch.log1p(h)/math.log(43),1/(h+1)],-1))
        self.latest={}
        if not CONFIG['reliable_relations']:
            raise ValueError('Two-module refactor requires the frozen reliable-relations path')
        # Preserve optimiser and gradient-clipping iteration order as well as RNG.
        self._legacy_parameter_order=tuple(k for k,_ in self.named_parameters() if not k.startswith('phase.'))
        # Construction above remains in the frozen RNG order. Move ownership only.
        self.srm=SeasonalReferenceModule(self._buffers.pop('season'), CONFIG.get('factor_season', True))
        self.pdm=ProcessDescriptorModule(
            self.core._modules.pop('state_condition'),
            self.processor._modules.pop('state_map'),
            self.decoder._modules.pop('statistics'),
            enabled=CONFIG.get('factor_descriptors', True),
            sites=CONFIG.get('descriptor_sites'))
        del self.phase  # Frozen reference had already replaced this with ZeroPhase.
    def named_parameters(self, prefix='', recurse=True, remove_duplicate=True):
        parameters=dict(super().named_parameters(prefix=prefix,recurse=recurse,remove_duplicate=remove_duplicate))
        order=getattr(self,'_legacy_parameter_order',None)
        if order is None or not recurse:
            yield from parameters.items()
            return
        for old_key in order:
            converted=next(iter(convert_state_dict({old_key:None})))
            key=(prefix+'.' if prefix else '')+converted
            if key in parameters:
                yield key,parameters.pop(key)
        yield from parameters.items()
    def forward(self,b):
        x=b['x'];mask=b['observed_mask'].bool();sid=b['station_index'];n=len(x)
        fallback,_=state(x,mask,60);x=torch.where(mask,x,fallback[:,None])
        assert x.shape==mask.shape==b['weather'].shape==(n,60,9)
        history=b['history_calendar'];future=b['future_calendar'];station=self.station(sid)
        anomaly,seasonal,hc,fc,phase=self.srm.prepare_history(x,mask,sid,history,future)
        tokens,loc,scale=self.core(anomaly,mask,b['weather'],hc,station,self.variable.weight[None].expand(n,-1,-1),self.pdm)
        if CONFIG['reliable_relations']:
            processed=self.processor(tokens,anomaly,mask,loc,scale,b['weather'],self.pdm)
        else:
            processed=self.processor(tokens)
        anomaly_prediction=self.decoder(processed,anomaly,mask,loc,scale,fc,self.horizon,self.pdm)
        prediction=self.srm.restore_future(anomaly_prediction,seasonal)
        self.latest=dict(phase_days=(phase*365.2425/(2*math.pi)).detach(),
            **self.processor.latest,**self.decoder.latest)
        for index,layer in enumerate(self.core.network.encoder.layers):
            values=layer.self_attention.inner_attention.latest
            self.latest[f'encoder_key_bias_{index}']=values['key_bias'].reshape(n,9,4,11)
            self.latest[f'encoder_attention_{index}']=values['attention'].reshape(n,9,4,11,11)
        return dict(prediction=prediction,base=anomaly_prediction,seasonal=seasonal)
    def auxiliary_loss(self,b,out):
        return out['prediction'].sum()*0
