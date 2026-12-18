"""Historical-token reliability bias for TimeXer's existing attention projections.

No forecast head, persistent per-batch state, or future targets. This is an
original adapter, not a claimed reproduction of a published architecture.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


def historical_key_reliability(observed):
    """[B,60,C] observation flags -> [B*C,11,2] coverage/age features.

    Ten non-overlapping patches and one always-available global/context token.
    Age is bounded by this history window; leading missing age is a lower bound.
    """
    assert observed.ndim==3 and observed.shape[1]==60
    observed=observed.bool();n,_,channels=observed.shape
    position=torch.arange(60,device=observed.device)[None,:,None]
    previous=torch.where(observed,position,-1).cummax(1).values
    age=(position-previous).float()/60
    coverage=observed.transpose(1,2).reshape(n*channels,10,6).float().mean(-1)
    patch_age=age.transpose(1,2).reshape(n*channels,10,6).mean(-1)
    # The global token is a learned context representation, not a measured value.
    coverage=torch.cat([coverage,torch.ones_like(coverage[:,:1])],-1)
    patch_age=torch.cat([patch_age,torch.zeros_like(patch_age[:,:1])],-1)
    return torch.stack([coverage,patch_age],-1)


class ReliabilityAttention(nn.Module):
    """FullAttention plus finite additive key reliability bias.

    Pass [B,S,2] coverage/age through TimeXer's existing x_mask argument.
    No bias when omitted. Query/key/value projections and output path are kept.
    """
    def __init__(self,heads=4,dropout=.1):
        super().__init__()
        self.coverage_strength=nn.Parameter(torch.full((heads,),-2.))
        self.age_strength=nn.Parameter(torch.full((heads,),-2.))
        self.dropout=nn.Dropout(dropout)
        self.latest={}

    def forward(self,queries,keys,values,attn_mask=None,tau=None,delta=None):
        assert tau is None and delta is None,'Unsupported de-stationary factors'
        scores=torch.einsum('blhe,bshe->bhls',queries,keys)/math.sqrt(queries.shape[-1])
        bias=None
        if attn_mask is not None:
            assert attn_mask.shape==(queries.shape[0],keys.shape[1],2)
            reliability=attn_mask.to(scores)
            coverage=reliability[...,0].clamp(0,1)
            age=reliability[...,1].clamp(0,1)
            bias=(F.softplus(self.coverage_strength)[None,:,None]*coverage.clamp_min(.05).log()[:,None]
                  -F.softplus(self.age_strength)[None,:,None]*age[:,None])
            scores=scores+bias[:,:,None]
        weights=scores.softmax(-1)
        output=torch.einsum('bhls,bshd->blhd',self.dropout(weights),values)
        self.latest=dict(key_bias=None if bias is None else bias.detach(),attention=weights.detach())
        return output.contiguous(),None
