"""Supervised residual differences at4h/24h lags; not output smoothing."""
import torch
from torch import nn

class TemporalRelationLoss(nn.Module):
    def __init__(self,lags=(1,6)):
        super().__init__();self.lags=tuple(lags)

    def counts(self,mask):
        return torch.stack([(mask[:,lag:]&mask[:,:-lag]).sum() for lag in self.lags])

    def forward(self,prediction,target,mask,normalizers=None):
        assert prediction.shape==target.shape==mask.shape
        mask=mask.bool()
        clean_target=torch.where(mask,target,torch.zeros_like(target))
        error=torch.where(mask,prediction,torch.zeros_like(prediction))-clean_target
        denominator=self.counts(mask) if normalizers is None else normalizers
        loss=error.sum()*0
        for i,lag in enumerate(self.lags):
            valid=mask[:,lag:]&mask[:,:-lag]
            difference=error[:,lag:]-error[:,:-lag]
            loss=loss+torch.where(valid,difference.abs(),0).sum()/denominator[i].clamp_min(1)
        return loss/len(self.lags)
