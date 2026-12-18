"""Task-adapted direct TimeXer reference with the common information budget.

Official TimeXer embedding, encoder, full attention and single forecast head are
unchanged. Masked local normalization, station context and a future-calendar
readout adapt those components to the water-quality task. No seasonal reference,
explicit concentration summaries, extra RSLI/STAR layer or candidate bank is used.
This is a task-adapted reference, not a claim of an unmodified official pipeline.
"""
from pathlib import Path
from types import SimpleNamespace
import json,math,sys
import torch
from torch import nn

P=Path(__file__).resolve().parent
CONFIG=json.loads((P/'config.json').read_text())
sys.path.insert(0,str(P/'vendor/TSL'))
from models.TimeXer import Model as OfficialTimeXer

def observed_location_scale(x,mask):
 count=mask.sum(1).clamp_min(1)
 mean=torch.where(mask,x,0).sum(1)/count
 variance=torch.where(mask,(x-mean[:,None]).square(),0).sum(1)/count
 scale=(variance+1e-5).sqrt().clamp_min(.05)
 return mean.detach(),scale.detach()

class WaterStateLite(nn.Module):
 def __init__(self,stations,initial=None):
  super().__init__()
  cfg=SimpleNamespace(task_name='long_term_forecast',features='M',seq_len=60,pred_len=42,
   enc_in=9,d_model=64,d_ff=128,n_heads=4,e_layers=2,dropout=.1,factor=3,
   activation='gelu',embed='timeF',freq='h',use_norm=False,patch_len=6)
  self.core=OfficialTimeXer(cfg)
  self.station=nn.Embedding(stations,64);nn.init.zeros_(self.station.weight)
  self.process=nn.Linear(10,1,bias=False);nn.init.zeros_(self.process.weight)
  h=torch.arange(1.,43.)
  self.register_buffer('horizon',torch.stack([h/42,torch.log1p(h)/math.log(43),1/(h+1)],-1))
  self.latest={}

 def forward(self,batch):
  x=batch['x'];mask=batch['observed_mask'].bool();n=len(x)
  loc,scale=observed_location_scale(x,mask)
  normalized=torch.where(mask,(x-loc[:,None])/scale[:,None],0)
  water=torch.asinh(normalized)
  tokens,nvars=self.core.en_embedding(water.transpose(1,2))
  assert nvars==9
  tokens=tokens.reshape(n,9,11,64)
  station=self.station(batch['station_index'])[:,None,None,:]
  tokens=torch.cat([tokens[:,:,:10],tokens[:,:,10:]+station],2).reshape(n*9,11,64)
  context=torch.cat([water,mask.to(x.dtype),batch['weather'],batch['history_calendar'][...,1:]],-1)
  cross=self.core.ex_embedding(context,None)
  encoded=self.core.encoder(tokens,cross).reshape(n,9,11,64)
  future=self.core.head(encoded.permute(0,1,3,2)).transpose(1,2)
  date=torch.cat([batch['future_calendar'],self.horizon[None].expand(n,-1,-1)],-1)
  prediction=loc[:,None]+scale[:,None]*(future+self.process(date))
  self.latest=dict(local_center=loc,local_scale=scale)
  return dict(prediction=prediction,base=prediction,seasonal=torch.zeros_like(prediction))

 def auxiliary_loss(self,batch,out):return out['prediction'].sum()*0
 def active_parameter_count(self):return sum(p.numel() for p in self.parameters())
