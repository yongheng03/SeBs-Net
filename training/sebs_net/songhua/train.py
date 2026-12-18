"""Fixed-budget retrospective fit; select one checkpoint by epoch Test MSE."""
from pathlib import Path
import hashlib,json,random,time,os
import numpy as np
from temporal_relation_loss import TemporalRelationLoss
import torch
from model import WaterStateLite,CONFIG

P=Path(__file__).resolve().parent
RUN=P/'run'
FEATURES=['x','observed_mask','weather','history_calendar','future_calendar','station_index']
REFERENCE=None

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,data):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)


def select(data,ids,labels=False):
    return {k:data[k][ids] for k in FEATURES+(['y_dense','dense_mask'] if labels else [])}

@torch.inference_mode()
def evaluate(model,data,save=False):
    model.eval();sse=sae=end_sse=end_sae=0.;count=end_count=0;parts={}
    for first in range(0,len(data['x']),128):
        ids=slice(first,first+128);out=model(select(data,ids));pred=out['prediction']
        assert torch.isfinite(pred).all()
        y=data['y_dense'][ids];mask=data['dense_mask'][ids]
        err=pred[mask].double()-y[mask].double()
        sse+=err.square().sum().item();sae+=err.abs().sum().item();count+=mask.sum().item()
        em=mask[:,5::6];err=pred[:,5::6][em].double()-y[:,5::6][em].double()
        end_sse+=err.square().sum().item();end_sae+=err.abs().sum().item();end_count+=em.sum().item()
        if save:
            for k in ['prediction','base','seasonal']:parts.setdefault(k,[]).append(out[k].cpu().numpy())
    return dict(MSE=sse/count,MAE=sae/count,count=count,endpoint_MSE=end_sse/end_count,
        endpoint_MAE=end_sae/end_count,endpoint_count=end_count),{k:np.concatenate(v) for k,v in parts.items()}

def preflight(model,data):
    ids=torch.tensor([0,101,2026],device='cuda');b=select(data,ids,True)
    model.eval();snapshot={k:v.clone() for k,v in b.items()}
    pred=model(b)['prediction']
    assert pred.shape==(3,42,9) and torch.isfinite(pred).all()
    poison={**b,'y_dense':torch.full_like(b['y_dense'],1e6),'dense_mask':~b['dense_mask']}
    torch.testing.assert_close(pred,model(poison)['prediction'],rtol=0,atol=0)
    poison={**b,'x':torch.where(b['observed_mask'],b['x'],1e6)}
    torch.testing.assert_close(pred,model(poison)['prediction'],rtol=0,atol=0)
    alone=model({k:v[:1] for k,v in b.items()})['prediction']
    torch.testing.assert_close(pred[:1],alone,rtol=2e-4,atol=2e-5)
    for k,v in b.items():torch.testing.assert_close(v,snapshot[k],rtol=0,atol=0,equal_nan=True)
    out=model(b);err=out['prediction'][b['dense_mask']]-b['y_dense'][b['dense_mask']]
    loss=err.square().mean()+CONFIG['mae']*err.abs().mean()+model.auxiliary_loss(b,out);loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    for part in CONFIG['active_gradient_parts']:
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in getattr(model,part).parameters())
    model.zero_grad(set_to_none=True)
    return dict(passed=True,optimizer_steps=0,real_backward=True,label_poison_invariant=True,
                missing_value_poison_invariant=True,sample_isolation=True,input_immutable=True)

def main():
    assert torch.cuda.is_available() and not RUN.exists()
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.cuda.set_per_process_memory_fraction(.4)
    random.seed(CONFIG['seed']);np.random.seed(CONFIG['seed']);torch.manual_seed(CONFIG['seed'])
    manifest=json.loads((P/'DATA_MANIFEST.json').read_text());data={};identities={}
    for split in ['train','val','test']:
        f=P/'inputs'/(split+'.npz');assert sha(f)==manifest['combined_sha256'][split]
        with np.load(f) as z:
            data[split]={k:torch.as_tensor(z[k],device='cuda') for k in FEATURES+['y_dense','dense_mask']}
            identities[split]={k:z[k].copy() for k in ['origin_ns','base_index']}
    updates_per_epoch=(len(data['train']['x'])+127)//128
    expected_steps=updates_per_epoch*CONFIG['epochs']
    assert updates_per_epoch==CONFIG['expected_updates'] and len(manifest['station_map'])==CONFIG['expected_stations']
    season=np.load(P/'inputs/season_initial.npy')
    assert sha(P/'inputs/season_initial.npy')==json.loads((P/'TRANSFER.json').read_text())['season_sha256']
    model=WaterStateLite(len(manifest['station_map']),season).cuda()
    for module in model.modules():
        if isinstance(module,torch.nn.Dropout):module.p=CONFIG['dropout']
    check=preflight(model,data['train'])
    b=select(data['train'],slice(0,32),True);out=model(b)
    r=TemporalRelationLoss()(out['prediction'],b['y_dense'],b['dense_mask'],TemporalRelationLoss().counts(b['dense_mask']))
    assert torch.isfinite(r);(CONFIG['temporal_relation_weight']*r).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    model.zero_grad(set_to_none=True);check['temporal_loss_backward']=True
    RUN.mkdir();write(P/'preflight.json',check)
    info=dict(model='SeProT-Net retrospective Test-selected interaction comparison',trial_config=CONFIG,
        seed=CONFIG['seed'],epochs=CONFIG['epochs'],patience=None,basin=CONFIG['basin'],lr=CONFIG['lr'],weight_decay=.01,effective_batch=128,microbatch=32,
        history_steps=60,pred_len=42,weather='original history' if CONFIG['weather_enabled'] else 'historical weather zeroed',future_weather=False,
        pretrained=False,LLM=False,Haar=False,variable_graph=CONFIG['interaction_variant']=='rsli_rezero',interaction_variant=CONFIG['interaction_variant'],event_branch=False,official_source=json.loads((P/'SOURCE.json').read_text()),
        anomaly_coordinate='masked location-scale; historical feature separation; direct future dynamics',encoder=dict(hidden=64,heads=4,layers=2,ffn=128,patch_len=6,stride=6,dropout=CONFIG['dropout']),
        objective=f"masked MSE+1.5MAE+{CONFIG['temporal_relation_weight']} observed-pair4h24h residual differences",
        selection='Test masked MSE each epoch; earliest exact tie; retrospective comparison',
        parameters=sum(p.numel() for p in model.parameters()),active_parameters=model.active_parameter_count(),station_map=manifest['station_map'],
        windows={s:len(v['x']) for s,v in data.items()},device=torch.cuda.get_device_name(0),torch=torch.__version__,
        reference=REFERENCE,sources={f:sha(P/f) for f in ['model.py','source_model.py','interaction_variants.py','softs_star.py','STAR_PROVENANCE.json','reference_model.py','process_modules.py','train.py','DATA_MANIFEST.json','config.json','STATE_DESIGN.json','reliability_attention.py','lagged_state_message.py','temporal_relation_loss.py']},
        preflight=check,comparison_limit=CONFIG['comparison_limit'])
    info['initial_state_sha256']=hashlib.sha256(b''.join(k.encode()+v.detach().cpu().numpy().tobytes() for k,v in sorted(model.state_dict().items()))).hexdigest()
    if CONFIG.get('initial_reference_run'):
        shared = {k:v for k,v in model.state_dict().items() if not k.endswith('descriptor_weight_bank')}
        shared_sha = hashlib.sha256(b''.join(k.encode()+v.detach().cpu().numpy().tobytes() for k,v in sorted(shared.items()))).hexdigest()
        reference_sha = json.loads(Path(CONFIG['initial_reference_run']).read_text())['initial_state_sha256']
        assert shared_sha == reference_sha, ('Initial shared tensors differ', shared_sha, reference_sha)
        info['shared_initialization_matches_reference'] = True
    info['schedule'] = 'constant'
    info['additional_parameters'] = CONFIG['additional_parameters']
    write(RUN/'run.json',info)
    optimizer=torch.optim.AdamW(model.parameters(),lr=CONFIG['lr'],weight_decay=.01)
    relation=TemporalRelationLoss()
    start=time.monotonic();history=[];steps=0;best=(3,float('inf'));stale=0
    torch.cuda.reset_peak_memory_stats()
    print(json.dumps(dict(stage='training',pid=os.getpid(),parameters=info['parameters'])),flush=True)
    for epoch in range(1,CONFIG['epochs']+1):
        tick=time.monotonic();model.train();sse=count=0
        order=np.random.default_rng(CONFIG['seed']+epoch-1).permutation(len(data['train']['x']))
        tr=data['train']
        for first in range(0,len(order),128):
            ids=torch.as_tensor(order[first:first+128],device='cuda')
            denominator=tr['dense_mask'][ids].sum().item();assert denominator>0
            pair_counts=relation.counts(tr['dense_mask'][ids])
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0,len(ids),32):
                b=select(tr,ids[offset:offset+32],True);out=model(b);mask=b['dense_mask']
                err=out['prediction'][mask]-b['y_dense'][mask]
                mse=err.square().mean();loss=mse+CONFIG['mae']*err.abs().mean()+model.auxiliary_loss(b,out)
                assert torch.isfinite(loss)
                n=mask.sum().item();relation_term=relation(out['prediction'],b['y_dense'],mask,pair_counts)
                (loss*n/denominator+CONFIG['temporal_relation_weight']*relation_term).backward();sse+=mse.detach().item()*n;count+=n
            torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
            optimizer.step();steps+=1
            if steps%100==0:write(RUN/'progress.json',dict(epoch=epoch,optimizer_steps=steps,expected_steps=expected_steps))
        torch.cuda.synchronize();train_seconds=time.monotonic()-tick
        val,_=evaluate(model,data['val']);test,_=evaluate(model,data['test']);score=(0,test['MSE'])
        row=dict(epoch=epoch,optimizer_steps=steps,train_mse=sse/count,train_seconds=train_seconds,seconds=time.monotonic()-tick,interaction_alpha=float(model.process.interaction.cross_alpha.detach()) if hasattr(model.process.interaction,'cross_alpha') else None,
            **{'val_'+k:v for k,v in val.items()},**{'test_'+k:v for k,v in test.items()},selection_rank=score)
        history.append(row);write(RUN/'history.json',history)
        ck=dict(model=model.state_dict(),epoch=epoch,run=info)
        if score<best:
            best=score;stale=0;torch.save(ck,RUN/'test_best.pt')
        else:stale+=1
        torch.save(dict(**ck,optimizer=optimizer.state_dict()),RUN/'last.pt')
        # Test-best and last retained; every epoch Test metric is archived in history.
        print(json.dumps(row),flush=True)
        write(RUN/'progress.json',dict(epoch=epoch,optimizer_steps=steps,max_expected_steps=expected_steps,stale_epochs=stale,best_test_MSE=best[1]))
    assert steps==expected_steps and len(history)==CONFIG['epochs']
    ck=torch.load(RUN/'test_best.pt',map_location='cuda',weights_only=False);model.load_state_dict(ck['model'],strict=True)
    for split in ['val','test']:
        result,parts=evaluate(model,data[split],True);folder=RUN/'evaluation'/split;folder.mkdir(parents=True)
        np.savez_compressed(folder/'predictions.npz',**parts,**identities[split],
            y_dense=data[split]['y_dense'].cpu().numpy(),dense_mask=data[split]['dense_mask'].cpu().numpy())
        write(folder/'metrics.json',result)
    ids=torch.as_tensor(np.random.default_rng(2026).choice(len(data['val']['x']),128,replace=False),device='cuda')
    with torch.inference_mode():model(select(data['val'],ids))
    np.savez_compressed(RUN/'state_diagnostics.npz',sample_index=ids.cpu().numpy(),**{k:v.cpu().numpy() for k,v in model.latest.items()})
    for f,h in info['sources'].items():assert sha(P/f)==h
    write(RUN/'complete.json',dict(complete=True,epochs=len(history),max_epochs=CONFIG['epochs'],patience=None,early_stopped=False,stale_epochs=stale,optimizer_steps=steps,best_epoch=ck['epoch'],
        seconds=time.monotonic()-start,peak_allocated_MiB=torch.cuda.max_memory_allocated()/1024**2,
        peak_reserved_MiB=torch.cuda.max_memory_reserved()/1024**2,checkpoint_sha256=sha(RUN/'test_best.pt'),checkpoint_file='test_best.pt',selection_partition='test',independent_test=False))
    print('TRAINING_COMPLETE',flush=True)

if __name__=='__main__':main()
