"""Run fixed-protocol CAMBER controls with cached deterministic feature banks."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch
from controls import ROOT, configurations, projection_arrays, ControlledModel, CachedBank, index_view, base
import run_nested_hierarchical_pair_anchor_v25 as original


def save(path,value):
    path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def run_one(subject,fold,name,control,output,epochs=None,anchor_epochs=None):
    started=time.monotonic()
    reference=ROOT/'results/01_training_validation/full_and_ablations'/f'sub{subject:02d}'/base.FULL_VARIANT/f'fold_{fold}'/'outer'
    spec=json.loads((reference/'specification.json').read_text())
    cfg=dict(spec['config'])
    if epochs is not None: cfg['epochs']=epochs
    if anchor_epochs is not None: cfg['anchor_epochs']=anchor_epochs
    path=output/name/f'sub{subject:02d}'/f'fold_{fold}'
    path.mkdir(parents=True,exist_ok=True)
    datafile=ROOT/'data'/f'sub{subject:02d}'/'paired_mi.npz'
    fingerprint={'control':control,'training':cfg,'seed':spec['seed'],'train_indices':spec['train_indices'],'test_indices':spec['evaluation_indices'],'data_sha256':digest(datafile),'sources':{str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),Path(__file__).with_name('controls.py'),Path(base.__file__),Path(original.__file__),ROOT/'code/00_shared/models/feature_coefficients.npz']}}
    if (path/'specification.json').exists():
        if json.loads((path/'specification.json').read_text())!=fingerprint: raise ValueError(f'Changed experiment: {path}')
        if (path/'result.json').exists(): return json.loads((path/'result.json').read_text())
    else: save(path/'specification.json',fingerprint)
    attempt=path/f'attempt_{len(list(path.glob("attempt_*")))+1:03d}'
    attempt.mkdir()
    with np.load(datafile) as z: data={k:z[k] for k in ('eeg','meg','y','block')}
    train=np.asarray(spec['train_indices']); test=np.asarray(spec['evaluation_indices'])
    np.testing.assert_array_equal(test,np.flatnonzero(data['block']==fold))
    assert not set(train)&set(test) and len(train)==120 and len(test)==30
    scale={m:original._fit_scale_raw(data[m],train) for m in ('eeg','meg')}
    signals=[torch.as_tensor(data[m]/scale[m][None,:,None],dtype=torch.float32) for m in ('eeg','meg')]
    arrays,perm=projection_arrays(control)
    np.savez_compressed(attempt/'projection_arrays.npz',**arrays,slot_permutation=perm)
    np.savez_compressed(attempt/'scalers.npz',**scale,fit_indices=train)
    original._seed(spec['seed'])
    model=ControlledModel(control,dropout=cfg['dropout'])
    model.coordinates=CachedBank(arrays,*signals)
    del signals
    model.fit_controller_calibration(index_view(train),index_view(train))
    model.fit_anchor_mixing_calibration(index_view(train),index_view(train))
    # Caching does not fit any statistics; calibration is restricted to train.
    target=torch.as_tensor(data['y'],dtype=torch.long)
    full=index_view(np.arange(150))
    anchor=original._pretrain_anchor(model,eeg=full,meg=full,target=target,train_indices=train,config=cfg,seed=spec['seed'],fit_dir=attempt)
    params=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    generator=torch.Generator().manual_seed(spec['seed']+31)
    history=[]; steps=0; order_digest=hashlib.sha256()
    for epoch in range(cfg['epochs']):
        model.train()
        order=train[torch.randperm(len(train),generator=generator).numpy()]
        original._batch_digest(order,order_digest)
        losses=[]
        for start in range(0,len(order),cfg['batch_size']):
            batch=order[start:start+cfg['batch_size']]
            x=index_view(batch)
            optimizer.zero_grad(set_to_none=True)
            logp=model(x,x)
            loss=original._smoothed_nll(logp,target[batch],cfg['label_smoothing']).mean()
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
            loss.backward(); optimizer.step(); steps+=1
            losses.append(float(loss.detach()))
        history.append({'epoch':epoch+1,'loss':float(np.mean(losses))})
    model.eval()
    with torch.no_grad(): detail=model.forward_with_details(index_view(test),index_view(test))
    probability=detail['log_probability'].exp().numpy()
    assert np.isfinite(probability).all()
    np.testing.assert_allclose(probability.sum(1),1,atol=1e-6)
    saved={k:detail[k].numpy() for k in ('anchor_probability','structured_probability','mix_weight','branch_weights','local_weights','interaction_weights')}
    np.savez_compressed(attempt/'predictions.npz',indices=test,y=data['y'][test],block=data['block'][test],probability=probability,prediction=probability.argmax(1),**saved)
    torch.save({'state_dict':model.state_dict(),'control':control,'training':cfg},attempt/'model.pt')
    assert steps==cfg['epochs']*math.ceil(len(train)/cfg['batch_size'])
    result={'subject':subject,'fold':fold,'control':name,'accuracy_pct':float(100*np.mean(probability.argmax(1)==data['y'][test])),'seconds':time.monotonic()-started,'main_steps':steps,'anchor_steps':anchor['optimizer_steps'],'parameters':base.parameter_count(model),'trainable_parameters':base.trainable_parameter_count(model),'artifact_directory':attempt.name,'batch_order_sha256':order_digest.hexdigest(),'predictions_sha256':digest(attempt/'predictions.npz'),'status':'COMPLETE'}
    save(attempt/'training.json',{'main_history':history,'anchor':anchor,'calibration_fit_indices':train.tolist(),'epochs':cfg['epochs'],'anchor_epochs':cfg['anchor_epochs'],'no_inner_selection':'All controls predeclared; no test-based selection.'})
    save(path/'result.json',result)
    print(json.dumps(result),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'local_runs/robustness_20261205')
    parser.add_argument('--subjects',nargs='+',type=int,default=list(range(1,13)))
    parser.add_argument('--folds',nargs='+',type=int,default=list(range(5)))
    parser.add_argument('--controls',nargs='+',choices=list(configurations()),default=list(configurations()))
    parser.add_argument('--smoke',action='store_true',help='Two epochs only, separate output required; never aggregate as final.')
    args=parser.parse_args()
    if args.smoke and 'smoke' not in str(args.output): parser.error('Smoke output must contain smoke')
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for subject in args.subjects:
        for fold in args.folds:
            for name in args.controls:
                run_one(subject,fold,name,configurations()[name],args.output,2 if args.smoke else None,2 if args.smoke else None)


if __name__=='__main__': main()
