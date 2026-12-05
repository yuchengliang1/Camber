"""Expand baseline epoch ceilings without changing published runners/results.

Inner checkpoints share one optimization trajectory, equivalent to separately
restarting each deterministic candidate at the same seed. Epoch selection never
uses an outer test score. EEGNet fusion-head budgets are selected independently
within the outer-training data after backbone budget selection.
"""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code/02_model_comparison/eegnet'))
import eegnet_baselines as baseline
import run_nested_eegnet as nested
import run_nested_band_eegnet as band_module
from run_eegnet_blocks import _seed
EPOCHS=(10,30,60,120)


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2)+'\n')


def fit(model,x,y,train,evaluate,epochs,seed,lr,wd,forward=None,parameters=None):
    generator=torch.Generator().manual_seed(seed)
    optimizer=torch.optim.AdamW(model.parameters() if parameters is None else parameters,lr=lr,weight_decay=wd)
    snapshots={}; states={}; losses=[]; started=time.monotonic()
    for epoch in range(1,max(epochs)+1):
        model.train()
        order=train[torch.randperm(len(train),generator=generator).numpy()]
        total=0.
        for start in range(0,len(order),30):
            ix=order[start:start+30]
            optimizer.zero_grad(set_to_none=True)
            logits=model(x[ix]) if forward is None else forward(x[ix])
            loss=torch.nn.functional.cross_entropy(logits,y[ix],label_smoothing=.04)
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
            loss.backward(); optimizer.step(); total+=float(loss.detach())*len(ix)
        losses.append(total/len(train))
        if epoch in epochs:
            model.eval()
            with torch.no_grad(): logits=model(x[evaluate]) if forward is None else forward(x[evaluate])
            snapshots[epoch]=torch.softmax(logits,dim=1).detach().numpy()
            states[epoch]={k:v.detach().clone() for k,v in model.state_dict().items()}
    return snapshots,states,{'epochs':max(epochs),'optimizer_steps':max(epochs)*math.ceil(len(train)/30),'seconds':time.monotonic()-started,'loss':losses}


def choose(records,y,epochs):
    scores={k:{'correct':int((records[k].argmax(1)==y).sum()),'cross_entropy':float(-np.log(np.maximum(records[k][np.arange(len(y)),y],1e-12)).mean())} for k in epochs}
    best=min(epochs,key=lambda k:(-scores[k]['correct'],scores[k]['cross_entropy'],k))
    return best,scores


def make_head(states,normalized,train,seed):
    _seed(seed)
    models={m:baseline.make_eegnet(m) for m in ('eeg','meg')}
    for m in models: models[m].load_state_dict(states[m]); models[m].eval()
    # Reset after constructing the existing encoders to match head initialization.
    _seed(seed)
    model=baseline.FrozenConcatFeatureFusion(models['eeg'],models['meg'])
    model.eval()
    with torch.no_grad():
        features=model.concatenate(normalized['eeg'],normalized['meg'])
        model.fit_feature_scaler(features[train])
    return model,features


def eegnet_subject(subject,kind,args):
    folder=args.output/f'eegnet_{kind}'/f'sub{subject:02d}'
    folder.mkdir(parents=True,exist_ok=True)
    source=ROOT/'data'/f'sub{subject:02d}'/'paired_mi.npz'
    public=baseline.load_public_data(source,29100+subject)
    protocol={'epochs':list(args.epochs),'original_candidates_retained':True,'fusion_head':'nested selected budget; fixed-30 secondary output for original head rule','subject':subject,'kind':kind,'seed':27029001,'data_sha256':baseline.file_sha256(source),'source_sha256':{str(p.relative_to(ROOT)):baseline.file_sha256(p) for p in [Path(__file__),Path(baseline.__file__),Path(nested.__file__),Path(band_module.__file__)]},'test_used_for_selection':False,'selection_ties':'accuracy, cross entropy, shorter duration','candidate_execution':'shared deterministic prefix checkpoints'}
    if (folder/'protocol.json').exists() and json.loads((folder/'protocol.json').read_text())!=protocol: raise ValueError('Changed run protocol')
    write(folder/'protocol.json',protocol)
    if kind=='band': normalized,scales,_=band_module.prepare_inputs(public)
    else:
        normalized={};scales={}
        for m in ('eeg','meg'): normalized[m],scales[m]=baseline.normalize_trials(public[m])
    x={m:torch.from_numpy(normalized[m][:,None]) for m in normalized}
    y=torch.as_tensor(public['y'],dtype=torch.long)
    for outer in nested.make_nested_splits(public['block']):
        f=outer['outer_block']
        if f not in args.folds: continue
        fold=folder/f'fold_{f}'; fold.mkdir(exist_ok=True)
        if (fold/'result.json').exists(): continue
        started=time.monotonic(); timings=[]; inner_states={}
        validation={m:{e:np.full((150,3),np.nan) for e in args.epochs} for m in ('eeg','meg')}
        train,test=outer['train_indices'],outer['test_indices']
        for inner in outer['inner']:
            b=inner['validation_block']; tr,va=inner['train_indices'],inner['validation_indices']
            inner_states[b]={}
            for m in ('eeg','meg'):
                seed=nested._fit_seed(27029001,29100+subject,f,m,b)
                _seed(seed); model=baseline.make_eegnet(m)
                probs,states,timing=fit(model,x[m],y,tr,va,args.epochs,seed,.0008,.001)
                timings.append({'role':'inner_'+m,'validation_block':b,**timing})
                for e in args.epochs: validation[m][e][va]=probs[e]
                inner_states[b][m]=states
                print(json.dumps({'subject':subject,'kind':kind,'fold':f,'inner':b,'modality':m,'seconds':timing['seconds']}),flush=True)
        selected={};scores={}
        for m in ('eeg','meg'):
            selected[m],scores[m]=choose({e:p[train] for e,p in validation[m].items()},public['y'][train],args.epochs)
            np.savez_compressed(fold/f'{m}_inner_predictions.npz',indices=train,y=public['y'][train],**{str(e):p[train] for e,p in validation[m].items()})
        head_validation={e:np.full((150,3),np.nan) for e in args.epochs}
        for inner in outer['inner']:
            b=inner['validation_block'];tr,va=inner['train_indices'],inner['validation_indices']
            seed=nested._fit_seed(27029001,29100+subject,f,'fusion',b)
            states={m:inner_states[b][m][selected[m]] for m in ('eeg','meg')}
            head,features=make_head(states,x,tr,seed)
            probs,_,timing=fit(head,features,y,tr,va,args.epochs,seed,.0005,.002,forward=head.logits_from_features,parameters=head.classifier.parameters())
            timings.append({'role':'inner_head','validation_block':b,**timing})
            for e in args.epochs: head_validation[e][va]=probs[e]
        selected['head'],scores['head']=choose({e:p[train] for e,p in head_validation.items()},public['y'][train],args.epochs)
        np.savez_compressed(fold/'head_inner_predictions.npz',indices=train,y=public['y'][train],**{str(e):p[train] for e,p in head_validation.items()})
        del inner_states
        probabilities={};final_states={}
        for m in ('eeg','meg'):
            seed=nested._fit_seed(27029001,29100+subject,f,m)
            _seed(seed); model=baseline.make_eegnet(m)
            probs,states,timing=fit(model,x[m],y,train,test,(selected[m],),seed,.0008,.001)
            timings.append({'role':'outer_'+m,**timing})
            probabilities[m]=probs[selected[m]];final_states[m]=states[selected[m]]
            torch.save({'state_dict':states[selected[m]],'epochs':selected[m],'train_indices':train},fold/f'{m}_model.pt')
        seed=nested._fit_seed(27029001,29100+subject,f,'fusion')
        head,features=make_head(final_states,x,train,seed)
        head_epochs=tuple(sorted(set((selected['head'],30))))
        probs,states,timing=fit(head,features,y,train,test,head_epochs,seed,.0005,.002,forward=head.logits_from_features,parameters=head.classifier.parameters())
        timings.append({'role':'outer_head','selected_epochs':selected['head'],'extra_30_epoch_diagnostic':True,**timing})
        probabilities['feature_fusion']=probs[selected['head']]
        probabilities['feature_fusion_head30']=probs[30]
        probabilities['decision_fusion']=.5*(probabilities['eeg']+probabilities['meg'])
        for p in probabilities.values(): baseline.classification_metrics(public['y'][test],p)
        torch.save({'state_dict':states[selected['head']],'epochs':selected,'train_indices':train},fold/'fusion_model.pt')
        np.savez_compressed(fold/'predictions.npz',indices=test,y=public['y'][test],block=public['block'][test],**probabilities)
        write(fold/'training.json',{'fits':timings,'total_optimizer_steps':sum(r['optimizer_steps'] for r in timings),'selection':selected,'scores':scores,'train_indices':train.tolist(),'test_indices':test.tolist()})
        result={'subject':subject,'fold':f,'kind':kind,'selected':selected,'accuracy_pct':{k:float(100*np.mean(p.argmax(1)==public['y'][test])) for k,p in probabilities.items()},'seconds':time.monotonic()-started,'status':'COMPLETE'}
        write(fold/'result.json',result);print(json.dumps(result),flush=True)


def transformer(args):
    location=ROOT/'code/02_model_comparison/additional/run.py'
    sys.path.insert(0,str(location.parent))
    spec=importlib.util.spec_from_file_location('additional_budget_run',location)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.EPOCHS=tuple(args.epochs)
    output=args.output/'transformer';output.mkdir(parents=True,exist_ok=True)
    protocol={'epochs':list(args.epochs),'runner_sha256':baseline.file_sha256(Path(__file__)),'anchor_not_used':True,'inner_steps_per_outer':4*max(args.epochs)*3,'outer_steps':'selected epochs times four','selection':'four inner blocks only'}
    if (output/'budget_extension.json').exists() and json.loads((output/'budget_extension.json').read_text())!=protocol: raise ValueError('Changed Transformer budget protocol')
    write(output/'budget_extension.json',protocol)
    runner_args=argparse.Namespace(output=output,source=ROOT,folds=max(args.folds)+1,methods=['transformer'])
    if args.folds!=list(range(max(args.folds)+1)): raise ValueError('Transformer fold list must be a prefix')
    for s in args.subjects:
        started=time.monotonic()
        module.run_subject(s,runner_args)
        write(output/f'sub{s:02d}'/'budget_runtime.json',{'wall_seconds_this_invocation':time.monotonic()-started,'may_include_resumed_fits':True,'epochs':list(args.epochs)})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'local_runs/budget_extension_20261205')
    parser.add_argument('--subjects',nargs='+',type=int,default=list(range(1,13)))
    parser.add_argument('--folds',nargs='+',type=int,default=list(range(5)))
    parser.add_argument('--methods',nargs='+',choices=['broad','band','transformer'],default=['broad','band','transformer'])
    parser.add_argument('--epochs',nargs='+',type=int,default=list(EPOCHS))
    args=parser.parse_args()
    if args.epochs!=list(EPOCHS) and 'smoke' not in str(args.output): parser.error('Nonprotocol epoch lists require a separate smoke output')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    for kind in args.methods:
        if kind=='transformer': transformer(args)
        else:
            for subject in args.subjects: eegnet_subject(subject,kind,args)
