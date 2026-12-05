"""Nested held-block experiments with fold-fitted statistical spatial filters."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import time
import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from features import ROOT,prepare,fit_bank
from model import Fusion,clone

STAT_CONFIGS=[dict(pairs=p,alpha=a) for p in (1,2) for a in (.01,.1)]
EPOCHS=(30,60,120)
ADAPT_EPOCHS=(0,10,30)
MIXTURES=(0.,.25,.5,.75,1.)
VARIANTS=('csp_lda','csp_static','csp_cca_static','selected_static','projection','features','gates')


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8');temp.replace(path)


def seed(value):
    random.seed(value);np.random.seed(value);torch.manual_seed(value)


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluate(model,a,b,cov,indices):
    model.eval()
    with torch.no_grad():
        ps,pa,detail=model(a[indices],b[indices],cov[indices] if model.mode=='projection' else None)
    return dict(ps=ps.numpy(),pa=pa.numpy(),**{k:v.numpy() for k,v in detail.items()})


def fit(bank,covariance,y,train,validation,family,epochs,random_seed,*,warm=None,mode=None,anchor_epochs=40):
    seed(random_seed);start=time.monotonic()
    cov,a,b=bank.transform(covariance);target=torch.tensor(y,dtype=torch.long)
    model=Fusion(bank,with_cca=bool(family)) if warm is None else clone(warm)
    generator=np.random.default_rng(random_seed)
    if warm is None:
        anchor_input=torch.cat([a[:,m].mean(1) for m in range(2)],dim=-1)
        opt=torch.optim.AdamW(model.anchor.parameters(),lr=.001,weight_decay=.001)
        for epoch in range(anchor_epochs):
            for ix in np.array_split(generator.permutation(train),int(np.ceil(len(train)/30))):
                opt.zero_grad(set_to_none=True)
                loss=torch.nn.functional.cross_entropy(model.anchor(anchor_input[ix]),target[ix])
                loss.backward();opt.step()
        model.anchor.requires_grad_(False)
    else:model.enable(mode)
    parameters=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(parameters,lr=.0001 if mode=='projection' else .001,weight_decay=.001)
    states={};predictions={};history=[]
    if 0 in epochs:
        states[0]=copy.deepcopy(model.state_dict());predictions[0]=evaluate(model,a,b,cov,validation)
    for epoch in range(1,max(epochs)+1):
        model.train();total=0.
        for ix in np.array_split(generator.permutation(train),int(np.ceil(len(train)/30))):
            opt.zero_grad(set_to_none=True)
            ps,_,_=model(a[ix],b[ix],cov[ix] if model.mode=='projection' else None)
            loss=-ps.clamp_min(1e-8).log()[torch.arange(len(ix)),target[ix]].mean()+.01*model.penalty()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
            loss.backward();opt.step();total+=float(loss.detach())*len(ix)
        history.append(total/len(train))
        if epoch in epochs:
            states[epoch]=copy.deepcopy(model.state_dict());predictions[epoch]=evaluate(model,a,b,cov,validation)
    return dict(bank=bank,states=states,predictions=predictions,history=history,train_indices=np.array(train),validation_indices=np.array(validation),family=family,mode=mode,seed=random_seed,seconds=time.monotonic()-start)


def restore(bundle,epoch):
    model=Fusion(bundle['bank'],with_cca=bool(bundle['family']))
    if bundle['mode']:model.enable(bundle['mode'])
    model.load_state_dict(bundle['states'][epoch]);model.anchor.requires_grad_(False)
    return model


def cached_fit(path,**kwargs):
    if path.exists():return torch.load(path,map_location='cpu',weights_only=False)
    value=fit(**kwargs);temp=path.with_suffix('.tmp');path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(value,temp);temp.replace(path)
    print(json.dumps(dict(fit=str(path),seconds=round(value['seconds'],2))),flush=True)
    return value


def score(p,y):return (-int((p.argmax(1)==y).sum()),float(-np.log(p[np.arange(len(y)),y].clip(1e-12)).mean()))


def choose(records,y,epochs):
    candidates=[]
    for epoch in epochs:
        for mix in MIXTURES:
            p=mix*records[epoch]['ps']+(1-mix)*records[epoch]['pa']
            candidates.append((*score(p,y),epoch,mix))
    best=min(candidates)
    return dict(epoch=best[2],mix=best[3],correct=-best[0],cross_entropy=best[1],candidates=[list(r) for r in candidates])


def join_inner(bundles,train,epochs):
    position={int(ix):j for j,ix in enumerate(train)}
    records={e:{k:np.full((len(train),3),np.nan) for k in ('ps','pa')} for e in epochs}
    coverage=np.zeros(len(train),int)
    for bundle in bundles:
        ix=[position[int(v)] for v in bundle['validation_indices']];coverage[ix]+=1
        for e in epochs:
            for k in ('ps','pa'):records[e][k][ix]=bundle['predictions'][e][k]
    assert (coverage==1).all()
    return records


def pooled(a):return a.mean(2).flatten(1).numpy()


def run_subject(subject,args):
    source=ROOT/'data'/f'sub{subject:02d}'/'paired_mi.npz'
    with np.load(source) as z:data={k:z[k] for k in ('eeg','meg','y','block')}
    y,block=data['y'],data['block']
    assert data['eeg'].shape==data['meg'].shape==(150,64,1000)
    assert set(y)=={0,1,2} and set(block)==set(range(5))
    covariance,cross,energy=prepare([data['eeg'],data['meg']]);del data
    directory=args.output/f'sub{subject:02d}';directory.mkdir(parents=True,exist_ok=True)
    epochs=(1,2) if args.smoke else EPOCHS
    adapt_epochs=(0,1) if args.smoke else ADAPT_EPOCHS
    configs=STAT_CONFIGS[:1] if args.smoke else STAT_CONFIGS
    protocol=dict(data_sha256=digest(source),code={p.name:digest(p) for p in Path(__file__).parent.glob('*.py') if p.name in ('features.py','model.py','run.py')},epochs=list(epochs),adapt_epochs=list(adapt_epochs),statistics=configs,mixtures=MIXTURES,smoke=args.smoke)
    # JSON round trip normalizes tuple/list representation for resuming.
    protocol=json.loads(json.dumps(protocol))
    protocol_path=directory/'protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text())!=protocol:raise ValueError('Run fingerprint changed')
    write(protocol_path,protocol)
    for outer in args.folds:
        folder=directory/f'fold_{outer}';folder.mkdir(exist_ok=True)
        if (folder/'result.json').exists():continue
        started=time.monotonic()
        train=np.flatnonzero(block!=outer);test=np.flatnonzero(block==outer)
        inner=[(b,np.flatnonzero((block!=outer)&(block!=b)),np.flatnonzero(block==b)) for b in range(5) if b!=outer]
        selections=[];bank_cache={}
        for ci,config in enumerate(configs):
            predictions=np.full((150,3),np.nan)
            for vb,tr,va in inner:
                bp=folder/'statistics'/f'config{ci}_validation{vb}.joblib';bp.parent.mkdir(exist_ok=True)
                if bp.exists():bank=joblib.load(bp)
                else:bank=fit_bank(covariance,cross,energy,y,tr,**config);joblib.dump(bank,bp)
                np.testing.assert_array_equal(bank.train_indices,tr)
                _,a,_=bank.transform(covariance);x=pooled(a)
                clf=make_pipeline(StandardScaler(),LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto'))
                clf.fit(x[tr],y[tr]);predictions[va]=clf.predict_proba(x[va])
                bank_cache[ci,vb]=bank
            selections.append((*score(predictions[train],y[train]),ci))
            np.savez_compressed(folder/'statistics'/f'config{ci}_inner.npz',indices=train,y=y[train],probability=predictions[train])
        ci=min(selections)[2];config=configs[ci]
        write(folder/'statistical_selection.json',dict(selected=config,selected_index=ci,candidates=[list(v) for v in selections],train_indices=train.tolist(),test_indices=test.tolist()))
        static={};static_choices={}
        for family in (0,1):
            bundles=[]
            for vb,tr,va in inner:
                path=folder/'inner'/f'validation{vb}_family{family}_static.pt'
                bundle=cached_fit(path,bank=bank_cache[ci,vb],covariance=covariance,y=y,train=tr,validation=va,family=family,epochs=epochs,random_seed=20261205+subject*10000+outer*100+vb,anchor_epochs=2 if args.smoke else 40)
                bundles.append(bundle)
            records=join_inner(bundles,train,epochs)
            choice=choose(records,y[train],epochs);static[family]=bundles;static_choices[family]=choice
            np.savez_compressed(folder/f'family{family}_inner.npz',indices=train,y=y[train],**{f'{k}_{e}':p for e,r in records.items() for k,p in r.items()})
        family=min((0,1),key=lambda f:(-static_choices[f]['correct'],static_choices[f]['cross_entropy'],f))
        base_choice=static_choices[family]
        choices={};adapt_bundles={}
        for mode in ('projection','features','gates'):
            bundles=[]
            for old,(vb,tr,va) in zip(static[family],inner):
                path=folder/'inner'/f'validation{vb}_{mode}.pt'
                bundles.append(cached_fit(path,bank=bank_cache[ci,vb],covariance=covariance,y=y,train=tr,validation=va,family=family,epochs=adapt_epochs,random_seed=30261205+subject*10000+outer*100+vb,warm=restore(old,base_choice['epoch']),mode=mode))
            records=join_inner(bundles,train,adapt_epochs)
            choices[mode]=choose(records,y[train],adapt_epochs);adapt_bundles[mode]=bundles
            np.savez_compressed(folder/f'{mode}_inner.npz',indices=train,y=y[train],**{f'{k}_{e}':p for e,r in records.items() for k,p in r.items()})
        write(folder/'selection.json',dict(statistics=config,static=static_choices,selected_family=family,adapters=choices,selection_source='Only inner validation blocks; no outer-test selection'))
        bank=fit_bank(covariance,cross,energy,y,train,**config);joblib.dump(bank,folder/'outer_bank.joblib')
        _,a,_=bank.transform(covariance);x=pooled(a)
        lda=make_pipeline(StandardScaler(),LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto')).fit(x[train],y[train])
        joblib.dump(lda,folder/'lda.joblib')
        probabilities={'csp_lda':lda.predict_proba(x[test])};components={};outer_models={}
        for f in (0,1):
            choice=static_choices[f];e=choice['epoch']
            bundle=cached_fit(folder/f'outer_family{f}_static.pt',bank=bank,covariance=covariance,y=y,train=train,validation=test,family=f,epochs=(e,),random_seed=20261205+subject*10000+outer*100+99,anchor_epochs=2 if args.smoke else 40)
            outer_models[f]=bundle;r=bundle['predictions'][e]
            name='csp_cca_static' if f else 'csp_static'
            probabilities[name]=choice['mix']*r['ps']+(1-choice['mix'])*r['pa'];components[name]=r
        probabilities['selected_static']=probabilities['csp_cca_static' if family else 'csp_static']
        for mode in ('projection','features','gates'):
            choice=choices[mode];e=choice['epoch']
            bundle=cached_fit(folder/f'outer_{mode}.pt',bank=bank,covariance=covariance,y=y,train=train,validation=test,family=family,epochs=(e,),random_seed=30261205+subject*10000+outer*100+99,warm=restore(outer_models[family],base_choice['epoch']),mode=mode)
            r=bundle['predictions'][e];probabilities[mode]=choice['mix']*r['ps']+(1-choice['mix'])*r['pa'];components[mode]=r
        np.savez_compressed(folder/'predictions.npz',indices=test,y=y[test],block=block[test],**probabilities)
        np.savez_compressed(folder/'components.npz',**{f'{name}_{k}':v for name,r in components.items() for k,v in r.items()})
        result=dict(subject=subject,fold=outer,status='COMPLETE',seconds=time.monotonic()-started,accuracy_pct={k:float(100*np.mean(v.argmax(1)==y[test])) for k,v in probabilities.items()})
        write(folder/'result.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'local_runs/adaptive_projection_20261205_final')
    parser.add_argument('--subjects',type=int,nargs='+',default=list(range(1,13)))
    parser.add_argument('--folds',type=int,nargs='+',default=list(range(5)))
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.smoke and 'smoke' not in str(args.output):parser.error('Smoke runs require a separate smoke output')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        for subject in args.subjects:run_subject(subject,args)
