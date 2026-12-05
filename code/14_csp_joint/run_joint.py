"""Two-phase locked nested evaluation: select ALL folds before outer prediction."""
import argparse,copy,hashlib,json,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'13_adaptive_projection'))
import joblib,numpy as np,torch
from threadpoolctl import threadpool_limits
from features import ROOT,prepare,fit_bank
import run as prior
from joint_model import JointFusion

CONFIGS=prior.STAT_CONFIGS
MIX=(.05,.25,.5,.75,.95)
JOINT=[dict(ratio=r,inputs=i) for r in (.05,.1) for i in ('confidence','confidence_energy')]
SEED=20261206

def fingerprint():
    files=[HERE/'protocol.json',HERE/'joint_model.py',HERE/'run_joint.py']+[HERE.parent/'13_adaptive_projection'/x for x in ('features.py','model.py','run.py')]
    return {str(f.relative_to(ROOT)):prior.digest(f) for f in files}

def energy_features(cov,train):
    x=cov.diagonal(dim1=-2,dim2=-1).mean((2,3,4)).clamp_min(1e-8).log()
    mean=x[train].mean(0);std=x[train].std(0,unbiased=False).clamp_min(.05)
    return (x-mean)/std,mean,std

def prediction(model,a,b,cov,energy,ix):
    model.eval()
    with torch.no_grad():p,ps,pa,detail=model(a[ix],b[ix],cov[ix],energy[ix])
    return dict(p=p.numpy(),ps=ps.numpy(),pa=pa.numpy(),**{k:v.numpy() for k,v in detail.items()})

def joint_fit(bank,covariance,y,train,validation,warm,base,config,epochs,seed):
    prior.seed(seed)
    cov,a,b=bank.transform(covariance);energy,mean,std=energy_features(cov,train)
    model=JointFusion(bank,warm['states'][base['epoch']],base['mix'],config['inputs'])
    anchor_before={k:v.detach().clone() for k,v in model.anchor.state_dict().items()}
    other=[p for n,p in model.named_parameters() if p.requires_grad and n!='delta_csp']
    optimizer=torch.optim.AdamW([{'params':other,'lr':.0003},{'params':[model.delta_csp],'lr':.0003*config['ratio']}],weight_decay=.001)
    target=torch.tensor(y,dtype=torch.long);rng=np.random.default_rng(seed)
    states={};predictions={};history=[]
    for epoch in range(max(epochs)+1):
        if epoch:
            model.train();total=0.
            for ix in np.array_split(rng.permutation(train),int(np.ceil(len(train)/30))):
                optimizer.zero_grad(set_to_none=True)
                p,ps,pa,_=model(a[ix],b[ix],cov[ix],energy[ix])
                row=torch.arange(len(ix));labels=target[ix]
                loss=-p[row,labels].clamp_min(1e-8).log().mean()-.2*ps[row,labels].clamp_min(1e-8).log().mean()+.1*model.penalty()
                if not torch.isfinite(loss):raise FloatingPointError('nonfinite joint loss')
                loss.backward();torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],5.)
                optimizer.step();total+=float(loss.detach())*len(ix)
            history.append(total/len(train))
        if epoch in epochs:
            states[epoch]=copy.deepcopy(model.state_dict());predictions[epoch]=prediction(model,a,b,cov,energy,validation)
    for k,v in model.anchor.state_dict().items():torch.testing.assert_close(v,anchor_before[k],rtol=0,atol=0)
    return dict(bank=bank,states=states,predictions=predictions,history=history,train_indices=train,validation_indices=validation,base=base,config=config,energy_mean=mean,energy_std=std,seed=seed)

def cached(path,function,**kwargs):
    if path.exists():return torch.load(path,map_location='cpu',weights_only=False)
    result=function(**kwargs);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');torch.save(result,temp);temp.replace(path)
    return result

def join(bundles,train,epoch,key):
    pos={int(v):i for i,v in enumerate(train)};out=np.full((len(train),3),np.nan);seen=np.zeros(len(train),int)
    for b in bundles:
        assert set(b['train_indices']).isdisjoint(b['validation_indices'])
        ix=[pos[int(v)] for v in b['validation_indices']];out[ix]=b['predictions'][epoch][key];seen[ix]+=1
    assert (seen==1).all() and np.isfinite(out).all()
    return out

def process(subject,args):
    source=ROOT/'data'/f'sub{subject:02d}'/'paired_mi.npz'
    with np.load(source) as z:eeg,meg,y,block=[z[k] for k in ('eeg','meg','y','block')]
    covariance,cross,raw=prepare((eeg,meg));del eeg,meg
    folder=args.output/f'sub{subject:02d}';folder.mkdir(parents=True,exist_ok=True)
    fp=dict(code=fingerprint(),data=prior.digest(source),smoke=args.smoke)
    if (folder/'fingerprint.json').exists():assert json.loads((folder/'fingerprint.json').read_text())==fp
    prior.write(folder/'fingerprint.json',fp)
    epochs=(1,2) if args.smoke else (30,60,120)
    je=(0,1) if args.smoke else (0,15,30)
    configs=CONFIGS[:1] if args.smoke else CONFIGS
    joints=JOINT[:1] if args.smoke else JOINT
    for outer in args.folds:
        dest=folder/f'fold_{outer}';dest.mkdir(exist_ok=True)
        train=np.flatnonzero(block!=outer);test=np.flatnonzero(block==outer)
        if args.phase=='select':
            if (dest/'selection.json').exists():continue
            started=time.monotonic();inner=[(v,np.flatnonzero((block!=outer)&(block!=v)),np.flatnonzero(block==v)) for v in range(5) if v!=outer]
            static_records=[];bundles_by_config={}
            for ci,config in enumerate(configs):
                bundles=[]
                for vb,tr,va in inner:
                    bankpath=dest/'inner'/f'bank{ci}_{vb}.joblib';bankpath.parent.mkdir(exist_ok=True)
                    if bankpath.exists():bank=joblib.load(bankpath)
                    else:bank=fit_bank(covariance,cross,raw,y,tr,**config);joblib.dump(bank,bankpath)
                    np.testing.assert_array_equal(bank.train_indices,tr)
                    bundle=cached(dest/'inner'/f'base{ci}_{vb}.pt',prior.fit,bank=bank,covariance=covariance,y=y,train=tr,validation=va,family=0,epochs=epochs,random_seed=SEED+subject*10000+outer*100+vb,anchor_epochs=2 if args.smoke else 40)
                    bundles.append(bundle)
                bundles_by_config[ci]=bundles
                for e in epochs:
                    ps=join(bundles,train,e,'ps');pa=join(bundles,train,e,'pa')
                    for mix in MIX:static_records.append((*prior.score(mix*ps+(1-mix)*pa,y[train]),ci,e,mix))
            best=min(static_records);ci,e,mix=best[2:];base=dict(epoch=e,mix=mix,config_index=ci)
            chosen=bundles_by_config[ci]
            ps=join(chosen,train,e,'ps');pa=join(chosen,train,e,'pa')
            np.savez_compressed(dest/'inner_base.npz',indices=train,y=y[train],ps=ps,pa=pa,p=mix*ps+(1-mix)*pa)
            joint_records=[]
            for ji,config in enumerate(joints):
                bundles=[]
                for warm,(vb,tr,va) in zip(chosen,inner):
                    bundle=cached(dest/'inner'/f'joint{ji}_{vb}.pt',joint_fit,bank=warm['bank'],covariance=covariance,y=y,train=tr,validation=va,warm=warm,base=base,config=config,epochs=je,seed=SEED+subject*10000+outer*100+vb)
                    bundles.append(bundle)
                for epoch in je:
                    p=join(bundles,train,epoch,'p');joint_records.append((*prior.score(p,y[train]),epoch,ji))
                    np.savez_compressed(dest/'inner'/f'joint{ji}_epoch{epoch}_oof.npz',indices=train,y=y[train],p=p,ps=join(bundles,train,epoch,'ps'),pa=join(bundles,train,epoch,'pa'))
            jb=min(joint_records)
            prior.write(dest/'selection.json',dict(subject=subject,fold=outer,train_indices=train.tolist(),test_indices=test.tolist(),base=base,statistics=configs[ci],joint=dict(epoch=jb[2],config_index=jb[3],**joints[jb[3]]),static_candidates=[list(v) for v in static_records],joint_candidates=[list(v) for v in joint_records],seconds=time.monotonic()-started))
            print(json.dumps(dict(subject=subject,fold=outer,status='SELECTION_LOCKED',seconds=round(time.monotonic()-started,1))),flush=True)
        else:
            if (dest/'predictions.npz').exists():continue
            selection=json.loads((dest/'selection.json').read_text());base=selection['base'];jc=selection['joint']
            bank=fit_bank(covariance,cross,raw,y,train,**selection['statistics'])
            warm=cached(dest/'outer_base.pt',prior.fit,bank=bank,covariance=covariance,y=y,train=train,validation=test,family=0,epochs=(base['epoch'],),random_seed=SEED+subject*10000+outer*100+99,anchor_epochs=2 if args.smoke else 40)
            adapted=cached(dest/'outer_joint.pt',joint_fit,bank=bank,covariance=covariance,y=y,train=train,validation=test,warm=warm,base=base,config=jc,epochs=(jc['epoch'],),seed=SEED+subject*10000+outer*100+99)
            r=warm['predictions'][base['epoch']];q=adapted['predictions'][jc['epoch']]
            np.testing.assert_allclose(r['pa'],q['pa'],atol=1e-7)
            np.savez_compressed(dest/'predictions.npz',indices=test,y=y[test],block=block[test],static=base['mix']*r['ps']+(1-base['mix'])*r['pa'],joint=q['p'],anchor=q['pa'],structured=q['ps'],static_structured=r['ps'],lam=q['lam'])
            print(json.dumps(dict(subject=subject,fold=outer,status='OUTER_SAVED')),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'local_runs/csp_joint_20261205')
    parser.add_argument('--subjects',type=int,nargs='+',default=list(range(1,13)))
    parser.add_argument('--folds',type=int,nargs='+',default=list(range(5)))
    parser.add_argument('--phase',choices=('select','outer'),required=True)
    parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    if args.smoke and 'smoke' not in str(args.output):parser.error('Separate smoke directory required')
    if args.phase=='outer' and not args.smoke:
        selections=[args.output/f'sub{s:02d}'/f'fold_{f}'/'selection.json' for s in range(1,13) for f in range(5)]
        assert all(p.exists() for p in selections),'All 60 inner selections must be locked before outer evaluation'
        manifest={str(p.relative_to(args.output)):prior.digest(p) for p in selections}
        lock=args.output/'selection_lock.json'
        if lock.exists():assert json.loads(lock.read_text())==manifest
        else:prior.write(lock,manifest)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(1):
        for subject in args.subjects:process(subject,args)
