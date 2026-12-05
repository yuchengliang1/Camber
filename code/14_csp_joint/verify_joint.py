"""Meaningful checks for frozen Anchor, gradients, initialization and held-out isolation."""
import json
import numpy as np
import torch
from run_joint import ROOT,prior,joint_fit,JointFusion,energy_features

def main():
    torch.set_num_threads(1)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        path=ROOT/'local_runs/csp_joint_smoke_20261205/sub01/fold_0/inner'
        warm=torch.load(path/'base0_1.pt',weights_only=False,map_location='cpu')
        bank=warm['bank'];train=warm['train_indices'];val=warm['validation_indices']
        with np.load(ROOT/'data/sub01/paired_mi.npz') as z:
            from features import prepare
            covariance,cross,raw=prepare((z['eeg'],z['meg']));y=z['y'].copy()
        cov,a,b=bank.transform(covariance);energy,mean,std=energy_features(cov,train)
        base=dict(epoch=2,mix=.25);config=dict(ratio=.1,inputs='confidence_energy')
        prior.seed(31);model=JointFusion(bank,warm['states'][2],.25,config['inputs'])
        old=prior.restore(warm,2)
        with torch.no_grad():
            ps,pa,_=old(a[val],b[val]);p,js,ja,_=model(a[val],b[val],cov[val],energy[val])
        torch.testing.assert_close(js,ps,atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(ja,pa,atol=1e-7,rtol=1e-7)
        torch.testing.assert_close(p,.25*ps+.75*pa,atol=1e-6,rtol=1e-6)
        p,ps,pa,_=model(a[train],b[train],cov[train],energy[train]);labels=torch.tensor(y[train])
        loss=-p[torch.arange(len(train)),labels].log().mean()-.2*ps[torch.arange(len(train)),labels].log().mean()+.1*model.penalty();loss.backward()
        gradients={}
        for name,param in model.named_parameters():
            if name.startswith('anchor.'):
                assert not param.requires_grad and param.grad is None
            elif param.requires_grad:
                assert param.grad is not None and torch.isfinite(param.grad).all(),name
                gradients[name]=float(param.grad.abs().sum())
        assert gradients['delta_csp']>0 and gradients['mixing_gate.weight']>0
        with torch.no_grad():
            model.delta_csp.add_(torch.randn_like(model.delta_csp)*.02)
            changed=model(a[val],b[val],cov[val],energy[val])[2]
        torch.testing.assert_close(changed,ja,rtol=0,atol=0)
        common=dict(bank=bank,covariance=covariance,train=train,validation=val,warm=warm,base=base,config=config,epochs=(1,),seed=311)
        first=joint_fit(y=y,**common)
        altered=y.copy();held=np.setdiff1d(np.arange(len(y)),train);altered[held]=(altered[held]+1)%3
        changed_cov=covariance.copy();changed_cov[held]*=2
        common['covariance']=changed_cov
        second=joint_fit(y=altered,**common)
        for k,v in first['states'][1].items():torch.testing.assert_close(v,second['states'][1][k],rtol=0,atol=0)
        out=dict(status='PASS',warm_start_matches_static=True,anchor_unchanged_under_projection_perturbation=True,all_joint_gradients_finite=True,projection_gradient=gradients['delta_csp'],mixing_gradient=gradients['mixing_gate.weight'],heldout_signal_and_label_changes_leave_training_identical=True)
        dest=ROOT/'local_runs/csp_joint_20261205';dest.mkdir(exist_ok=True)
        prior.write(dest/'verification.json',out);print(json.dumps(out))

if __name__=='__main__':main()
