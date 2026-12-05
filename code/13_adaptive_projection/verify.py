"""Check training isolation, covariance equivalence and adapter gradients."""
import json
import numpy as np
import torch
from features import ROOT,prepare,fit_bank,log_power,BANDS
from model import Fusion,clone


def main():
    torch.set_num_threads(1);torch.manual_seed(123)
    with np.load(ROOT/'data/sub01/paired_mi.npz') as z:data={k:z[k] for k in ('eeg','meg','y','block')}
    cov,cross,energy=prepare([data['eeg'],data['meg']])
    train=np.flatnonzero(data['block']!=0);test=np.flatnonzero(data['block']==0)
    bank=fit_bank(cov,cross,energy,data['y'],train,pairs=1,alpha=.1)
    changed_cov=cov.copy();changed_cross=cross.copy();changed_energy=energy.copy();labels=data['y'].copy()
    changed_cov[test]*=7;changed_cross[test]*=-3;changed_energy[test]*=20;labels[test]=(labels[test]+1)%3
    other=fit_bank(changed_cov,changed_cross,changed_energy,labels,train,pairs=1,alpha=.1)
    for k in ('scale','csp','cca','mean_csp','std_csp','mean_cca','std_cca'):
        np.testing.assert_array_equal(getattr(bank,k),getattr(other,k))
    ct,a,b=bank.transform(cov)
    freq=np.fft.rfftfreq(1000,1/250.);x=data['eeg'][:3].astype(float)/bank.scale[0,:,None]
    raw=[]
    for band,(lo,hi) in enumerate(BANDS):
        filtered=np.fft.irfft(np.fft.rfft(x)*((freq>=lo)&(freq<=hi)),n=1000)
        projected=np.einsum('kc,nct->nkt',bank.csp[0,band],filtered).reshape(3,-1,8,125)
        raw.append(np.log(projected.var(-1).clip(1e-6)).transpose(0,2,1))
    expected=np.concatenate(raw,axis=-1)
    actual=log_power(ct[:3],torch.tensor(bank.csp)).numpy()[:,0]
    np.testing.assert_allclose(actual,expected,atol=5e-5,rtol=1e-5)
    gradients={};identity={}
    torch.manual_seed(55);left=Fusion(bank,False)
    torch.manual_seed(55);right=Fusion(bank,True)
    for key,value in left.state_dict().items():
        if key.startswith(('pair_encode.','direction_encode.')):continue
        if key in right.state_dict() and value.shape==right.state_dict()[key].shape:
            torch.testing.assert_close(value,right.state_dict()[key],rtol=0,atol=0)
    for family in (False,True):
        base=Fusion(bank,with_cca=family).eval()
        with torch.no_grad():expected=base(a[:10],b[:10])[0]
        for mode in ('projection','features','gates'):
            model=clone(base).enable(mode)
            p,pa,detail=model(a[:10],b[:10],ct[:10] if mode=='projection' else None)
            error=float((p-expected).abs().max());assert error<2e-6
            loss=-p[torch.arange(10),torch.tensor(data['y'][:10])].log().mean();loss.backward()
            grads=[v.grad for v in model.parameters() if v.requires_grad]
            assert all(g is not None and torch.isfinite(g).all() for g in grads)
            norm=sum(float(g.abs().sum()) for g in grads);assert norm>0
            np.testing.assert_allclose(detail['temporal'].detach().numpy().sum(1),1,atol=1e-6)
            np.testing.assert_allclose(detail['branch'].detach().numpy().sum(-1),1,atol=1e-6)
            gradients[f'{family}_{mode}']=norm;identity[f'{family}_{mode}']=error
    result=dict(status='PASS',heldout_signal_and_label_changes_do_not_affect_bank=True,covariance_vs_waveform_max_error=float(np.max(np.abs(actual-np.concatenate(raw,axis=-1)))),adapter_initial_prediction_errors=identity,adapter_gradient_l1=gradients)
    from run import fit
    left=fit(bank,cov,data['y'],train,test,0,(1,),55,anchor_epochs=2)
    right=fit(bank,cov,data['y'],train,test,1,(1,),55,anchor_epochs=2)
    np.testing.assert_array_equal(left['predictions'][1]['pa'],right['predictions'][1]['pa'])
    result['shared_layers_and_trained_anchor_match_across_families']=True
    output=ROOT/'local_runs/adaptive_projection_20261205_final';output.mkdir(parents=True,exist_ok=True)
    (output/'verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__=='__main__':main()
