"""Numerical and gradient checks for the isolated robustness implementations."""
import copy
import json
import numpy as np
import torch
from controls import ROOT, base, coefficients, configurations, projection_arrays, ControlledModel, CachedBank, index_view, slots
import run_nested_hierarchical_pair_anchor_v25 as trainer


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source=ROOT/'results/01_training_validation/full_and_ablations/sub01'/base.FULL_VARIANT/'fold_0/outer'
    spec=json.loads((source/'specification.json').read_text())
    tr=np.array(spec['train_indices']); test=np.array(spec['evaluation_indices'])
    with np.load(ROOT/'data/sub01/paired_mi.npz') as z:
        signals=[torch.tensor(z[k]/trainer._fit_scale_raw(z[k],tr)[None,:,None],dtype=torch.float32) for k in ('eeg','meg')]
        y=torch.tensor(z['y'],dtype=torch.long)
    trainer._seed(spec['seed'])
    original=base.HierarchicalPairAnchorModelV25(dropout=0.)
    altered=ControlledModel({})
    altered.load_state_dict(original.state_dict())
    original.fit_controller_calibration(signals[0][tr],signals[1][tr])
    original.fit_anchor_mixing_calibration(signals[0][tr],signals[1][tr])
    altered.load_state_dict(original.state_dict())
    original.eval(); altered.eval()
    batch=test[:6]
    first=original(*[x[batch] for x in signals]); second=altered(*[x[batch] for x in signals])
    torch.testing.assert_close(first,second,atol=0,rtol=0)
    arrays,_=projection_arrays({})
    altered.coordinates=CachedBank(arrays,*signals)
    cached=altered(index_view(batch),index_view(batch))
    torch.testing.assert_close(first,cached,atol=2e-6,rtol=2e-6)
    trainer._smoothed_nll(first,y[batch],.03).mean().backward()
    trainer._smoothed_nll(cached,y[batch],.03).mean().backward()
    grad_error=0.
    for (n,p),(m,q) in zip(original.named_parameters(),altered.named_parameters()):
        assert n==m
        if p.grad is not None:
            torch.testing.assert_close(p.grad,q.grad,atol=2e-6,rtol=2e-5)
            grad_error=max(grad_error,float((p.grad-q.grad).abs().max()))
    bank=coefficients.registry_arrays()
    for name,cfg in configurations().items():
        arr,permutation=projection_arrays(cfg)
        arr2,_=projection_arrays(cfg)
        for k in arr: np.testing.assert_array_equal(arr[k],arr2[k])
        if cfg.get('basis')=='permuted':
            for m in range(2):
                before=np.stack([bank[k][ix] for k,ix in slots(m)])
                after=np.stack([arr[k][ix] for k,ix in slots(m)])
                np.testing.assert_array_equal(after,before[permutation])
        candidate=ControlledModel(cfg); candidate.coordinates=altered.coordinates
        candidate.fit_controller_calibration(index_view(tr),index_view(tr))
        candidate.fit_anchor_mixing_calibration(index_view(tr),index_view(tr))
        out=candidate.forward_with_details(index_view(batch),index_view(batch))
        for key in ('branch_weights','interaction_weights'):
            torch.testing.assert_close(out[key].sum(-1),torch.ones_like(out[key].sum(-1)))
        torch.testing.assert_close(out['local_weights'].sum(1),torch.full_like(out['local_weights'].sum(1),8))
        assert base.parameter_count(candidate)==base.parameter_count(original)
        if cfg.get('free_gates'):
            assert torch.count_nonzero(out['temporal_public_logits'])==0
            assert torch.count_nonzero(out['branch_public_logits'])==0
            assert torch.count_nonzero(out['anchor_public_cue'])==0
            torch.testing.assert_close(out['mix_weight'],torch.full_like(out['mix_weight'],.5))
            candidate.anchor_mix_residual[-1].weight.data.fill_(.1)
            candidate._mix_weight(index_view(batch),index_view(batch))[0].sum().backward()
            assert candidate.anchor_mix_residual[0].weight.grad.abs().max()>0
    report={'status':'PASS','controls':len(configurations()),'reference_forward_exact':True,'cached_forward_max_error':float((first-cached).abs().max()),'cached_gradient_max_error':grad_error,'projection_determinism':True,'permutation_preserves_active_span':True,'free_gate_hidden_gradient':True}
    folder=ROOT/'local_runs/robustness_20261205'; folder.mkdir(exist_ok=True)
    (folder/'verification.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))


if __name__=='__main__': main()
