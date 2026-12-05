"""Replay every completed extended-budget outer model without retraining."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import numpy as np
import torch
from run_budget_baselines import ROOT, baseline, band_module


def main(root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    spec=importlib.util.spec_from_file_location('additional_audit_models',ROOT/'code/02_model_comparison/additional/models.py')
    additional=importlib.util.module_from_spec(spec);spec.loader.exec_module(additional)
    checks=[];selections={};parameter_counts={};steps={}
    def compare(model,inputs,expected,kind,subject,fold):
        model.eval()
        with torch.no_grad(): actual=torch.softmax(model(*inputs),dim=1).numpy()
        np.testing.assert_allclose(actual,expected,atol=2e-6,rtol=2e-5)
        np.testing.assert_array_equal(actual.argmax(1),expected.argmax(1))
        checks.append(dict(kind=kind,subject=subject,fold=fold,max_probability_error=float(np.max(np.abs(actual-expected)))))
        parameter_counts[kind]=baseline.parameter_counts(model)
    for s in range(1,13):
        public=baseline.load_public_data(ROOT/'data'/f'sub{s:02d}'/'paired_mi.npz',29100+s)
        for kind in ('broad','band'):
            if kind=='band': normalized,_,_=band_module.prepare_inputs(public)
            else: normalized={m:baseline.normalize_trials(public[m])[0] for m in ('eeg','meg')}
            for f in range(5):
                folder=root/f'eegnet_{kind}'/f'sub{s:02d}'/f'fold_{f}'
                training=json.loads((folder/'training.json').read_text())
                train=np.flatnonzero(public['block']!=f);test=np.flatnonzero(public['block']==f)
                np.testing.assert_array_equal(training['train_indices'],train)
                np.testing.assert_array_equal(training['test_indices'],test)
                steps.setdefault(kind,[]).append(training['total_optimizer_steps'])
                with np.load(folder/'predictions.npz') as saved:
                    np.testing.assert_array_equal(saved['indices'],test)
                    x={m:torch.from_numpy(normalized[m][test,None]) for m in ('eeg','meg')}
                    for m in ('eeg','meg'):
                        ckpt=torch.load(folder/f'{m}_model.pt',map_location='cpu',weights_only=False)
                        np.testing.assert_array_equal(ckpt['train_indices'],train)
                        assert ckpt['epochs']==training['selection'][m]
                        model=baseline.make_eegnet(m);model.load_state_dict(ckpt['state_dict'])
                        compare(model,[x[m]],saved[m],kind+'_'+m,s,f)
                    ckpt=torch.load(folder/'fusion_model.pt',map_location='cpu',weights_only=False)
                    np.testing.assert_array_equal(ckpt['train_indices'],train)
                    assert ckpt['epochs']==training['selection']
                    model=baseline.FrozenConcatFeatureFusion();model.load_state_dict(ckpt['state_dict'])
                    compare(model,[x['eeg'],x['meg']],saved['feature_fusion'],kind+'_feature_fusion',s,f)
                    np.testing.assert_allclose(saved['decision_fusion'],.5*(saved['eeg']+saved['meg']),atol=1e-7)
                for m,e in training['selection'].items():selections.setdefault(kind+'_'+m,Counter())[str(e)]+=1
        for f in range(5):
            folder=root/'transformer'/f'sub{s:02d}'/f'fold_{f}'
            ckpt=torch.load(folder/'transformer_model.pt',map_location='cpu',weights_only=False)
            train=np.flatnonzero(public['block']!=f);test=np.flatnonzero(public['block']==f)
            np.testing.assert_array_equal(ckpt['fit_indices'],train)
            selected=json.loads((folder/'transformer_selection.json').read_text())['selected']
            assert selected==ckpt['epochs']
            selections.setdefault('transformer',Counter())[str(selected)]+=1
            model=additional.BidirectionalTransformer();model.load_state_dict(ckpt['state_dict'])
            x=[]
            for m in ('eeg','meg'):
                scale=np.maximum(np.sqrt(np.mean(public[m][train].astype(float)**2,axis=(0,2),keepdims=True)),1e-12).astype('float32')
                np.testing.assert_array_equal(scale,ckpt['scale'][m])
                x.append(torch.from_numpy(np.asarray(public[m][test]/scale,dtype='float32')))
            with np.load(folder/'transformer.npz') as saved:compare(model,x,saved['probability'],'transformer',s,f)
        print(f'P{s:02d}: all saved outer models replayed',flush=True)
    output={'status':'PASS','checkpoints':len(checks),'max_probability_error':max(c['max_probability_error'] for c in checks),'all_prediction_labels_identical':True,'selected_epochs_counts':selections,'parameter_counts':parameter_counts,'eegnet_optimizer_steps_per_outer':steps,'results':checks}
    (root/'checkpoint_audit.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({k:v for k,v in output.items() if k not in ('results','eegnet_optimizer_steps_per_outer')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT/'local_runs/budget_extension_20261205')
    main(parser.parse_args().root)
