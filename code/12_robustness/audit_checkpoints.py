"""Replay selected completed checkpoints using uncached, actual EEG/MEG inputs."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from controls import ROOT,configurations,ControlledModel,projection_arrays


def main(root):
    torch.set_num_threads(1)
    results=[]
    # Deterministic coverage of every control and two different participants/folds.
    for name,config in configurations().items():
        for s,f in ((1,0),(12,4)):
            fold=root/name/f'sub{s:02d}'/f'fold_{f}'
            row=json.loads((fold/'result.json').read_text())
            path=fold/row['artifact_directory']
            spec=json.loads((fold/'specification.json').read_text())
            assert spec['control']==config
            model=ControlledModel(config,dropout=spec['training']['dropout'])
            checkpoint=torch.load(path/'model.pt',map_location='cpu',weights_only=False)
            model.load_state_dict(checkpoint['state_dict']);model.eval()
            expected_arrays,_=projection_arrays(config)
            with np.load(path/'projection_arrays.npz') as projection:
                for key,value in expected_arrays.items(): np.testing.assert_array_equal(projection[key],value)
            with np.load(path/'predictions.npz') as saved:
                ix=saved['indices'];expected=saved['probability'];labels=saved['y']
            with np.load(ROOT/'data'/f'sub{s:02d}'/'paired_mi.npz') as source,np.load(path/'scalers.npz') as scales:
                np.testing.assert_array_equal(scales['fit_indices'],spec['train_indices'])
                np.testing.assert_array_equal(labels,source['y'][ix])
                x=[torch.tensor(source[m][ix]/scales[m][None,:,None],dtype=torch.float32) for m in ('eeg','meg')]
            with torch.no_grad(): actual=model(*x).exp().numpy()
            np.testing.assert_allclose(actual,expected,atol=2e-6,rtol=2e-5)
            np.testing.assert_array_equal(actual.argmax(1),expected.argmax(1))
            results.append({'control':name,'subject':s,'fold':f,'max_probability_error':float(np.max(np.abs(actual-expected)))})
    report={'status':'PASS','checkpoints':len(results),'max_probability_error':max(r['max_probability_error'] for r in results),'uncached_raw_signal_replay':True,'results':results}
    (root/'checkpoint_audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='results'}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT/'local_runs/robustness_20261205')
    main(parser.parse_args().root)
