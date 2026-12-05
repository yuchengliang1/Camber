"""Check shared-prefix checkpoint training against the original EEGNet trainer."""
import json
import numpy as np
import torch
from run_budget_baselines import ROOT, baseline, nested, fit, _seed
from run_eegnet_blocks import _train_classifier


def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    public=baseline.load_public_data(ROOT/'data/sub01/paired_mi.npz',29101)
    split=nested.make_nested_splits(public['block'])[0]['inner'][0]
    tr,va=split['train_indices'],split['validation_indices']
    x=torch.from_numpy(baseline.normalize_trials(public['eeg'])[0][:,None])
    y=torch.tensor(public['y'],dtype=torch.long);seed=12345
    _seed(seed); model=baseline.make_eegnet('eeg')
    checkpoints,states,_=fit(model,x,y,tr,va,(1,2),seed,.0008,.001)
    errors={}
    for epochs in (1,2):
        _seed(seed); reference=baseline.make_eegnet('eeg')
        _train_classifier(reference,x[tr],y[tr],epochs=epochs,seed=seed,lr=.0008,weight_decay=.001)
        with torch.no_grad(): p=torch.softmax(reference(x[va]),1).numpy()
        np.testing.assert_allclose(p,checkpoints[epochs],atol=0,rtol=0)
        for key,value in reference.state_dict().items(): torch.testing.assert_close(value,states[epochs][key],atol=0,rtol=0)
        errors[str(epochs)]=float(np.max(np.abs(p-checkpoints[epochs])))
    output=ROOT/'local_runs/budget_extension_20261205';output.mkdir(exist_ok=True)
    result={'status':'PASS','prefix_checkpoint_probability_errors':errors,'weights_and_batchnorm_exactly_match_original':True}
    (output/'verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__=='__main__': main()
