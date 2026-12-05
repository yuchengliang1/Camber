"""Standalone inference from a converted checkpoint; original dictionary not needed."""
import argparse
from pathlib import Path
import numpy as np
import torch
from architecture import make_model

def load_model(checkpoint):
    bundle=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model=make_model(variant=bundle['variant'],dropout=bundle['dropout'])
    model.load_state_dict(bundle['state_dict'],strict=True)
    model.freeze_anchor();model.eval()
    return model,bundle

def predict(checkpoint,eeg,meg,batch_size=30):
    model,bundle=load_model(checkpoint);outputs=[]
    with torch.no_grad():
        for start in range(0,len(eeg),batch_size):
            inputs=[torch.tensor(np.asarray(x[start:start+batch_size],dtype='float32'))/bundle[m+'_scale'][None,:,None] for x,m in ((eeg,'eeg'),(meg,'meg'))]
            outputs.append(model(*inputs).exp().numpy())
    return np.concatenate(outputs)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    torch.set_num_threads(1)
    with np.load(args.data) as z:probability=predict(args.checkpoint,z['eeg'],z['meg'])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output,probability=probability,prediction=probability.argmax(1))
