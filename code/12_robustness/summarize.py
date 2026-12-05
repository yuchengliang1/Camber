"""Audit completion and summarize independent robustness runs at participant level."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
from controls import ROOT,configurations,SEEDS,base
sys.path.insert(0,str(ROOT/'code/09_summary'))
from paired_statistics import exact_signflip,holm


def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def audit_controls(root):
    complete={};counts={};rows=[]
    for name in configurations():
        files=[root/name/f'sub{s:02d}'/f'fold_{f}'/'result.json' for s in range(1,13) for f in range(5)]
        counts[name]=sum(p.exists() for p in files)
        if counts[name]!=60:continue
        values=[]
        for s in range(1,13):
            with np.load(ROOT/'data'/f'sub{s:02d}'/'paired_mi.npz') as z: y=z['y'];block=z['block']
            predicted=np.full(150,-1);coverage=np.zeros(150,int)
            for f in range(5):
                fold=root/name/f'sub{s:02d}'/f'fold_{f}'
                result=json.loads((fold/'result.json').read_text());spec=json.loads((fold/'specification.json').read_text())
                assert spec['training']['epochs']==120 and spec['training']['anchor_epochs']==40
                assert result['main_steps']==600 and result['anchor_steps']==200
                with np.load(fold/result['artifact_directory']/'predictions.npz') as z:
                    ix=z['indices'];np.testing.assert_array_equal(ix,np.flatnonzero(block==f));np.testing.assert_array_equal(z['y'],y[ix])
                    np.testing.assert_array_equal(z['prediction'],z['probability'].argmax(1))
                    predicted[ix]=z['prediction'];coverage[ix]+=1
            assert (coverage==1).all()
            acc=float(100*np.mean(predicted==y));values.append(acc)
            rows.append({'participant':f'P{s:02d}','method':name,'accuracy_pct':acc})
        complete[name]=np.asarray(values)
    return complete,counts,rows


def audit_budget(root):
    values={};rows=[];counts={}
    for kind in ('broad','band','transformer'):
        folder=root/('transformer' if kind=='transformer' else f'eegnet_{kind}')
        filename='transformer.npz' if kind=='transformer' else 'result.json'
        counts[kind]=sum((folder/f'sub{s:02d}'/f'fold_{f}'/filename).exists() for s in range(1,13) for f in range(5))
        if counts[kind]!=60:continue
        for s in range(1,13):
            with np.load(ROOT/'data'/f'sub{s:02d}'/'paired_mi.npz') as z:y=z['y'];block=z['block']
            methods=['transformer'] if kind=='transformer' else ['eeg','meg','decision_fusion','feature_fusion','feature_fusion_head30']
            probabilities={m:np.full((150,3),np.nan) for m in methods};coverage=np.zeros(150,int)
            for f in range(5):
                fold=folder/f'sub{s:02d}'/f'fold_{f}'
                with np.load(fold/('transformer.npz' if kind=='transformer' else 'predictions.npz')) as z:
                    ix=z['indices'];np.testing.assert_array_equal(ix,np.flatnonzero(block==f));np.testing.assert_array_equal(z['y'],y[ix]);coverage[ix]+=1
                    for m in methods:probabilities[m][ix]=z['probability' if kind=='transformer' else m]
                selection=json.loads((fold/('transformer_selection.json' if kind=='transformer' else 'training.json')).read_text())
                keys=['transformer'] if kind=='transformer' else ['eeg','meg','head']
                for k in keys:
                    with np.load(fold/f'{k}_inner_predictions.npz') as z:
                        np.testing.assert_array_equal(z['indices'],np.flatnonzero(block!=f))
                        np.testing.assert_array_equal(z['y'],y[z['indices']])
                        scores=[]
                        for e in (10,30,60,120):
                            p=z[str(e)];scores.append((-int((p.argmax(1)==z['y']).sum()),float(-np.log(np.maximum(p[np.arange(120),z['y']],1e-12)).mean()),e))
                        chosen=selection['selected'] if kind=='transformer' else selection['selection'][k]
                        assert chosen==min(scores)[2]
            assert (coverage==1).all()
            for m,p in probabilities.items():
                assert np.isfinite(p).all();np.testing.assert_allclose(p.sum(1),1,atol=1e-5)
                name=m if kind=='transformer' else f'{kind}_{m}'
                acc=float(100*np.mean(p.argmax(1)==y));values.setdefault(name,[]).append(acc)
                rows.append({'participant':f'P{s:02d}','method':name,'accuracy_pct':acc})
    return {k:np.array(v) for k,v in values.items()},counts,rows


def main(control_root,budget_root,output):
    output.mkdir(parents=True,exist_ok=True)
    controls,control_counts,cr=audit_controls(control_root)
    budgets,budget_counts,br=audit_budget(budget_root)
    status={'control_completed':sum(control_counts.values()),'control_expected':19*60,'by_control':control_counts,'budget_completed':sum(budget_counts.values()),'budget_expected':180,'by_budget':budget_counts,'complete':all(v==60 for v in [*control_counts.values(),*budget_counts.values()])}
    (output/'status.json').write_text(json.dumps(status,indent=2))
    write_csv(output/'participant_accuracy.csv',cr+br)
    rng=np.random.default_rng(20261205);boot=rng.integers(0,12,(10000,12))
    results=[]
    if 'reference' in controls:
        ref=controls['reference'];evaluated=dict(controls)
        for prefix in ('basis_random','index_permutation'):
            keys=[f'{prefix}_{s}' for s in SEEDS]
            if all(k in controls for k in keys):evaluated[prefix+'_seed_mean']=np.mean([controls[k] for k in keys],axis=0)
        for name,v in evaluated.items():
            delta=ref-v;ci=np.quantile(delta[boot].mean(1),[.025,.975])
            results.append({'method':name,'accuracy_pct':float(v.mean()),'reference_minus_control_pp':float(delta.mean()),'paired_ci_low':float(ci[0]),'paired_ci_high':float(ci[1]),'p_exact':exact_signflip(delta)})
        families={'basis_and_indices':['basis_dct','basis_random_seed_mean','index_permutation_seed_mean'],'gates':[k for k in configurations() if k.startswith(('temporal_','branch_','mix_','residual_','free_'))]}
        for family,names in families.items():
            selected=[r for r in results if r['method'] in names]
            if len(selected)==len(names):
                for row,p in zip(selected,holm([r['p_exact'] for r in selected])):row['family']=family;row['p_holm']=p
        for row in results:row.setdefault('family','descriptive_seed_or_reference');row.setdefault('p_holm',None)
    write_csv(output/'control_comparisons.csv',results)
    budget_rows=[]
    for name,v in budgets.items():
        ci=np.quantile(v[boot].mean(1),[.025,.975])
        budget_rows.append({'method':name,'accuracy_pct':float(v.mean()),'participant_ci_low':float(ci[0]),'participant_ci_high':float(ci[1])})
    write_csv(output/'extended_budget_accuracy.csv',budget_rows)
    comparisons=[]
    for name,v in budgets.items():
        previous=[]
        for s in range(1,13):
            source=ROOT/'data'/f'sub{s:02d}'/'paired_mi.npz'
            if name=='transformer':
                path=ROOT/'local_runs/additional_baselines_20261204'/f'sub{s:02d}'/'transformer_oof.npz'
                key='probability'
            else:
                kind,method=name.split('_',1)
                path=ROOT/'results/02_model_comparison'/f'eegnet_{kind}'/f'sub{s:02d}'/'oof_predictions.npz'
                suffix={'eeg':'eeg','meg':'meg','decision_fusion':'decision','feature_fusion':'feature_concat','feature_fusion_head30':'feature_concat'}[method]
                key=('eegnet_' if kind=='broad' else 'eegnet_band_')+suffix
            if not path.exists():break
            with np.load(path) as old,np.load(source) as public:
                np.testing.assert_array_equal(old['y'],public['y'])
                np.testing.assert_array_equal(old['block'],public['block'])
                previous.append(100*np.mean(old[key].argmax(1)==old['y']))
        if len(previous)!=12:continue
        previous=np.array(previous);delta=v-previous
        ci=np.quantile(delta[boot].mean(1),[.025,.975])
        row={'method':name,'archived_accuracy_pct':float(previous.mean()),'extended_accuracy_pct':float(v.mean()),'extended_minus_archived_pp':float(delta.mean()),'paired_ci_low':float(ci[0]),'paired_ci_high':float(ci[1]),'comparison_note':('encoder ceiling plus nested head budget selection' if name.endswith('_feature_fusion') else 'extended epoch ceiling; original fusion-head duration retained where applicable')}
        if 'reference' in controls:
            gain=controls['reference']-v;limits=np.quantile(gain[boot].mean(1),[.025,.975])
            row.update(reference_minus_extended_pp=float(gain.mean()),reference_gain_ci_low=float(limits[0]),reference_gain_ci_high=float(limits[1]))
        comparisons.append(row)
    write_csv(output/'budget_comparisons.csv',comparisons)
    print(json.dumps(status),flush=True)
    if len(controls)==len(configurations()):
        from report import make_report
        make_report(output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controls',type=Path,default=ROOT/'local_runs/robustness_20261205')
    parser.add_argument('--budgets',type=Path,default=ROOT/'local_runs/budget_extension_20261205')
    parser.add_argument('--output',type=Path,default=ROOT/'local_runs/robustness_analysis_20261205')
    args=parser.parse_args();main(args.controls,args.budgets,args.output)
