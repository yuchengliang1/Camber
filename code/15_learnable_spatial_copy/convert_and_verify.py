"""Transfer all archived Full checkpoints and verify actual held-out forwards."""
import argparse,csv,hashlib,html,json,shutil,sys
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from architecture import make_model,FULL_VARIANT
from spatial_bank import convert_state,slots
from infer import load_model

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'code/00_shared/models'))
import hierarchical_pair_anchor_models_v25 as original

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
def csvwrite(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def verify_features(left,right,inputs):
    errors={}
    with torch.no_grad():
        for m,x in enumerate(inputs):
            for name in ('direct','pair','anchor','controller','branch','anchor_route'):
                a=getattr(left,name+'_features')(x,m);b=getattr(right,name+'_features')(x,m)
                torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-5)
                errors[f'{m}_{name}']=float((a-b).abs().max())
            for direction in range(2):
                a=left.path_features(x,direction,m);b=right.path_features(x,direction,m)
                torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-5)
                errors[f'{m}_direction{direction}']=float((a-b).abs().max())
    return errors

def parameter_checks(model,inputs,labels):
    named=dict(model.named_parameters())
    spatial=[named[f'coordinates.filters.{m}.weight'] for m in range(2)]
    assert sum(p.numel() for p in spatial)==3072 and all(p.requires_grad for p in spatial)
    assert not any(k.startswith('coordinates.') and k!='coordinates.band_fft_masks' for k,_ in model.named_buffers())
    # A linear rescaling must reach the output unchanged: no hidden row normalization.
    with torch.no_grad():
        z=model.coordinates.spatial_output(inputs[0][:2],0)
        p=spatial[0];saved=p.clone();p[0].mul_(2)
        changed=model.coordinates.spatial_output(inputs[0][:2],0)
        torch.testing.assert_close(changed[:,:,0],2*z[:,:,0],atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(changed[:,:,1:],z[:,:,1:],atol=1e-6,rtol=1e-6)
        p.copy_(saved)
    model.zero_grad(set_to_none=True)
    output=model(*[x[:6] for x in inputs]);loss=torch.nn.functional.nll_loss(output,torch.tensor(labels[:6],dtype=torch.long))
    loss.backward()
    gradients=[]
    for p in spatial:
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
        gradients.append(dict(l1=float(p.grad.abs().sum()),nonzero_rows=int((p.grad.abs().sum(1)>0).sum())))
    model.zero_grad(set_to_none=True)
    return dict(spatial_trainable_parameters=3072,forward_is_unconstrained_linear=True,gradient_check=gradients,no_optimizer_step=True)

def main(args):
    args.output.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((HERE/'copy_manifest.json').read_text())
    assert sha(ROOT/manifest['source'])==manifest['source_sha256']
    assert sha(HERE/'architecture.py')==manifest['architecture_sha256']
    runtime=args.output/'runtime';runtime.mkdir(exist_ok=True)
    for name in ('architecture.py','spatial_bank.py','infer.py','README.txt','copy_manifest.json'):
        shutil.copy2(HERE/name,runtime/name)
    rows=[];participant=[];trialrows=[];sources={};max_features={};max_details={};max_saved=0.;checks=None
    for subject in args.subjects:
        data_path=ROOT/'data'/f'sub{subject:02d}'/'paired_mi.npz';sources[str(data_path.relative_to(ROOT))]=sha(data_path)
        with np.load(data_path) as data:raw={k:data[k] for k in ('eeg','meg','y','block')}
        all_prob=np.full((len(raw['y']),3),np.nan);all_ref=np.full_like(all_prob,np.nan);seen=np.zeros(len(all_prob),int)
        for fold in args.folds:
            base=ROOT/'results/01_training_validation/full_and_ablations'/f'sub{subject:02d}'/FULL_VARIANT/f'fold_{fold}'/'outer'
            paths=[base/n for n in ('model.pt','scalers.npz','specification.json','predictions.npz')]
            for p in paths:sources[str(p.relative_to(ROOT))]=sha(p)
            specification=json.loads((base/'specification.json').read_text());ix=np.array(specification['evaluation_indices'])
            np.testing.assert_array_equal(ix,np.flatnonzero(raw['block']==fold))
            assert set(ix).isdisjoint(specification['train_indices'])
            checkpoint=torch.load(base/'model.pt',map_location='cpu',weights_only=False)
            state=checkpoint.get('state_dict',checkpoint)
            with np.load(base/'scalers.npz') as s:
                np.testing.assert_array_equal(s['fit_indices'],specification['train_indices'])
                scales={m:torch.tensor(s[m+'_scale']) for m in ('eeg','meg')}
            with np.load(base/'predictions.npz') as s:saved={k:s[k] for k in s.files}
            np.testing.assert_array_equal(saved['indices'],ix);np.testing.assert_array_equal(saved['y'],raw['y'][ix])
            x=[torch.tensor(raw[m][ix],dtype=torch.float32)/scales[m][None,:,None] for m in ('eeg','meg')]
            dropout=float(specification['config']['dropout'])
            reference=original.make_model(variant=FULL_VARIANT,dropout=dropout)
            reference.load_state_dict(state,strict=True);reference.freeze_anchor();reference.eval()
            model=make_model(variant=FULL_VARIANT,dropout=dropout)
            transferred=convert_state(state);model.load_state_dict(transferred,strict=True);model.freeze_anchor();model.eval()
            for k,v in state.items():
                if not k.startswith('coordinates.'):torch.testing.assert_close(model.state_dict()[k],v,atol=0,rtol=0)
            feature_error=verify_features(reference.coordinates,model.coordinates,x)
            for k,v in feature_error.items():max_features[k]=max(max_features.get(k,0.),v)
            with torch.no_grad():
                before=reference.forward_with_details(*x);after=model.forward_with_details(*x)
            for k,a in before.items():
                b=after[k];torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-5)
                max_details[k]=max(max_details.get(k,0.),float((a-b).abs().max()))
                if k in saved:np.testing.assert_allclose(b.numpy(),saved[k],atol=2e-5,rtol=2e-5)
            probability=after['log_probability'].exp().numpy();ref=before['log_probability'].exp().numpy()
            np.testing.assert_allclose(probability,saved['probability'],atol=2e-6,rtol=2e-5)
            np.testing.assert_array_equal(probability.argmax(1),saved['prediction'])
            np.testing.assert_array_equal(probability.argmax(1),ref.argmax(1))
            maximum=float(np.max(np.abs(probability-saved['probability'])));max_saved=max(max_saved,maximum)
            if checks is None:checks=parameter_checks(model,x,raw['y'][ix])
            dest=args.output/f'sub{subject:02d}'/f'fold_{fold}';dest.mkdir(parents=True,exist_ok=True)
            payload=dict(format='CAMBER_unconstrained_linear_spatial_copy_v1',variant=FULL_VARIANT,dropout=dropout,state_dict=transferred,eeg_scale=scales['eeg'],meg_scale=scales['meg'],train_indices=specification['train_indices'],evaluation_indices=ix.tolist(),source_model_sha256=sources[str((base/'model.pt').relative_to(ROOT))],initialization='Transferred normalized original coordinate weights; not learned anew',runtime_sha256={n:sha(runtime/n) for n in ('architecture.py','spatial_bank.py','infer.py')})
            torch.save(payload,dest/'model.pt')
            restored,_=load_model(dest/'model.pt')
            with torch.no_grad():reloaded=restored(*x).exp().numpy()
            np.testing.assert_array_equal(reloaded,probability)
            np.savez_compressed(dest/'predictions.npz',indices=ix,y=raw['y'][ix],prediction=probability.argmax(1),probability=probability,**{k:v.numpy() for k,v in after.items() if k!='log_probability'})
            write(dest/'verification.json',dict(status='PASS',trials=len(ix),max_probability_error_vs_archive=maximum,max_probability_error_vs_original_forward=float(np.max(np.abs(probability-ref))),same_labels=True,reload_exact=True))
            seen[ix]+=1;all_prob[ix]=probability;all_ref[ix]=saved['probability']
            rows.append(dict(participant=f'P{subject:02d}',fold=fold,trials=len(ix),accuracy_pct=float(100*np.mean(probability.argmax(1)==raw['y'][ix])),max_probability_error=maximum))
            for j,index in enumerate(ix):trialrows.append(dict(participant=f'P{subject:02d}',trial=int(index),fold=fold,label=int(raw['y'][index]),original_prediction=int(saved['prediction'][j]),new_prediction=int(probability[j].argmax()),p0=float(probability[j,0]),p1=float(probability[j,1]),p2=float(probability[j,2])))
            print(json.dumps(dict(subject=subject,fold=fold,status='PASS',max_probability_error=maximum)),flush=True)
        if len(args.folds)==5:
            assert (seen==1).all()
            np.savez_compressed(args.output/f'sub{subject:02d}'/'oof_predictions.npz',y=raw['y'],block=raw['block'],probability=all_prob,prediction=all_prob.argmax(1),covered=seen)
            participant.append(dict(participant=f'P{subject:02d}',original_accuracy_pct=float(100*np.mean(all_ref.argmax(1)==raw['y'])),new_accuracy_pct=float(100*np.mean(all_prob.argmax(1)==raw['y']))))
    for p,expected in sources.items():assert sha(ROOT/p)==expected,'Source was changed: '+p
    full=sorted(args.subjects)==list(range(1,13)) and sorted(args.folds)==list(range(5))
    summary=dict(status='PASS',complete_12_by_5=full,checkpoints=len(rows),trials=len(trialrows),original_accuracy_pct=float(100*np.mean([r['original_prediction']==r['label'] for r in trialrows])),new_accuracy_pct=float(100*np.mean([r['new_prediction']==r['label'] for r in trialrows])),changed_predictions=sum(r['original_prediction']!=r['new_prediction'] for r in trialrows),max_probability_error_vs_archive=max_saved,max_feature_error=max(max_features.values()),max_internal_errors=max_details,checks=checks,source_files_unchanged=True,source_count=len(sources),meaning='Forward-equivalent weight-transferred implementation; not a new training result or evidence of independent prior discovery.')
    write(args.output/'summary.json',summary);write(args.output/'source_manifest.json',sources)
    write(args.output/'filter_interfaces.json',{str(m):[dict(row=j,original_group=k,original_index=list(ix)) for j,(k,ix) in enumerate(slots(m))] for m in (0,1)})
    csvwrite(args.output/'fold_results.csv',rows);csvwrite(args.output/'trial_predictions.csv',trialrows)
    if participant:csvwrite(args.output/'participant_accuracy.csv',participant)
    table='<table><tr><th>受试者</th><th>原准确率</th><th>新副本准确率</th></tr>'+''.join(f"<tr><td>{r['participant']}</td><td>{r['original_accuracy_pct']:.2f}%</td><td>{r['new_accuracy_pct']:.2f}%</td></tr>" for r in participant)+'</table>'
    doc=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>可学习空间滤波副本：前向复现</title><style>body{{font:16px/1.65 system-ui;max-width:1000px;margin:36px auto;padding:0 24px;color:#243342}}table{{border-collapse:collapse;width:100%}}th,td{{padding:8px;border-bottom:1px solid #ddd;text-align:left}}pre{{white-space:pre-wrap}}</style><h1>无正交约束的可学习空间滤波副本</h1><p>验证状态：{summary['status']}。共{len(rows)}个检查点、{len(trialrows)}个留出预测，分类变化{summary['changed_predictions']}个。</p><p>原准确率{summary['original_accuracy_pct']:.2f}%，新副本{summary['new_accuracy_pct']:.2f}%。概率与原存档的最大绝对误差{max_saved:.3g}。</p><h2>结构变化</h2><p>固定投影缓冲区替换为 EEG、MEG 各一层 Linear(64,24,bias=False)，新增3072个可训练空间参数。前向没有正交化或行归一化。频带、窗内对数方差、角色接口和下游模型计算保留。</p><h2>复现性质</h2><p>本次直接迁移原投影的有效权重及原模型其他参数，只做前向推理，没有训练或选参。结果证明这种普通线性空间滤波结构能表示原模型；不证明已经从数据独立学到这些方向，也不消除初始化携带的原先验。</p><h2>逐受试者结果</h2>{table}<h2>验证</h2><p>检查全部角色特征、分支表示、时间/分支/混合权重及概率；保存后重新加载全部检查点；空间权重梯度有限且非零；放大一个滤波器确实放大其线性输出，证实不存在隐藏归一化。原输入文件散列前后相同。</p><pre>{html.escape(json.dumps(summary,indent=2))}</pre><h2>使用</h2><p>runtime目录包含独立推理代码。各subXX/fold_Y/model.pt包含对应原模型的缩放参数和转换权重。只将各模型evaluation_indices中的预测用于留出结果。</p></html>'''
    (args.output/'analysis_report.html').write_text(doc,encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='max_internal_errors'}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'local_runs/learnable_spatial_copy_20261205');p.add_argument('--subjects',nargs='+',type=int,default=list(range(1,13)));p.add_argument('--folds',nargs='+',type=int,default=list(range(5)));args=p.parse_args()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(1):main(args)
