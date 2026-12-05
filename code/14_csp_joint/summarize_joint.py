"""Audit all choices and saved outer models before releasing participant results."""
import argparse,csv,html,itertools,json
from collections import Counter
from pathlib import Path
import numpy as np,torch
from threadpoolctl import threadpool_limits
from run_joint import ROOT,prior,JointFusion,prepare,join,prediction,energy_features,CONFIGS,MIX,JOINT,fingerprint

METHODS=('static','joint','anchor','structured')

def csvwrite(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def main(args):
    output=args.output;output.mkdir(parents=True,exist_ok=True)
    lock=json.loads((args.source/'selection_lock.json').read_text())
    assert len(lock)==60
    for p,digest in lock.items():assert prior.digest(args.source/p)==digest
    assert all((args.source/f'sub{s:02d}'/f'fold_{f}'/'predictions.npz').exists() for s in range(1,13) for f in range(5))
    participant=[];trials=[];choices=[];inner_diagnostics=[];max_error=0.;replayed=0
    for s in range(1,13):
        folder=args.source/f'sub{s:02d}'
        recorded=json.loads((folder/'fingerprint.json').read_text())
        assert recorded['code']==fingerprint()
        assert recorded['data']==prior.digest(ROOT/'data'/f'sub{s:02d}'/'paired_mi.npz')
        with np.load(ROOT/'data'/f'sub{s:02d}'/'paired_mi.npz') as z:
            y=z['y'].copy();block=z['block'].copy()
            covariance,cross,raw=prepare((z['eeg'],z['meg'])) if args.replay else (None,None,None)
        probabilities={m:np.full((150,3),np.nan) for m in METHODS};seen=np.zeros(150,int)
        for outer in range(5):
            path=folder/f'fold_{outer}';selection=json.loads((path/'selection.json').read_text())
            tr=np.flatnonzero(block!=outer);test=np.flatnonzero(block==outer)
            np.testing.assert_array_equal(selection['train_indices'],tr);np.testing.assert_array_equal(selection['test_indices'],test)
            base=selection['base'];jc=selection['joint'];vb=[f for f in range(5) if f!=outer]
            def load_checked(p,validation):
                b=torch.load(p,weights_only=False,map_location='cpu')
                wanted=np.flatnonzero((block!=outer)&(block!=validation))
                np.testing.assert_array_equal(b['train_indices'],wanted)
                np.testing.assert_array_equal(b['bank'].train_indices,wanted)
                np.testing.assert_array_equal(b['validation_indices'],np.flatnonzero(block==validation))
                return b
            records=[]
            for ci in range(4):
                bundles=[load_checked(path/'inner'/f'base{ci}_{v}.pt',v) for v in vb]
                for e in (30,60,120):
                    ps=join(bundles,tr,e,'ps');pa=join(bundles,tr,e,'pa')
                    for mix in MIX:records.append((*prior.score(mix*ps+(1-mix)*pa,y[tr]),ci,e,mix))
            np.testing.assert_allclose(records,selection['static_candidates'],atol=1e-12)
            best=min(records);assert list(best[2:])==[base['config_index'],base['epoch'],base['mix']]
            records=[]
            for ji in range(4):
                bundles=[load_checked(path/'inner'/f'joint{ji}_{v}.pt',v) for v in vb]
                for e in (0,15,30):
                    p=join(bundles,tr,e,'p');records.append((*prior.score(p,y[tr]),e,ji))
            np.testing.assert_allclose(records,selection['joint_candidates'],atol=1e-12)
            best=min(records);assert list(best[2:])==[jc['epoch'],jc['config_index']]
            with np.load(path/'inner_base.npz') as z:
                ca=z['pa'].argmax(1)==z['y'];cs=z['ps'].argmax(1)==z['y']
                inner_diagnostics.append(dict(participant=s,fold=outer,stage='static',anchor_accuracy=100*ca.mean(),structured_accuracy=100*cs.mean(),either_correct=100*(ca|cs).mean(),disagreement_correctness=100*(ca^cs).mean()))
            with np.load(path/'inner'/f"joint{jc['config_index']}_epoch{jc['epoch']}_oof.npz") as z:
                ca=z['pa'].argmax(1)==z['y'];cs=z['ps'].argmax(1)==z['y']
                inner_diagnostics.append(dict(participant=s,fold=outer,stage='joint',anchor_accuracy=100*ca.mean(),structured_accuracy=100*cs.mean(),either_correct=100*(ca|cs).mean(),disagreement_correctness=100*(ca^cs).mean()))
            choices.append(dict(participant=s,fold=outer,pairs=selection['statistics']['pairs'],shrinkage=selection['statistics']['alpha'],static_epochs=base['epoch'],static_mixture=base['mix'],joint_epochs=jc['epoch'],projection_lr_ratio=jc['ratio'],lambda_inputs=jc['inputs']))
            with np.load(path/'predictions.npz') as z:out={k:z[k] for k in z.files}
            np.testing.assert_array_equal(out['indices'],test);np.testing.assert_array_equal(out['y'],y[test]);seen[test]+=1
            for m in METHODS:
                assert np.isfinite(out[m]).all() and (out[m]>=0).all()
                np.testing.assert_allclose(out[m].sum(1),1,atol=1e-6);probabilities[m][test]=out[m]
            np.testing.assert_allclose(out['joint'],out['lam'][:,None]*out['structured']+(1-out['lam'][:,None])*out['anchor'],atol=1e-7)
            if args.replay:
                warm=torch.load(path/'outer_base.pt',weights_only=False,map_location='cpu')
                fitted=torch.load(path/'outer_joint.pt',weights_only=False,map_location='cpu')
                for bundle in (warm,fitted):
                    np.testing.assert_array_equal(bundle['train_indices'],tr);np.testing.assert_array_equal(bundle['bank'].train_indices,tr)
                    np.testing.assert_array_equal(bundle['validation_indices'],test)
                cov,a,b=warm['bank'].transform(covariance)
                old=prior.restore(warm,base['epoch']);r=prior.evaluate(old,a,b,cov,test)
                static=base['mix']*r['ps']+(1-base['mix'])*r['pa']
                model=JointFusion(fitted['bank'],warm['states'][base['epoch']],base['mix'],jc['inputs'])
                model.load_state_dict(fitted['states'][jc['epoch']])
                energy,mean,std=energy_features(cov,tr)
                torch.testing.assert_close(mean,fitted['energy_mean']);torch.testing.assert_close(std,fitted['energy_std'])
                q=prediction(model,a,b,cov,energy,test)
                for key,value in (('static',static),('joint',q['p']),('anchor',q['pa']),('structured',q['ps'])):
                    max_error=max(max_error,float(np.max(np.abs(out[key]-value))))
                    np.testing.assert_allclose(out[key],value,atol=1e-7)
                np.testing.assert_array_equal(q['pa'],r['pa']);replayed+=2
            for i,ix in enumerate(test):
                trials.append(dict(participant=f'P{s:02d}',trial=int(ix),block=outer,label=int(y[ix]),lambda_value=float(out['lam'][i]),**{m+'_prediction':int(out[m][i].argmax()) for m in METHODS}))
        assert (seen==1).all()
        for m in METHODS:participant.append(dict(participant=f'P{s:02d}',method=m,accuracy_pct=float(100*np.mean(probabilities[m].argmax(1)==y))))
        print(f'Audited P{s:02d}',flush=True)
    rng=np.random.default_rng(20261206);boot=rng.integers(0,12,(10000,12))
    vectors={m:np.array([r['accuracy_pct'] for r in participant if r['method']==m]) for m in METHODS}
    summaries=[]
    for m,v in vectors.items():
        lo,hi=np.quantile(v[boot].mean(1),[.025,.975]);summaries.append(dict(method=m,mean_accuracy_pct=float(v.mean()),ci_low=float(lo),ci_high=float(hi)))
    d=vectors['joint']-vectors['static'];lo,hi=np.quantile(d[boot].mean(1),[.025,.975])
    signs=np.array(list(itertools.product((-1,1),repeat=12)));p=float(np.mean(np.abs((signs*d).mean(1))>=abs(d.mean())-1e-12))
    comparison=dict(contrast='joint minus static',mean_pp=float(d.mean()),ci_low=float(lo),ci_high=float(hi),exact_p=p,bootstrap_unit='participant',bootstrap_n=10000)
    counts={k:dict(Counter(str(r[k]) for r in choices)) for k in ('pairs','shrinkage','static_epochs','static_mixture','joint_epochs','projection_lr_ratio','lambda_inputs')}
    audit=dict(status='PASS',outer_folds=60,all_selection_scores_recomputed=True,selected_hyperparameters_match=True,all_prediction_coverage_once=True,outer_models_replayed=replayed,max_replay_error=max_error,independent_frozen_anchor_verified=args.replay)
    for name,rows in (('summary',summaries),('participant_accuracy',participant),('trial_predictions',trials),('selected_configurations',choices),('inner_complementarity',inner_diagnostics)):
        csvwrite(output/(name+'.csv'),rows)
    prior.write(output/'paired_comparison.json',comparison);prior.write(output/'selection_counts.json',counts);prior.write(output/'audit.json',audit)
    table=lambda rows:'<table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in rows[0])+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(f'{v:.3f}' if isinstance(v,float) else str(v))+'</td>' for v in row.values())+'</tr>' for row in rows)+'</table>'
    route=ROOT/'local_runs/route_counterfactuals_recheck_20261205/summary.json'
    archived=json.loads(route.read_text());names=('CAMBER','Saved Anchor','Post hoc structured','FBCSP fusion','EEGNet broad: feature fusion')
    strata=[dict(group=r['stratum'],method=r['method'],n=r['n'],accuracy=r['pooled_accuracy_pct']) for r in archived['stratified_accuracy'] if r['stratum']!='all' and r['method'] in names]
    doc=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>CSP 联合训练独立实验</title><style>body{{font:16px/1.65 system-ui;max-width:1100px;margin:36px auto;padding:0 24px;color:#243342}}table{{border-collapse:collapse;width:100%;margin:20px 0;font-size:14px}}td,th{{border-bottom:1px solid #ddd;text-align:left;padding:8px}}th{{background:#edf2f6}}pre{{white-space:pre-wrap}}</style>
    <h1>CSP 联合训练与存档路由诊断</h1><p>独立实验；论文、原模型和原预测未修改。12名受试者，5个外层留出块，4个内层留出块。</p>
    <h2>1. 存档路由诊断</h2>{table(strata)}<p>原模型准确率76.39%，反转混合系数后33.67%；同一受试者、同一外层模型内打乱10,000次的平均准确率为{archived['shuffle'][0]['mean_accuracy_pct']:.2f}%。说明保存路径的试次匹配有用，不证明最优门控或生理因果关系。低λ组其他模型也较准确，未测量信噪比。</p>
    <h2>2. 新实验结果</h2>{table(summaries)}{table([comparison])}<p>static为内层按融合表现选择CSP配置、训练轮数及固定混合的基线。joint在此基础上联合更新结构投影、编码器、分类头与门控，保留零更新候选。anchor和structured是所选联合模型的组件评估，不是独立选优的完整基线。</p><p>联合模型相比本轮静态基线的平均变化为{d.mean():+.2f}个百分点，配对95%区间[{lo:.2f}, {hi:.2f}]，精确检验p={p:.4f}。存档原模型为76.39%；此前稳健性重训参考约76.61%，两者不是同一套存档预测，不能混用。</p>
    <h2>3. 已锁定的训练协议</h2><p>无CCA、无原Walsh坐标或原模型路由信息输入。Anchor预训练40轮，独立CSP路径冻结；结构预训练候选30/60/120轮。联合训练0/15/30轮，主干学习率0.0003，投影比例0.05/0.1，偏离惩罚0.1，结构辅助交叉熵0.2。线性混合门控使用两条路径的熵、间隔、分歧，可选两模态能量摘要。所有选择限于内层，60折配置全部锁定后才运行外层预测。</p>
    <h2>4. 配置选择</h2><pre>{html.escape(json.dumps(counts,indent=2))}</pre>
    <h2>5. 解释范围</h2><p>此前已反复分析该数据集，因此本轮仍属于探索性开发评估，不能声称是未被研究过的独立确认集。未达到或达到76%都不能单独证明固定坐标作用的全部来源。投影、网络和门控同时变化，本实验检验整体联合策略，不单独归因于某个组件。</p><p>inner_complementarity.csv仅汇总内层预测；各折训练集重叠，不能把这些行当独立受试者。either_correct是知道标签后硬选择两条路径的乐观参考，不是概率混合的严格上限。</p>
    <h2>6. 审核</h2><pre>{html.escape(json.dumps(audit,indent=2))}</pre><p>所有配置选择已从保存的内层预测复算。区间以12名受试者重采样10,000次；仅一个预先指定的联合模型减静态模型配对检验。</p></html>'''
    (output/'analysis_report.html').write_text(doc,encoding='utf-8');print(json.dumps(dict(summary=summaries,comparison=comparison,audit=audit)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=ROOT/'local_runs/csp_joint_20261205');p.add_argument('--output',type=Path,default=ROOT/'local_runs/csp_joint_analysis_20261205');p.add_argument('--replay',action='store_true');args=p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):main(args)
