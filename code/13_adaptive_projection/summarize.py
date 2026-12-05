"""Audit saved selections/predictions and report complete participant cohorts."""
import argparse
from collections import Counter
import csv
import html
import json
from pathlib import Path
import sys
import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from features import ROOT,prepare
from run import VARIANTS,EPOCHS,ADAPT_EPOCHS,STAT_CONFIGS,choose,score,restore,evaluate,digest
sys.path.insert(0,str(ROOT/'code/09_summary'))
from paired_statistics import exact_signflip,holm

NAMES={'csp_lda':'Matched CSP–LDA','csp_static':'CSP + static fusion','csp_cca_static':'CSP/CCA + static fusion','selected_static':'Inner-selected static reference','projection':'Trainable projection','features':'Role-specific feature weighting','gates':'Input-conditioned aggregation'}


def csv_write(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def load_records(path,epochs):
    with np.load(path) as z:
        return z['indices'],z['y'],{e:{k:z[f'{k}_{e}'] for k in ('ps','pa')} for e in epochs}


def main(root,output,replay):
    output.mkdir(parents=True,exist_ok=True)
    files=[root/f'sub{s:02d}'/f'fold_{f}'/'result.json' for s in range(1,13) for f in range(5)]
    done=sum(p.exists() for p in files)
    status=dict(completed_outer_folds=done,expected_outer_folds=60,complete=done==60)
    (output/'status.json').write_text(json.dumps(status,indent=2))
    if done<60:print(json.dumps(status));return
    values={k:[] for k in VARIANTS};rows=[];trial_rows=[];counts={};replay_errors=[];selected=[]
    for s in range(1,13):
        source=ROOT/'data'/f'sub{s:02d}'/'paired_mi.npz'
        with np.load(source) as z:data={k:z[k] for k in ('eeg','meg','y','block')}
        y,block=data['y'],data['block'];prob={k:np.full((150,3),np.nan) for k in VARIANTS};coverage=np.zeros(150,int)
        protocol=json.loads((root/f'sub{s:02d}'/'protocol.json').read_text())
        assert not protocol['smoke'] and protocol['data_sha256']==digest(source)
        for name,sha in protocol['code'].items():assert digest(Path(__file__).with_name(name))==sha
        if replay:covariance,_,_=prepare([data['eeg'],data['meg']])
        for f in range(5):
            folder=root/f'sub{s:02d}'/f'fold_{f}';train=np.flatnonzero(block!=f);test=np.flatnonzero(block==f)
            st=json.loads((folder/'statistical_selection.json').read_text());se=json.loads((folder/'selection.json').read_text())
            candidates=[]
            for ci in range(len(STAT_CONFIGS)):
                with np.load(folder/'statistics'/f'config{ci}_inner.npz') as z:
                    np.testing.assert_array_equal(z['indices'],train);np.testing.assert_array_equal(z['y'],y[train])
                    candidates.append((*score(z['probability'],y[train]),ci))
                for vb in range(5):
                    if vb==f:continue
                    bank=joblib.load(folder/'statistics'/f'config{ci}_validation{vb}.joblib')
                    np.testing.assert_array_equal(bank.train_indices,np.flatnonzero((block!=f)&(block!=vb)))
            assert min(candidates)[2]==st['selected_index'] and STAT_CONFIGS[st['selected_index']]==st['selected']
            for family in (0,1):
                ix,labels,r=load_records(folder/f'family{family}_inner.npz',EPOCHS)
                np.testing.assert_array_equal(ix,train);np.testing.assert_array_equal(labels,y[train])
                expected=choose(r,labels,EPOCHS)
                assert expected==se['static'][str(family)]
            family=min((0,1),key=lambda a:(-se['static'][str(a)]['correct'],se['static'][str(a)]['cross_entropy'],a))
            assert family==se['selected_family']
            counts.setdefault('base_family',Counter())[str(family)]+=1
            for mode in ('projection','features','gates'):
                ix,labels,r=load_records(folder/f'{mode}_inner.npz',ADAPT_EPOCHS)
                np.testing.assert_array_equal(ix,train);np.testing.assert_array_equal(labels,y[train])
                assert choose(r,labels,ADAPT_EPOCHS)==se['adapters'][mode]
                counts.setdefault(mode+'_epochs',Counter())[str(se['adapters'][mode]['epoch'])]+=1
            for vb in range(5):
                if vb==f:continue
                expected_train=np.flatnonzero((block!=f)&(block!=vb));expected_validation=np.flatnonzero(block==vb)
                for label in ('family0_static','family1_static','projection','features','gates'):
                    bundle=torch.load(folder/'inner'/f'validation{vb}_{label}.pt',map_location='cpu',weights_only=False)
                    np.testing.assert_array_equal(bundle['train_indices'],expected_train)
                    np.testing.assert_array_equal(bundle['validation_indices'],expected_validation)
                    np.testing.assert_array_equal(bundle['bank'].train_indices,expected_train)
            counts.setdefault('CSP_parameters',Counter())[json.dumps(st['selected'],sort_keys=True)]+=1
            for k,c in [('csp_static',se['static']['0']),('csp_cca_static',se['static']['1']),*se['adapters'].items()]:
                counts.setdefault(k+'_mix',Counter())[str(c['mix'])]+=1
                selected.append(dict(participant=f'P{s:02d}',fold=f,variant=k,epoch=c['epoch'],structured_mix=c['mix'],base_family=family))
            with np.load(folder/'predictions.npz') as z:
                np.testing.assert_array_equal(z['indices'],test);np.testing.assert_array_equal(z['y'],y[test]);coverage[test]+=1
                for k in VARIANTS:
                    p=z[k];assert p.shape==(30,3) and np.isfinite(p).all() and p.min()>=0
                    np.testing.assert_allclose(p.sum(1),1,atol=1e-5);prob[k][test]=p
                np.testing.assert_array_equal(z['selected_static'],z['csp_cca_static' if family else 'csp_static'])
            if replay:
                bank=joblib.load(folder/'outer_bank.joblib');np.testing.assert_array_equal(bank.train_indices,train)
                cov,a,b=bank.transform(covariance)
                lda=joblib.load(folder/'lda.joblib');actual=lda.predict_proba(a.mean(2).flatten(1).numpy()[test])
                np.testing.assert_allclose(actual,prob['csp_lda'][test],atol=1e-7)
                models=[('csp_static','outer_family0_static.pt',se['static']['0']),('csp_cca_static','outer_family1_static.pt',se['static']['1'])]+[(k,f'outer_{k}.pt',se['adapters'][k]) for k in ('projection','features','gates')]
                anchor_predictions=[]
                for name,file,choice in models:
                    bundle=torch.load(folder/file,map_location='cpu',weights_only=False)
                    np.testing.assert_array_equal(bundle['train_indices'],train);np.testing.assert_array_equal(bundle['validation_indices'],test)
                    model=restore(bundle,choice['epoch']);r=evaluate(model,a,b,cov,test)
                    p=choice['mix']*r['ps']+(1-choice['mix'])*r['pa']
                    np.testing.assert_allclose(p,prob[name][test],atol=2e-6,rtol=2e-5)
                    np.testing.assert_array_equal(p.argmax(1),prob[name][test].argmax(1))
                    replay_errors.append(float(np.max(np.abs(p-prob[name][test]))));anchor_predictions.append(r['pa'])
                for p in anchor_predictions[1:]:np.testing.assert_array_equal(p,anchor_predictions[0])
        assert (coverage==1).all()
        for name,p in prob.items():
            acc=float(100*np.mean(p.argmax(1)==y));values[name].append(acc)
            rows.append(dict(participant=f'P{s:02d}',method=name,accuracy_pct=acc))
            for i in range(150):trial_rows.append(dict(participant=f'P{s:02d}',trial_index0=i,block=int(block[i]),method=name,label=int(y[i]),prediction=int(p[i].argmax()),p0=float(p[i,0]),p1=float(p[i,1]),p2=float(p[i,2])))
        print(f'P{s:02d}: splits, selections and predictions verified',flush=True)
    values={k:np.array(v) for k,v in values.items()};boot=np.random.default_rng(20261205).integers(0,12,(10000,12))
    summary=[]
    for k,v in values.items():
        low,high=np.quantile(v[boot].mean(1),[.025,.975]);summary.append(dict(method=k,accuracy_pct=float(v.mean()),ci_low=float(low),ci_high=float(high)))
    contrasts=[]
    for name,left,right in [('fusion_over_LDA','csp_static','csp_lda'),('CCA_augmentation','csp_cca_static','csp_static'),('projection','projection','selected_static'),('features','features','selected_static'),('gates','gates','selected_static')]:
        d=values[left]-values[right];lo,hi=np.quantile(d[boot].mean(1),[.025,.975])
        contrasts.append(dict(contrast=name,method=left,reference=right,gain_pp=float(d.mean()),ci_low=float(lo),ci_high=float(hi),p_exact=exact_signflip(d)))
    for row,p in zip(contrasts,holm([r['p_exact'] for r in contrasts])):row['p_holm']=p
    csv_write(output/'participant_accuracy.csv',rows);csv_write(output/'trial_predictions.csv',trial_rows);csv_write(output/'summary.csv',summary);csv_write(output/'paired_comparisons.csv',contrasts);csv_write(output/'selected_configurations.csv',selected)
    (output/'selection_counts.json').write_text(json.dumps(counts,indent=2))
    audit=dict(status='PASS',outer_folds=60,participants=12,all_saved_selections_recomputed=True,outer_models_replayed=len(replay_errors),max_probability_error=max(replay_errors) if replay_errors else None,matched_anchor_predictions_verified=replay)
    (output/'audit.json').write_text(json.dumps(audit,indent=2))
    render(output,summary,contrasts,counts,audit)


def render(output,summary,contrasts,counts,audit):
    def table(headers,rows):return '<table><tr>'+''.join('<th>'+html.escape(h)+'</th>' for h in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</table>'
    t1=table(['模型','12人平均准确率','受试者95%区间'],[[NAMES[r['method']],f"{r['accuracy_pct']:.2f}%",f"[{r['ci_low']:.2f}, {r['ci_high']:.2f}]%"] for r in summary])
    t2=table(['比较','均值差（pp）','配对95%区间','Holm p'],[[r['contrast'],f"{r['gain_pp']:+.2f}",f"[{r['ci_low']:.2f}, {r['ci_high']:.2f}]",f"{r['p_holm']:.4f}"] for r in contrasts])
    t3=table(['内层选择项目','各取值的折数'],[[k,json.dumps(v,ensure_ascii=False)] for k,v in counts.items()])
    low=min(r['accuracy_pct'] for r in summary);high=max(r['accuracy_pct'] for r in summary)
    significant=[r for r in contrasts if r['p_holm']<.05]
    conclusion=f'本组预定版本的平均准确率为{low:.2f}%–{high:.2f}%，尚未达到旧固定投影模型约76%的表现。'
    if not significant:conclusion+='五项预定增量比较均未达到Holm校正后的0.05阈值，当前没有证据确认CCA增补或三个轻量适配模块带来稳定提升。'
    conclusion+='这些结果仅适用于当前候选特征池、优化设置及固定主干适配，不是对全部数据驱动投影或全网络联合训练的否定。'
    doc=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>折内统计投影实验</title><style>body{{max-width:1100px;margin:36px auto;padding:0 24px;font:16px/1.65 system-ui;color:#263440}}h1,h2{{line-height:1.3}}table{{width:100%;border-collapse:collapse;margin:18px 0}}th,td{{padding:9px;border-bottom:1px solid #dbe3e8;text-align:left}}th{{background:#f0f4f6}}.note{{color:#5d6b75}}</style>
<h1>折内 CSP/CCA 与独立适配模块：完整实验结果</h1><p>12名受试者、每人5个外层留块，全部60折完成。原论文、原投影字典和原结果均未覆盖。本实验不读取旧Walsh–Hadamard系数或旧CAMBER权重。</p>
<p><b>本轮结果：</b>{conclusion}</p>
<h2>准确率</h2>{t1}<p>全部结果以受试者为统计单位，每人汇总150个留出预测。区间使用10,000次受试者bootstrap百分位法；不是折次或试次层面的置信区间。</p>
<h2>预定增量比较</h2>{t2}<p>差值为表中改进项减去其参照，正值表示准确率提高。五项比较作为一个Holm家族；区间未作同时覆盖校正。CSP+CCA同时增加了交互分支输入维数，因此该项是特征增补比较，不是参数量匹配的机制消融。</p>
<h2>如何理解这些版本</h2><p>Matched CSP–LDA与神经模型使用相同的折内CSP候选特征池，LDA使用窗口平均特征。静态融合使用四个表示分支、均匀时间/专家权重、学习的全局分支权重，以及内层选定的固定Anchor混合系数。CSP与CSP+CCA的共有模块初始化一致，Anchor初始化和预训练相同。</p>
<p>三个适配版本分别从内层选定的静态模型开始，冻结已有编码器、分类头和Anchor：projection只学习结构路径的投影残差；features只学习允许跨分支共享的Sparsemax特征权重；gates只学习专家、时间和分支的轻量条件权重。最终Anchor混合系数仍是内层选定的常数。这是保守的独立增量实验，不是所有参数联合微调或Sinkhorn置换。</p>
<p>适配训练时长包含0轮。若选择0轮，表示内层验证未支持继续适配，不把它解释为该模块已经学出了有效变化。若混合系数为0，最终预测完全来自Anchor，不能把准确率归功于结构路径适配。</p>
<h2>选择记录</h2>{t3}<p>family 0为CSP，family 1为CSP+CCA。CSP的滤波器数与协方差收缩先由内层LDA确定，随后确定静态模型及适配超参数。这个顺序是预定的计算折中，并非穷尽搜索最优神经网络配置。</p>
<h2>核查</h2><p>全部内层选择已从保存预测重新计算；外层覆盖、标签与原试次索引均通过核对。重放{audit['outer_models_replayed']}个外层神经模型，最大概率误差为{audit['max_probability_error']}。共有Anchor预测一致性检查：{audit['matched_anchor_predictions_verified']}。</p>
<p class="note">固定基底模型76.61%的同环境参照来自另一实验，可作背景比较，但本模型同时改变了投影、分支输入及聚合规则，不能把二者差值全部归因于投影。先前未匹配共有层初始化的实现检查结果已单独标记排除，不用于选参或本报告。</p></html>'''
    (output/'analysis_report.html').write_text(doc,encoding='utf-8')
    print(output/'analysis_report.html')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT/'local_runs/adaptive_projection_20261205_final')
    parser.add_argument('--output',type=Path,default=ROOT/'local_runs/adaptive_projection_analysis_20261205')
    parser.add_argument('--replay',action='store_true')
    args=parser.parse_args();torch.set_num_threads(1)
    with threadpool_limits(limits=1):main(args.root,args.output,args.replay)
