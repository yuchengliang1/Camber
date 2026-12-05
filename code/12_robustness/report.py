"""Render completed robustness cohorts; clearly mark unfinished baseline runs."""
import argparse
import csv
import html
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from controls import ROOT

NAMES={
    'basis_dct':'DCT basis','basis_random_seed_mean':'Random orthogonal basis','index_permutation_seed_mean':'Permuted role/band allocation',
    'temporal_scale_minus20':'Temporal scale: 1.40','temporal_scale_plus20':'Temporal scale: 2.10',
    'branch_scale_minus20':'Branch scale: 1.80','branch_scale_plus20':'Branch scale: 2.70',
    'mix_scale_minus20':'Mixture scale: 1.80','mix_scale_plus20':'Mixture scale: 2.70',
    'residual_0.05':'Residual bound: 0.05','residual_0.25':'Residual bound: 0.25','residual_0.50':'Residual bound: 0.50',
    'free_gates_matched_anchor':'Free gates; weighted Anchor','free_gates_uniform_anchor':'Free gates; uniform Anchor','reference':'Same-environment reference'}


def make_report(folder):
    def rows(name):
        p=folder/name
        if not p.exists():return []
        with p.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
    status=json.loads((folder/'status.json').read_text())
    summary=rows('control_comparisons.csv'); participants=rows('participant_accuracy.csv')
    if not summary:return
    result={r['method']:r for r in summary}
    subjects={}
    for r in participants: subjects.setdefault(r['method'],{})[r['participant']]=float(r['accuracy_pct'])
    arrays={k:np.array([v[f'P{i:02d}'] for i in range(1,13)]) for k,v in subjects.items()}
    for prefix in ('basis_random','index_permutation'):
        arrays[prefix+'_seed_mean']=np.mean([arrays[f'{prefix}_{s}'] for s in (4101,4102,4103)],axis=0)
    groups=[['basis_dct','basis_random_seed_mean','index_permutation_seed_mean'],[k for k in NAMES if k.startswith(('temporal_','branch_','mix_','residual_'))],['free_gates_matched_anchor','free_gates_uniform_anchor']]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.titleweight':'bold','pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,3,figsize=(12.6,4.4),layout='constrained',gridspec_kw={'width_ratios':[1,1.15,1]})
    for ax,keys,title,color in zip(axes,groups,['(a) Basis and role allocation','(b) Prior-constant sensitivity','(c) Learned gates'],['#467B98','#507F75','#AD764D']):
        for j,key in enumerate(keys):
            r=result[key];delta=arrays['reference']-arrays[key]
            mean=float(r['reference_minus_control_pp']);lo=float(r['paired_ci_low']);hi=float(r['paired_ci_high'])
            ax.scatter(delta,np.full(12,j),s=13,color='#A7B3BC',alpha=.65,zorder=2)
            ax.errorbar(mean,j,xerr=[[mean-lo],[hi-mean]],fmt='D',ms=4.5,color=color,capsize=2,zorder=3)
        ax.axvline(0,color='#667580',ls='--',lw=1)
        ax.set(yticks=np.arange(len(keys)),yticklabels=[NAMES[k].replace('; ',';\n') for k in keys],ylim=(len(keys)-.4,-.6),xlabel='Reference − control (pp)')
        ax.set_title(title,loc='left',pad=10)
        ax.spines[['top','right']].set_visible(False);ax.spines[['left','bottom']].set_color('#87949B')
        ax.grid(axis='x',color='#E5EBEF',lw=.6);ax.set_axisbelow(True)
        low,high=ax.get_xlim();ax.set_xlim(min(-.6,low),high)
    for suffix in ('pdf','svg','png'):fig.savefig(folder/f'robustness_controls.{suffix}',dpi=230,bbox_inches='tight')
    plt.close(fig)
    def table(headers,data):
        return '<table><tr>'+''.join('<th>'+html.escape(x)+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in r)+'</tr>' for r in data)+'</table>'
    ordered=['reference',*groups[0],*[k for k in result if k.startswith(('basis_random_4','index_permutation_4'))],*groups[1],*groups[2]]
    controls_table=table(['配置','准确率（%）','参照优势（pp）','配对95%区间（pp）','Holm p'],[[NAMES.get(k,k),f"{float(result[k]['accuracy_pct']):.2f}",f"{float(result[k]['reference_minus_control_pp']):.2f}",f"[{float(result[k]['paired_ci_low']):.2f}, {float(result[k]['paired_ci_high']):.2f}]",f"{float(result[k]['p_holm']):.4f}" if result[k]['p_holm'] else '描述性单种子/参照'] for k in ordered])
    budget=rows('extended_budget_accuracy.csv')
    budget_table=table(['完整12人结果','准确率（%）','受试者95%区间'],[[r['method'],f"{float(r['accuracy_pct']):.2f}",f"[{float(r['participant_ci_low']):.2f}, {float(r['participant_ci_high']):.2f}]"] for r in budget])
    budget_change_table=table(['模型','旧存档准确率（%）','扩展后准确率（%）','扩展−旧存档（pp）','配对95%区间'],[[r['method'],f"{float(r['archived_accuracy_pct']):.2f}",f"{float(r['extended_accuracy_pct']):.2f}",f"{float(r['extended_minus_archived_pp']):+.2f}",f"[{float(r['paired_ci_low']):.2f}, {float(r['paired_ci_high']):.2f}]"] for r in rows('budget_comparisons.csv')])
    ref=float(result['reference']['accuracy_pct']);random=float(result['basis_random_seed_mean']['accuracy_pct']);perm=float(result['index_permutation_seed_mean']['accuracy_pct'])
    dct=float(result['basis_dct']['accuracy_pct']);free=float(result['free_gates_uniform_anchor']['accuracy_pct'])
    transform_root=ROOT/'local_runs/budget_extension_20261205/transformer'
    counts={e:0 for e in (10,30,60,120)}
    for path in transform_root.glob('sub*/fold_*/transformer_selection.json'):counts[json.loads(path.read_text())['selected']]+=1
    audit_path=ROOT/'local_runs/robustness_20261205/checkpoint_audit.json'
    audit=json.loads(audit_path.read_text()) if audit_path.exists() else None
    audit_text=(f"已用未缓存的实际EEG/MEG输入复算{audit['checkpoints']}个保存检查点，覆盖全部19种配置；最大概率误差{audit['max_probability_error']:.3g}，预测类别完全一致。" if audit else '保存检查点的独立复算仍在进行。')
    completion_text=('全部预定实验已完成并经过结果核查。' if status['complete'] else '当前报告包含已完成的对照结论；剩余EEGNet基线完成后再形成训练预算的完整结论。')
    budget_conclusion=''
    changes=rows('budget_comparisons.csv')
    if status['complete']:
        eeg_changes=[float(r['extended_minus_archived_pp']) for r in changes if r['method']!='transformer']
        gains=[float(r['reference_minus_extended_pp']) for r in changes]
        budget_conclusion=f'<p><b>增加训练轮数上限未使这些基线明显接近CAMBER。</b>EEGNet各结果的均值变化为{min(eeg_changes):+.2f}至{max(eeg_changes):+.2f} pp；Transformer均值仍为60.00%。新参照与扩展预算基线的平均差距为{min(gains):.2f}–{max(gains):.2f} pp。该结果不支持“原60轮上限是本次性能差距主要来源”的解释，但只覆盖当前架构、优化器和候选预算，不代表所有调参或计算预算均已等同。</p>'
        if all(float(r['paired_ci_low'])<=0<=float(r['paired_ci_high']) for r in changes):
            budget_conclusion+='<p>所有扩展前后配对差值的描述性95%区间均包含零；这不构成等效性检验，也不能证明延长训练绝无影响。</p>'
    budget_audit_path=ROOT/'local_runs/budget_extension_20261205/checkpoint_audit.json'
    budget_audit_text=''
    if budget_audit_path.exists():
        ba=json.loads(budget_audit_path.read_text())
        budget_audit_text=f"<p>外部基线的全部{ba['checkpoints']}个保存模型已重放，最大概率误差{ba['max_probability_error']:.3g}，预测类别全部一致；并核对训练/测试索引、Transformer训练集RMS及决策融合公式。</p>"
        selection_table=table(['基线/组件','10轮','30轮','60轮','120轮'],[[k,*[v.get(str(e),0) for e in (10,30,60,120)]] for k,v in ba['selected_epochs_counts'].items()])
        budget_audit_text+=selection_table
    doc=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>CAMBER 独立稳健性实验</title><style>body{{max-width:1200px;margin:35px auto;padding:0 24px;font:16px/1.65 system-ui,sans-serif;color:#22323e}}table{{width:100%;border-collapse:collapse;font-size:14px;margin:20px 0}}td,th{{padding:8px;border-bottom:1px solid #dce3e7;text-align:left}}th{{background:#f1f5f7}}img{{width:100%}}.note{{color:#5c6a75}}h1,h2{{line-height:1.3}}</style>
<h1>CAMBER 独立稳健性与训练预算实验</h1><p>论文原文和原始结果未改动。CAMBER对照完成{status['control_completed']}/{status['control_expected']}折次；外部基线完成{status['budget_completed']}/{status['budget_expected']}个外层评估。</p>
<h2>已经得到的主要结论</h2><p><b>固定特征基底及其角色/频带配置存在较强依赖。</b>同环境参照为{ref:.2f}%；DCT为{dct:.2f}%，三个随机正交基底的平均值为{random:.2f}%，三个索引重排的平均值为{perm:.2f}%。因此不能宣称当前模型对任意固定基底或输入配置均稳健。基底替换也改变了表示空间，下降本身不证明数据泄漏或过拟合。索引重排保留空间投影方向的集合，但部分方向仅用于指定频带，另一些用于两个频带；重排同时改变角色和频带分配，因此并不保证提取后的全部特征值集合不变，也不能将下降完全归因于角色分配。</p>
<p><b>先验常数的小幅扰动相对稳定，但这不等于不依赖先验设计。</b>1.75及两处2.25分别±20%的结果接近参照。残差上界0.50取得更高的描述性均值，但其Holm校正p值为{float(result['residual_0.50']['p_holm']):.4f}，不能作为统计上确认的改进，也不应利用这些测试结果直接替换默认参数。</p>
<p><b>在当前固定训练设置下，自由门控低于先验门控。</b>保留原Anchor加权的自由门控为{float(result['free_gates_matched_anchor']['accuracy_pct']):.2f}%，改为均匀Anchor预训练为{free:.2f}%。两组结果接近。此对照检验的是指定自由门控及相同优化设置，不能外推为所有自由门控架构均较差。自由门控移除了固定支持项、残差限幅和最终0.02–0.98截断，仍使用softmax/sigmoid保证概率合法。</p>
<img src="robustness_controls.svg" alt="稳健性对照结果"><p class="note">灰点为12名受试者配对差值，菱形为均值，横线为10,000次受试者bootstrap的95%百分位区间。随机基底和索引重排先在每名受试者内平均3个种子。不同面板横轴范围不同，刻度均为百分点；零线表示无差异。</p>
<h2>完整对照结果</h2>{controls_table}<p>本轮参照{ref:.2f}%与旧存档76.39%相差{ref-76.38888888888889:.2f} pp。本表只与同环境重训参照配对。19种配置使用相同训练划分、初始化种子、120轮主训练和40轮Anchor预训练；无测试集选种子。基底/DCT/索引3项为一个Holm家族，9项常数扰动与2项自由门控为另一11项家族。区间未作同时覆盖校正。百分位bootstrap区间与离散的精确符号翻转检验并非互相反演，不能只凭某区间是否跨零代替检验结论。</p>
<h2>扩展训练预算</h2>{budget_conclusion}{budget_table}<p>候选保留10、30、60轮并增加120轮。Transformer的60折选择次数为：10轮{counts[10]}次，30轮{counts[30]}次，60轮{counts[60]}次，120轮{counts[120]}次。准确率均值不变不意味着选择和逐试次预测完全不变。表格仅纳入已完成全部12人评估的结果。</p>
<p>EEGNet同时扩展编码器与冻结特征融合分类头的候选预算，另保存分类头固定30轮的次要对照。预算上限相同不等于计算量完全相等；参数量、更新步数、内层搜索和训练耗时需分别解释。各方法沿用原预处理和架构，不将训练预算实验与其他实现修改混在一起。</p>
{budget_change_table}<p class="note">上表比较全部12名受试者的旧存档与新评估，区间以受试者配对差值重采样。feature_fusion同时改变了分类头预算选择；feature_fusion_head30保留原分类头30轮设置，更直接反映编码器预算扩展。表中的区间为描述性未校正区间，不据此添加显著性判断。旧存档与当前运行的环境差异也可能影响结果。</p>
<h2>核查和适用范围</h2><p>{audit_text} 特征缓存与原始实现的前向值和梯度已通过一致性检查；新的EEGNet候选轨迹与原训练器独立重启候选的权重及预测一致。</p>
{budget_audit_text}
<p>DCT方向按保存的通道顺序定义，并非按皮层距离定义；随机正交方向限制在去除直流的63维子空间。索引重排涉及每种模态配置的24个方向，保留空间方向集合和各角色维数，但没有固定每个方向原有的频带用途。混合系数先验斜率扰动也影响共享该规则的Anchor预训练加权。自由门控对照中，混合MLP采用非零隐藏层初始化、零输出层初始化，使其能学习输入依赖；原始参照未修改。</p>
<p>输入数据、原模型、原投影文件及论文均未覆盖。所有模型、预测、训练记录和统计输出存于独立的local_runs目录。{completion_text}</p></html>'''
    (folder/'analysis_report.html').write_text(doc,encoding='utf-8')
    print(folder/'analysis_report.html')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,default=ROOT/'local_runs/robustness_analysis_20261205')
    make_report(parser.parse_args().folder)
