"""Render existing per-fiber results and index every heldout subject. No inference."""
from pathlib import Path
import csv,gzip,json,sys,zipfile
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CODE=Path('/data05/learn2reg/tanjiaxue/fyp/heatmap_cross75_epoch55_v1_20261116_153353')
ROOT=Path('/data05/learn2reg/tanjiaxue/fyp/analysis/full_fusion_attribution_heldout23_epoch55_20261117')
CROSS=Path('/data05/learn2reg/tanjiaxue/fyp/analysis/CST_CC4_ALS_HC_heldout23_epoch55_20261117/all_tract_attention/subject_all_tract_attention.csv')
sys.path.insert(0,str(CODE))
from faithful_streamline_hotspots import pixel_coordinates
summary=json.loads((ROOT/'summary.json').read_text());assert summary['status']=='completed'
plan=summary['plan'];spec=json.loads((Path(plan['model_code'])/'manifest.json').read_text())
cross=list(csv.DictReader(CROSS.open()))
subject_ids=sorted(r['SUB_ID'] for r in csv.DictReader((Path(plan['checkpoint']).parent/'best_predictions.csv').open()))
index=['# 每个subject的完整归因与Cross-attention分布索引','',
       '固定82.61%的fold 0 / epoch55模型，全部23名该折留出受试者。这里每一行都是该人自己的统计，不是ALS/HC组平均。完整归因来自最终融合输出；Cross-attention是另一个单独模块的读取权重，两者分开呈现。', '',
       '每人新热图有三列：Commissural、Left、Right。颜色为像素内实际输入纤维的平均绝对存在权重导数（完整输出归因），每人三列共用色阶、显示在P99截断；不同人颜色范围不同。它不是脑部解剖切片。正负方向和原始纤维ID见逐纤维CSV，单像素可对应多条、多束纤维。', '',
       '| Subject | 真实类别 | P(ALS) | 个人平均单纤维敏感度前三束 | 热图 | 详细分布与文件 |',
       '|---|---|---:|---|---|---|']
added=[];records=[]
for sid in subject_ids:
    folder=ROOT/sid;s=json.loads((folder/'summary.json').read_text());label='ALS' if s['label'] else 'HC'
    local=s['tract_attribution'];top=sorted(local,key=lambda r:-r['mean_abs_per_fiber'])[:3]
    with gzip.open(folder/'all_fiber_attribution.csv.gz','rt') as f:raw=list(csv.DictReader(f))
    ids=np.array([int(r['original_fiber_id']) for r in raw]);score=np.array([float(r['full_presence_derivative_als']) for r in raw]);region=np.array([['Commissural','Left','Right'].index(r['region']) for r in raw])
    embedding=np.load(Path(plan['original_data_root'])/sid/'embed.npy',mmap_mode='r');xy=pixel_coordinates(embedding,ids,320);flat=(xy[:,0]*320+xy[:,1])*3+region
    count=np.bincount(flat,minlength=320*320*3).reshape(320,320,3)
    ref=nib.load(Path(spec['data_root'])/sid/'tractoembedding/da-full'/f'{sid}-density_CLR_sz320.nii.gz').get_fdata();assert np.array_equal(count,ref)
    total=np.bincount(flat,weights=np.abs(score),minlength=320*320*3).reshape(320,320,3);mean=np.divide(total,count,out=np.zeros_like(total),where=count>0);vmax=float(np.percentile(mean[count>0],99.)) or 1.
    fig,axes=plt.subplots(1,3,figsize=(13,4.5))
    for r,name in enumerate(['Commissural','Left','Right']):
        ax=axes[r];im=ax.imshow(np.ma.masked_where(count[:,:,r]==0,mean[:,:,r]),cmap='inferno',vmin=0,vmax=vmax);ax.set_title(name);ax.axis('off');fig.colorbar(im,ax=ax,fraction=.035,pad=.01)
    fig.suptitle(f'{sid} | true {label} | P(ALS)={s["baseline_p_als"]:.4f}\nFull fused output: mean absolute fiber-presence derivative per embedding pixel; shared color scale, display clipped at P99.',fontsize=11)
    fig.tight_layout();png=folder/'full_fusion_magnitude_hotspots.png';fig.savefig(png,dpi=160);plt.close(fig);added.append(png)
    text=[f'# {sid}：个人纤维分布','',f'真实类别：{label}；原始P(ALS)：{100*s["baseline_p_als"]:.2f}%；实际输入纤维数：{s["input_fibers"]}。固定fold 0 / epoch55，留出验证个体。', '',
          '## 完整融合归因热点','',f'![{sid}完整融合热点](full_fusion_magnitude_hotspots.png)', '',
          '颜色为像素内纤维平均绝对敏感度；方向需查看CSV。一个像素可以包含多条纤维。下表按该人每束的单纤维平均绝对敏感度排序，不是组平均、不是Cross-attention。','',
          '| 区域 | 个人区域内前三束 |','|---|---|']
    for reg in ['Commissural','Left','Right']:
        rr=sorted([r for r in local if r['region']==reg],key=lambda r:-r['mean_abs_per_fiber'])[:3]
        text.append('| '+reg+' | '+' → '.join(r['tract_name'] for r in rr)+' |')
    text+=['','## 个人Cross-attention热点对应的纤维束','',
           '下表单独统计该人该CLR区域最高10%的有纤维像素，保留全部热点；百分比是某束自身输入纤维被覆盖的比例，不是attention权重比例。','',
           '| 区域 | 覆盖率最高的前三束 |','|---|---|']
    for reg in ['Commissural','Left','Right']:
        rr=sorted([r for r in cross if r['subject']==sid and r['region']==reg],key=lambda r:-float(r['top10_tract_coverage']))[:3]
        text.append('| '+reg+' | '+'；'.join(r['tract_name']+f' ({100*float(r["top10_tract_coverage"]):.1f}%)' for r in rr)+' |')
    cr=[r for r in cross if r['subject']==sid]
    cp=folder/'cross_attention_tract_distribution.csv'
    with cp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(cr[0]));w.writeheader();w.writerows(cr)
    added.append(cp)
    text+=['','## 每根纤维、验证和Slicer文件','',
           '- [全部实际输入纤维分数：原始ID、tract名、完整/直接/Cross三个有符号导数](all_fiber_attribution.csv.gz)',
           '- [该人每束完整归因统计](all_tract_local_attribution.csv)',
           '- [该人Cross-attention纤维束分布](cross_attention_tract_distribution.csv)',
           '- [已逐条删除验证的少量候选](strongest_fibers_single_deletion.csv)',
           '- [完整/直接CLS/Cross更新三路径有符号图](full_fusion_route_heatmaps.png)',
           '- [每束实际删除的概率变化](all_tract_finite_deletions.csv)']
    vtk_files=sorted(folder.glob('*.vtk'))
    if vtk_files:
        text+=['','### 可在Slicer中加载','']+['- ['+f.name+']('+f.name+')' for f in vtk_files]
    else:text+=['','该人已有完整逐纤维分数和热图，尚未单独导出VTK/VTP。']
    detail=folder/'个人结果索引.md';detail.write_text('\n'.join(text)+'\n');added.append(detail)
    top_names=' → '.join(r['tract_name'] for r in top)
    index.append(f'| {sid} | {label} | {100*s["baseline_p_als"]:.2f}% | {top_names} | [查看]({sid}/full_fusion_magnitude_hotspots.png) | [个人索引]({sid}/个人结果索引.md) |')
    records.append(dict(subject=sid,label=label,probability_als=s['baseline_p_als'],top3_mean_abs_per_fiber=';'.join(r['tract_name'] for r in top),heatmap=f'{sid}/full_fusion_magnitude_hotspots.png',individual_index=f'{sid}/个人结果索引.md'))
path=ROOT/'各subject_归因与attention分布索引.md';path.write_text('\n'.join(index)+'\n');added.append(path)
path=ROOT/'subject_result_index.csv'
with path.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
added.append(path)
archive=ROOT.parent/'full_fusion_subject_index_update_20261117.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in added:z.write(p,p.relative_to(ROOT.parent))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print('INDEX_READY',archive,archive.stat().st_size)
print(json.dumps(records,ensure_ascii=False))
