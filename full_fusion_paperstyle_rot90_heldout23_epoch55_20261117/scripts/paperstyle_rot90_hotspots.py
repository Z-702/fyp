"""Rotate scientific heatmaps and disclose a spatially aggregated hotspot view.

No model inference; Gaussian aggregation is a visualization operation, not a
new attribution method. One selected component is NOT the whole model evidence.
"""
from pathlib import Path
import argparse,csv,gzip,json,sys,zipfile,gc,hashlib
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import vtk
from vtk.util.numpy_support import vtk_to_numpy

BASE=Path('/data05/learn2reg/tanjiaxue/fyp')
CODE=BASE/'heatmap_cross75_epoch55_v1_20261116_153353'
OLD=BASE/'analysis/full_fusion_threshold_vtk_heldout23_epoch55_20261117'
ATTR=BASE/'analysis/full_fusion_attribution_heldout23_epoch55_20261117'
OUT=BASE/'analysis/full_fusion_paperstyle_rot90_heldout23_epoch55_20261117'
sys.path.insert(0,str(CODE))
from threshold_hotspots_and_vtk import export_original_vtk,pixel_coordinates,write_csv,write_json
REGIONS=['Commissural','Left','Right']
DISPLAY=[1,2,0]  # Panel order only. Native data remain CLR.
SIGMA=6.0
PERCENTILE=99.0
MIN_KERNEL_SUPPORT=.1


def cw(a):
    b=np.rot90(a,k=-1)
    assert np.array_equal(np.rot90(b,k=1),a)
    return b


def background(ax,fa):
    p=float(np.percentile(fa[fa>0],99)) if (fa>0).any() else 1.
    a=np.clip(fa/p,0,1)**.55
    ax.set_facecolor('black');ax.imshow(cw(a),cmap='gray',vmin=0,vmax=1,interpolation='nearest');ax.axis('off')


def compact_field(field,occupied):
    support=ndi.gaussian_filter(occupied.astype(float),SIGMA,mode='constant',truncate=4.)
    numerator=ndi.gaussian_filter(field*occupied,SIGMA,mode='constant',truncate=4.)
    valid=support>=MIN_KERNEL_SUPPORT
    smooth=np.divide(numerator,support,out=np.zeros_like(field),where=valid)
    threshold=float(np.percentile(smooth[occupied&valid],PERCENTILE))
    raw=(smooth>=threshold)&valid
    labels,n=ndi.label(raw,structure=np.ones((3,3),dtype=int))
    peak_index=int(np.argmax(np.where(occupied&valid,smooth,-1)))
    component=int(labels.ravel()[peak_index]);assert component>0
    core=labels==component
    assert ndi.label(core,structure=np.ones((3,3),dtype=int))[1]==1
    assert (core&occupied).any()
    return smooth,raw,core,threshold,int(n),int(peak_index)


def plot_all(sid,s,fa,density,fields,smoothed,all_masks,cores,thresholds,folder):
    label='ALS' if s['label'] else 'HC';caption=f'{sid} | true {label} | P(ALS)={s["baseline_p_als"]:.4f} | display rotated 90 deg clockwise'
    # Rebuild every previous per-subject scientific view with data panels rotated.
    for percentile in [95,90]:
        fig,axes=plt.subplots(2,3,figsize=(14,9))
        for col,r in enumerate(DISPLAY):
            reg=REGIONS[r];field=fields[r];occupied=density[:,:,r]>0
            records=[x for x in s['threshold_results'] if x['region']==reg and x['percentile']==percentile]
            vmax=max(float(np.percentile(field[occupied],99)),records[0]['threshold'],1e-15)
            for row,method in enumerate(['raw','core']):
                mask=np.load(OLD/sid/'maps'/f'{reg}_P{percentile}_{method}_mask.npy');record=next(x for x in records if x['variant']==method)
                ax=axes[row,col];background(ax,fa[:,:,r]);im=ax.imshow(np.ma.masked_where(~cw(mask),cw(field)),cmap='autumn',vmin=0,vmax=vmax,alpha=.95,interpolation='nearest')
                if method=='core' and mask.any():ax.contour(cw(mask).astype(float),levels=[.5],colors='cyan',linewidths=.6)
                ax.set_title(f'{reg} | {method} P{percentile}\n{record["selected_pixels"]} pixels; {record["selected_fibers"]} fibers',fontsize=10)
                fig.colorbar(im,ax=ax,fraction=.035,pad=.01)
        fig.suptitle(caption+'\nUnsmoothed full-output attribution. Top: original threshold; bottom: legacy core. Column-shared scales.',fontsize=11)
        fig.tight_layout();fig.savefig(folder/f'{sid}_P{percentile}_raw_vs_core_rot90.png',dpi=160);plt.close(fig)
    vmax=float(np.percentile(np.concatenate([fields[r][density[:,:,r]>0] for r in range(3)]),99)) or 1.
    fig,axes=plt.subplots(1,3,figsize=(13,4.5))
    for col,r in enumerate(DISPLAY):
        ax=axes[col];im=ax.imshow(np.ma.masked_where(~cw(density[:,:,r]>0),cw(fields[r])),cmap='inferno',vmin=0,vmax=vmax,interpolation='nearest');ax.set_title(REGIONS[r]);ax.axis('off');fig.colorbar(im,ax=ax,fraction=.035,pad=.01)
    fig.suptitle(caption+'\nOriginal mean absolute fiber sensitivity, no smoothing or hotspot selection. Shared P99 display scale.',fontsize=10)
    fig.tight_layout();fig.savefig(folder/'full_fusion_magnitude_hotspots_rot90.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(3,3,figsize=(14,12))
    for col,r in enumerate(DISPLAY):
        occ=density[:,:,r]>0;maps=[np.load(ATTR/sid/f'{route}_{REGIONS[r]}_fiber_sensitivity_sum_sz320.npy') for route in ['full','direct_CLS','cross_update']]
        limit=float(np.percentile(np.concatenate([np.abs(a[occ]) for a in maps]),99)) or 1.
        for row,(route,a) in enumerate(zip(['full','direct_CLS','cross_update'],maps)):
            ax=axes[row,col];im=ax.imshow(np.ma.masked_where(~cw(occ),cw(a)),cmap='coolwarm',vmin=-limit,vmax=limit,interpolation='nearest');ax.set_title(REGIONS[r]+' | '+route,fontsize=10);ax.axis('off');fig.colorbar(im,ax=ax,fraction=.035,pad=.01)
    fig.suptitle(caption+'\nOriginal signed route gradients. Red: locally supports ALS; blue: locally supports HC. Column-shared scales.\nEmbedding plane, not anatomical brain slices.',fontsize=11)
    fig.tight_layout();fig.savefig(folder/'full_fusion_route_heatmaps_rot90.png',dpi=155);plt.close(fig)
    # A separate, explicitly processed view. 0=selected threshold, 1=local peak.
    fig,axes=plt.subplots(1,3,figsize=(12,4.8),facecolor='black')
    for col,r in enumerate(DISPLAY):
        ax=axes[col];background(ax,fa[:,:,r]);peak=float(smoothed[r][cores[r]].max());contrast=np.clip((smoothed[r]-thresholds[r])/max(peak-thresholds[r],1e-30),0,1)
        ax.imshow(np.ma.masked_where(~cw(cores[r]),cw(contrast)),cmap='jet',vmin=0,vmax=1,alpha=.98,interpolation='nearest')
        ax.set_title(REGIONS[r],color='white',fontsize=15)
    fig.suptitle(f'{sid} | {label} | Spatially aggregated full-output attribution',color='white',fontsize=15,y=.98)
    fig.text(.5,.025,'CW 90 deg | Gaussian sigma=6 pixels | P99 | highest-peak component per region\nDisplay contrast: 0 = selection threshold, 1 = local peak. This is not a raw attention map.',ha='center',color='white',fontsize=9)
    fig.subplots_adjust(left=.025,right=.91,top=.85,bottom=.13,wspace=.04)
    cax=fig.add_axes([.935,.28,.012,.43]);bar=fig.colorbar(ScalarMappable(norm=Normalize(0,1),cmap='jet'),cax=cax);bar.ax.tick_params(colors='white');bar.set_label('Display contrast',color='white')
    fig.savefig(folder/'paperstyle_compact_hotspots_rot90.png',dpi=190,facecolor='black');plt.close(fig)
    fig,axes=plt.subplots(3,3,figsize=(13,12),facecolor='black')
    for col,r in enumerate(DISPLAY):
        occ=density[:,:,r]>0;field=fields[r];raw=np.load(OLD/sid/'maps'/f'{REGIONS[r]}_P95_raw_mask.npy')
        for row,(title,score,mask,lo,hi) in enumerate([
            ('Original P95 / all spots',field,raw,0.,max(float(np.percentile(field[occ],99)),1e-15)),
            ('Smoothed P99 / all components',smoothed[r],all_masks[r],thresholds[r],float(smoothed[r].max())),
            ('Smoothed P99 / peak component',smoothed[r],cores[r],thresholds[r],float(smoothed[r].max()))]):
            ax=axes[row,col];background(ax,fa[:,:,r]);contrast=np.clip((score-lo)/max(hi-lo,1e-30),0,1)
            ax.imshow(np.ma.masked_where(~cw(mask),cw(contrast)),cmap='jet',vmin=0,vmax=1,alpha=.98,interpolation='nearest');ax.set_title(REGIONS[r]+' | '+title,color='white',fontsize=9)
    fig.suptitle(caption+'\nDifferent display processing; same underlying model and original fiber scores.',color='white',fontsize=12)
    fig.tight_layout();fig.savefig(folder/'original_vs_smoothed_vs_compact_rot90.png',dpi=160,facecolor='black');plt.close(fig)


def run_subject(sid,plan,spec):
    folder=OUT/sid;folder.mkdir(parents=True,exist_ok=True)
    for d in ['maps','streamlines','tables']:(folder/d).mkdir(exist_ok=True)
    s=json.loads((OLD/sid/'summary.json').read_text());data=Path(spec['data_root'])/sid/'tractoembedding/da-full'
    density=nib.load(data/f'{sid}-density_CLR_sz320.nii.gz').get_fdata();fa=nib.load(data/f'{sid}-FA1_CLR_sz320.nii.gz').get_fdata()
    fields=[np.load(OLD/sid/'maps'/f'{reg}_magnitude_native320.npy') for reg in REGIONS]
    smoothed=[];all_masks=[];cores=[];thresholds=[];component_counts=[]
    for r,reg in enumerate(REGIONS):
        smooth,raw,core,th,n,peak=compact_field(fields[r],density[:,:,r]>0)
        smoothed.append(smooth);all_masks.append(raw);cores.append(core);thresholds.append(th);component_counts.append(n)
        for suffix,a in [('smoothed_mean_abs_native320',smooth),('smoothed_P99_all_mask_native320',raw),('compact_P99_peak_mask_native320',core),('compact_P99_peak_mask_display_rot90',cw(core))]:np.save(folder/'maps'/f'{reg}_{suffix}.npy',a)
    plot_all(sid,s,fa,density,fields,smoothed,all_masks,cores,thresholds,folder)
    with gzip.open(ATTR/sid/'all_fiber_attribution.csv.gz','rt') as f:rows=list(csv.DictReader(f))
    ids=np.array([int(x['original_fiber_id']) for x in rows]);values=np.array([float(x['full_presence_derivative_als']) for x in rows]);regions=np.array([REGIONS.index(x['region']) for x in rows])
    source=Path(plan['original_data_root'])/sid;embed=np.load(source/'embed.npy',mmap_mode='r');xy=pixel_coordinates(embed,ids)
    assert np.array_equal(ids,np.load(data/'fiber_indices.npy'))
    import h5py
    with h5py.File(source/'tracts'/f'{sid}.h5','r') as f:
        tracts=f['tract_list'][:].astype(np.int64);names=[x.decode() if isinstance(x,bytes) else str(x) for x in f['tract_name'][:]]
    native_regions=np.array([1 if 'left' in x else 2 if 'right' in x else 0 if 'comm' in x else -1 for x in names])[tracts]
    assert np.array_equal(native_regions[ids],regions)
    count=np.bincount((xy[:,0]*320+xy[:,1])*3+regions,minlength=320*320*3).reshape(320,320,3);assert np.array_equal(count,density)
    total=np.bincount((xy[:,0]*320+xy[:,1])*3+regions,weights=np.abs(values),minlength=320*320*3).reshape(320,320,3)
    mean=np.divide(total,count,out=np.zeros_like(total),where=count>0)
    for r in range(3):assert np.array_equal(mean[:,:,r],fields[r])
    scores=np.zeros(len(tracts));scores[ids]=values;ranks=np.zeros(len(tracts),dtype=np.int64);pixel=np.zeros(len(tracts));pixel[ids]=mean[xy[:,0],xy[:,1],regions]
    reader=vtk.vtkXMLPolyDataReader();reader.SetFileName(str(source/'tracts'/f'{sid}.vtp'));reader.Update();mesh=reader.GetOutput();assert mesh.GetNumberOfLines()==mesh.GetNumberOfCells()==len(tracts)
    points=vtk_to_numpy(mesh.GetPoints().GetData());offsets=vtk_to_numpy(mesh.GetLines().GetOffsetsArray());connectivity=vtk_to_numpy(mesh.GetLines().GetConnectivityArray());records=[]
    for r,reg in enumerate(REGIONS):
        ix=np.flatnonzero(regions==r);order=ix[np.lexsort((ids[ix],-np.abs(values[ix])))]
        ranks[ids[order]]=np.arange(1,len(ix)+1);x,y=xy[ix].T
        selected_index=ix[cores[r][x,y]];selected=ids[selected_index];assert len(selected)>0
        # Explicit correspondence between rotated image pixels and native IDs.
        assert np.array_equal(cw(cores[r])[y,319-x],cores[r][x,y])
        passed=np.zeros(len(tracts),dtype=bool);passed[ids[ix]]=all_masks[r][x,y]
        meta=dict(subject=sid,region=reg,method='Gaussian occupied-pixel normalized mean absolute sensitivity; P99; component containing highest occupied peak',sigma_native_pixels=SIGMA,min_kernel_support=MIN_KERNEL_SUPPORT,threshold=thresholds[r],raw_threshold_applicable=True,raw_threshold_definition='Smoothed P99, NOT unsmoothed P95/P90',rotation='Visualization CW90 only; original VTP coordinates unchanged',no_model_inference=True)
        export_original_vtk(folder/'streamlines'/f'{sid}_{reg}_smoothed_P99_peak.vtk',selected,mesh,offsets,connectivity,points,tracts,names,native_regions,scores,ranks,pixel,passed,meta)
        fiber_rows=[dict(original_fiber_id=int(fid),tract_name=names[tracts[fid]],region=reg,signed_full_sensitivity=float(scores[fid]),absolute_full_sensitivity=float(abs(scores[fid])),original_pixel_row=int(xy[i,0]),original_pixel_col=int(xy[i,1]),display_rot90_row=int(xy[i,1]),display_rot90_col=int(319-xy[i,0])) for fid,i in zip(selected,selected_index)]
        write_csv(folder/'tables'/f'{reg}_compact_fibers.csv.gz',fiber_rows)
        tract_rows=[]
        for tid in np.unique(tracts[ids[ix]]):
            chosen=selected[tracts[selected]==tid];eligible=ids[ix][tracts[ids[ix]]==tid]
            tract_rows.append(dict(tract_name=names[tid],selected_fibers=len(chosen),eligible_fibers=len(eligible),selected_abs_sensitivity=float(np.abs(scores[chosen]).sum()),selection_fraction=len(chosen)/len(eligible)))
        tract_rows.sort(key=lambda a:(-a['selected_abs_sensitivity'],-a['selected_fibers'],a['tract_name']))
        write_csv(folder/'tables'/f'{reg}_compact_tract_names.csv',tract_rows)
        records.append(dict(subject=sid,label=s['label'],region=reg,percentile=PERCENTILE,sigma=SIGMA,threshold=thresholds[r],all_components=component_counts[r],selected_display_pixels=int(cores[r].sum()),selected_occupied_pixels=int((cores[r]&(density[:,:,r]>0)).sum()),selected_fibers=len(selected),eligible_fibers=len(ix),fiber_fraction=len(selected)/len(ix),retained_original_abs_fiber_sensitivity_share=float(np.abs(values[selected_index]).sum()/np.abs(values[ix]).sum()),top_tracts=[t for t in tract_rows if t['selected_fibers']][:5]))
    report=dict(subject=sid,label=s['label'],baseline_p_als=s['baseline_p_als'],records=records,original_magnitude_reconstruction_exact=True,rotation_inverse_exact=True,rotated_pixel_to_original_fiber_correspondence_exact=True,exported_all_vertices_and_point_order_exact=True)
    write_json(folder/'summary.json',report);print('SUBJECT_COMPLETE',sid,flush=True);gc.collect();return report


def finalize(reports,plan):
    all_rows=[];index=['# 旋转后的热图与集中热点','',
        '固定 fold0 / epoch55（该折Accuracy 82.61%），23名验证受试者。所有二维区域图均顺时针90度，三列为Left、Right、Commissural；只旋转显示，不旋转三维纤维。', '',
        '集中版：对已有完整输出归因的像素平均绝对敏感度做占用掩膜归一化Gaussian聚合(sigma=6像素)，取P99，再仅保留包含最高有效峰的一个连通区域。它是经过处理、选取一个代表热点的视图，不是原始attention，不能代表模型只关注这块。颜色0为选择阈值、1为局部峰，仅用于显示对比。', '',
        '| Subject | 类别 | 集中版 | 原始/平滑/单热点对照 | 旋转P95 | 旋转P90 | 原始完整归因 | 三路径归因 |','|---|---|---|---|---|---|---|---|']
    for report in reports:
        sid=report['subject'];all_rows.extend(report['records'])
        index.append(f'| {sid} | {"ALS" if report["label"] else "HC"} | [图]({sid}/paperstyle_compact_hotspots_rot90.png) | [图]({sid}/original_vs_smoothed_vs_compact_rot90.png) | [图]({sid}/{sid}_P95_raw_vs_core_rot90.png) | [图]({sid}/{sid}_P90_raw_vs_core_rot90.png) | [图]({sid}/full_fusion_magnitude_hotspots_rot90.png) | [图]({sid}/full_fusion_route_heatmaps_rot90.png) |')
        detail=[f'# {sid} 集中热点','',f'![集中版](paperstyle_compact_hotspots_rot90.png)','',
                '| 区域 | 选中纤维数 | 占该区域纤维 | 保留原始绝对敏感度 | 按选中纤维原始绝对分数加和的前三束 | VTK | 名称表 |','|---|---:|---:|---:|---|---|---|']
        for r in report['records']:
            reg=r['region'];top='; '.join(t['tract_name'] for t in r['top_tracts'][:3]);detail.append(f'| {reg} | {r["selected_fibers"]} | {100*r["fiber_fraction"]:.2f}% | {100*r["retained_original_abs_fiber_sensitivity_share"]:.2f}% | {top} | [VTK](streamlines/{sid}_{reg}_smoothed_P99_peak.vtk) | [CSV](tables/{reg}_compact_tract_names.csv) |')
        detail+=['','这个比例是原始局部导数绝对值的份额，不是预测概率、attention质量或因果贡献比例。热点选择经过平滑和单区域筛选；未对本次新子集重新做删除验证。','',f'[处理前后对照](original_vs_smoothed_vs_compact_rot90.png)']
        (OUT/sid/'个人热点说明.md').write_text('\n'.join(detail)+'\n')
    (OUT/'热图与集中热点索引.md').write_text('\n'.join(index)+'\n')
    flat=[{k:(json.dumps(v,ensure_ascii=False) if isinstance(v,list) else v) for k,v in r.items()} for r in all_rows];write_csv(OUT/'hotspot_selection_statistics.csv',flat)
    shares=np.array([r['retained_original_abs_fiber_sensitivity_share'] for r in all_rows]);fibers=np.array([r['fiber_fraction'] for r in all_rows])
    audit=dict(status='completed',subjects=len(reports),png_files=len(list(OUT.rglob('*.png'))),vtk_files=len(list(OUT.rglob('*.vtk'))),rotation_clockwise_degrees=90,panel_order=['Left','Right','Commissural'],original_fiber_coordinates_and_point_order_exact=True,native_to_rotated_pixel_correspondence_exact=True,source_scores_unchanged=True,new_hotspots_finite_deletion_validated=False,slicer_gui_tested=False,retained_abs_fiber_sensitivity_share=dict(min=float(shares.min()),median=float(np.median(shares)),max=float(shares.max())),fiber_fraction=dict(min=float(fibers.min()),median=float(np.median(fibers)),max=float(fibers.max())),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write_json(OUT/'verification_audit.json',audit);write_json(OUT/'plan.json',dict(source_plan=plan,sigma_native_pixels=SIGMA,threshold_percentile=PERCENTILE,min_kernel_support=MIN_KERNEL_SUPPORT,component_selection='component containing highest occupied valid smooth peak',rotation_degrees_clockwise=90,coordinate_rule='native row x,col y -> display row y,col 319-x; geometry unchanged'))
    (OUT/'使用说明_中文.md').write_text('''# 旋转图与集中热点

所有图片从原始数值数组重新绘制，各面板内容顺时针旋转90度，文字保持正向。列顺序为Left、Right、Commissural，仅是面板顺序，原始CLR数据通道没有改变。原始NIfTI、NPY、纤维ID、原始归因分数和三维坐标不变；旧图片也保留在之前目录。本目录是统一方向的新版本。

## 六种图

- P95/P90 raw_vs_core_rot90：之前阈值版的方向修正版；不重新筛选或平滑。
- full_fusion_magnitude_hotspots_rot90：原始逐像素平均绝对敏感度，方向修正版。
- full_fusion_route_heatmaps_rot90：原来的完整/直接CLS/Cross更新有符号图，方向修正版。
- original_vs_smoothed_vs_compact_rot90：三行依次为原始P95、Gaussian聚合后P99全部连通区域、只保留最高峰连通区域。对照可以看清集中效果来自哪些步骤。
- paperstyle_compact_hotspots_rot90：最后一行筛选结果的简洁展示，FA灰度背景+jet颜色热点。只展示一个代表区域，省略其他热点。显示色标0=选择阈值，1=局部峰，是显示对比度，不是attention权重或疾病概率。

## 集中版的固定参数

先用每个原始320像素中实际输入纤维的平均绝对完整归因分数f。对占用掩膜o作归一化卷积：s=Gaussian(f*o, sigma=6)/Gaussian(o, sigma=6)，只在Gaussian(o)>=0.1处有效；sigma单位是embedding像素，不是脑部毫米。阈值为有效且有原始纤维像素中的P99；在所有达到阈值的有效像素上用8邻域连通分析，保留包含最高有效已占用像素峰值的那一个区域。背景和mask一起旋转，原始布局不重新排列。

平滑允许热点跨过原图的小空隙，显示mask可含无纤维像素；VTK只提取该mask内真实存在于本次输入中的原始纤维，不生成或移动新轨迹。阈值后如果有多个热点，集中版明确只取一个，不能当作完整归因分布。

## VTK与名称

每人streamlines目录有三个*_smoothed_P99_peak.vtk，可在Slicer作为Model加载。tables目录有每条纤维原始ID、DeepWMA tract名称、原始有符号/绝对分数，以及原像素和旋转像素坐标。每束汇总表按选中纤维的原始绝对敏感度加和排序。三维VTK原始RAS坐标不旋转，仍与原配套tractography保持对齐；输出cell保持源VTP相对顺序。已读回核验所有导出点坐标和点序，未进行Slicer界面实测。

## 如何解释

这些是最终分类概率的局部纤维存在权重导数的展示，并非模型原始self/cross attention，也不是Integrated Gradients。平滑、阈值和单区域选择可以让图更集中，但不证明模型依赖更集中、疾病定位更准确或泛化更好。每人说明和hotspot_selection_statistics.csv记录选中纤维占比及保留的原始绝对敏感度份额，避免把一小块漂亮热点误认为全部证据；这些份额不是预测概率贡献比例。本次新空间热点未重新进行有限删除验证，先前对Top1%排名集合的验证不能直接移用到这里。

embedding图不是脑解剖切片；旋转纠正显示方向，不建立新的二维解剖对应关系。真正三维位置请检查配套VTK。
''')
    import shutil
    shutil.copy2(Path(__file__),OUT/Path(__file__).name)
    archive=OUT.with_suffix('.zip')
    write_json(OUT/'status.json',dict(status='completed',completed=len(reports),archive=str(archive)))
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(OUT.parent))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    write_json(OUT/'status.json',dict(status='completed',completed=len(reports),archive=str(archive)))
    print('ALL_COMPLETE',json.dumps(audit),archive.stat().st_size,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--subjects',nargs='*');a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);plan=json.loads((OLD/'plan.json').read_text());spec=json.loads((Path(plan['model_code'])/'manifest.json').read_text())
    subjects=a.subjects or sorted(x.parent.name for x in OLD.glob('*/summary.json'));reports=[]
    for sid in subjects:
        write_json(OUT/'status.json',dict(status='running',current_subject=sid,completed=len(reports),expected=len(subjects)))
        cache=OUT/sid/'summary.json';report=json.loads(cache.read_text()) if cache.exists() else run_subject(sid,plan,spec);reports.append(report)
    if len(reports)==23:finalize(reports,plan)
    else:print('PREVIEW_COMPLETE',subjects,flush=True)


if __name__=='__main__':
    try:main()
    except Exception as error:
        OUT.mkdir(parents=True,exist_ok=True)
        write_json(OUT/'status.json',dict(status='failed',error=repr(error)))
        raise
