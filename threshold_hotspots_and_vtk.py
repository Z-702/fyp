"""Threshold existing full-fusion maps and extract original fibers, no inference.

All maps use the original320 grid. All output cells follow increasing source
VTP cell ID; contribution ranking is stored as metadata, never geometry order.
"""
from pathlib import Path
import argparse,csv,gzip,json,sys,os,time,traceback,gc
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import vtk
from vtk.util.numpy_support import numpy_to_vtk,numpy_to_vtkIdTypeArray,vtk_to_numpy

REGIONS=['Commissural','Left','Right']


def write_json(path,data):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False));tmp.replace(path)


def write_csv(path,rows,fields=None):
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'wt',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields or list(rows[0]));writer.writeheader();writer.writerows(rows)


def pixel_coordinates(embedding,ids,size=320):
    xy=np.rint(embedding[ids]*(size/6.4)).astype(np.int64)+int(size/2-size/10)
    assert ((xy>=-size)&(xy<size)).all()
    return xy%size


def legacy_style_core(raw,score,occupied):
    # Same original two morphology/component passes. Occupied input pixels
    # are the explicit validity mask; no extra FA-brain-mask truncation.
    result=raw.copy()
    for repeat in range(2):
        result=ndi.binary_opening(result,iterations=1)
        result=ndi.binary_closing(result,iterations=1)
        components,n=ndi.label(result);candidates=[]
        for k in range(1,n+1):
            m=components==k;area=int(m.sum())
            if area>=50:candidates.append((float(score[m].mean()),area,k))
        candidates.sort(key=lambda x:(-x[0],-x[1],x[2]))
        result=(components==candidates[0][2]) if candidates else np.zeros_like(raw)
        result &= occupied
    return result


def add_numeric(container,name,values):
    array=numpy_to_vtk(np.ascontiguousarray(values),deep=True);array.SetName(name);container.AddArray(array)


def export_original_vtk(path,ids,mesh,offsets,connectivity,points,tracts,names,regions,score,rank,pixel_score,raw_pass,metadata):
    ids=np.asarray(ids,dtype=np.int64);assert len(ids)==len(np.unique(ids))
    # VTK cells preserve the source VTP relative order, NOT score order.
    ids=np.sort(ids);poly=vtk.vtkPolyData();poly.SetPoints(vtk.vtkPoints());poly.SetLines(vtk.vtkCellArray())
    original_points=np.array([],dtype=np.int64)
    if len(ids):
        lengths=offsets[ids+1]-offsets[ids]
        original_points=np.concatenate([connectivity[offsets[i]:offsets[i+1]] for i in ids])
        unique,inverse=np.unique(original_points,return_inverse=True)
        vtk_points=vtk.vtkPoints();vtk_points.SetData(numpy_to_vtk(points[unique],deep=True));poly.SetPoints(vtk_points)
        lines=vtk.vtkCellArray();lines.SetData(numpy_to_vtkIdTypeArray(np.r_[0,np.cumsum(lengths)].astype(np.int64),deep=True),numpy_to_vtkIdTypeArray(inverse.astype(np.int64),deep=True));poly.SetLines(lines)
        add_numeric(poly.GetPointData(),'OriginalSourcePointID',unique)
    for name,values in [('OriginalFiberID',ids),('TractID',tracts[ids].astype(np.int32)),('ModelRegionID_CLR',regions[ids].astype(np.int32)),('FullFusionPresenceDerivative_ALS',score[ids]),('AbsoluteSensitivity',np.abs(score[ids])),('ContributionRankWithinRegion',rank[ids].astype(np.int32)),('MeanAbsSensitivityAtPixel',pixel_score[ids]),('PassedRawThreshold',raw_pass[ids].astype(np.uint8)),('RawThresholdApplicable',np.full(len(ids),metadata.get('raw_threshold_applicable',False),dtype=np.uint8))]:add_numeric(poly.GetCellData(),name,values)
    for name,values in [('SPACE',['RAS']),('TractNamesByID',names),('ExtractionMetadata',[json.dumps(metadata,ensure_ascii=False)])]:
        array=vtk.vtkStringArray();array.SetName(name)
        for value in values:array.InsertNextValue(value)
        poly.GetFieldData().AddArray(array)
    writer=vtk.vtkPolyDataWriter();writer.SetFileTypeToBinary();writer.SetHeader('Full-fusion fiber attribution. SPACE=RAS; source order preserved');writer.SetFileName(str(path));writer.SetInputData(poly);assert writer.Write()==1
    reader=vtk.vtkPolyDataReader();reader.SetFileName(str(path));reader.Update();test=reader.GetOutput()
    assert test.GetNumberOfCells()==test.GetNumberOfLines()==len(ids)
    if len(ids):
        assert np.array_equal(vtk_to_numpy(test.GetCellData().GetArray('OriginalFiberID')),ids)
        out_offsets=vtk_to_numpy(test.GetLines().GetOffsetsArray());out_connectivity=vtk_to_numpy(test.GetLines().GetConnectivityArray());out_points=vtk_to_numpy(test.GetPoints().GetData())
        assert np.array_equal(np.diff(out_offsets),offsets[ids+1]-offsets[ids])
        # Bulk check EVERY selected vertex in polyline order, not just bounds.
        assert np.array_equal(out_points[out_connectivity],points[original_points]),str(path)
        assert np.array_equal(vtk_to_numpy(test.GetCellData().GetArray('TractID')),tracts[ids])
    return len(ids)


def subject_run(sid,plan,spec,out):
    old=Path(plan['attribution_root'])/sid;folder=out/sid
    for name in ['heatmaps','maps','tables','streamlines']:(folder/name).mkdir(parents=True,exist_ok=True)
    summary=json.loads((old/'summary.json').read_text())
    with gzip.open(old/'all_fiber_attribution.csv.gz','rt') as f:rows=list(csv.DictReader(f))
    ids=np.array([int(r['original_fiber_id']) for r in rows]);values=np.array([float(r['full_presence_derivative_als']) for r in rows]);loc=np.array([REGIONS.index(r['region']) for r in rows])
    assert len(ids)==len(np.unique(ids))
    source=Path(plan['original_data_root'])/sid;embedding=np.load(source/'embed.npy',mmap_mode='r')
    with h5py.File(source/'tracts'/(sid+'.h5'),'r') as f:
        tracts=f['tract_list'][:].astype(np.int64);names=[x.decode() if isinstance(x,bytes) else str(x) for x in f['tract_name'][:]]
    native_loc=np.array([1 if 'left' in n else 2 if 'right' in n else 0 if 'comm' in n else -1 for n in names])[tracts]
    assert (native_loc>=0).all() and np.array_equal(native_loc[ids],loc)
    data=Path(spec['data_root'])/sid/'tractoembedding'/'da-full'
    assert np.array_equal(ids,np.load(data/'fiber_indices.npy'))
    xy=pixel_coordinates(embedding,ids);flat=(xy[:,0]*320+xy[:,1])*3+loc
    count=np.bincount(flat,minlength=320*320*3).reshape(320,320,3)
    density=nib.load(data/f'{sid}-density_CLR_sz320.nii.gz').get_fdata();fa=nib.load(data/f'{sid}-FA1_CLR_sz320.nii.gz').get_fdata()
    assert np.array_equal(count,density)
    total=np.bincount(flat,weights=np.abs(values),minlength=320*320*3).reshape(320,320,3);magnitude=np.divide(total,count,out=np.zeros_like(total),where=count>0)
    score_full=np.zeros(len(tracts));score_full[ids]=values;pixel_full=np.zeros(len(tracts));pixel_full[ids]=magnitude[xy[:,0],xy[:,1],loc]
    rank_full=np.zeros(len(tracts),dtype=np.int64);top_sets={}
    for r,region in enumerate(REGIONS):
        ix=np.flatnonzero(loc==r);order=ix[np.lexsort((ids[ix],-np.abs(values[ix])))]
        rank_full[ids[order]]=np.arange(1,len(order)+1);top_sets[r]=np.sort(ids[order[:plan['top_n']]])
        existing=old/'regional_rankings'/region/'top100_streamlines.csv'
        if existing.exists() and plan['top_n']==100:
            expected=sorted(int(row['original_fiber_id']) for row in csv.DictReader(existing.open()));assert np.array_equal(top_sets[r],expected)
        np.save(folder/'maps'/f'{region}_magnitude_native320.npy',magnitude[:,:,r])
    reader=vtk.vtkXMLPolyDataReader();reader.SetFileName(str(source/'tracts'/(sid+'.vtp')));reader.Update();mesh=reader.GetOutput()
    assert mesh.GetNumberOfCells()==mesh.GetNumberOfLines()==len(tracts)==len(embedding)
    points=vtk_to_numpy(mesh.GetPoints().GetData());offsets=vtk_to_numpy(mesh.GetLines().GetOffsetsArray());connectivity=vtk_to_numpy(mesh.GetLines().GetConnectivityArray())
    records=[];vtk_paths=[]
    def save_set(region_index,tag,selected,passed_raw,metadata):
        region=REGIONS[region_index];selected=np.sort(selected)
        assert np.isin(selected,ids).all() and (native_loc[selected]==region_index).all()
        dest=folder/'streamlines'/region;dest.mkdir(exist_ok=True)
        path=dest/f'{sid}_{region}_{tag}.vtk'
        export_original_vtk(path,selected,mesh,offsets,connectivity,points,tracts,names,native_loc,score_full,rank_full,pixel_full,passed_raw,metadata);vtk_paths.append(str(path.relative_to(out)))
        fiber_rows=[dict(subject=sid,region=region,original_fiber_id=int(fid),tract_name=names[tracts[fid]],contribution_rank_in_region=int(rank_full[fid]),signed_full_sensitivity=float(score_full[fid]),absolute_full_sensitivity=float(abs(score_full[fid])),magnitude_at_pixel=float(pixel_full[fid]),raw_threshold_applicable=bool(metadata.get('raw_threshold_applicable',False)),passed_raw_threshold=bool(passed_raw[fid])) for fid in selected]
        fields=['subject','region','original_fiber_id','tract_name','contribution_rank_in_region','signed_full_sensitivity','absolute_full_sensitivity','magnitude_at_pixel','raw_threshold_applicable','passed_raw_threshold']
        write_csv(folder/'tables'/f'{region}_{tag}_fiber_ids.csv.gz',fiber_rows,fields)
        eligible=ids[loc==region_index];tract_rows=[]
        for tid in np.unique(tracts[eligible]):
            n=int((tracts[selected]==tid).sum());den=int((tracts[eligible]==tid).sum())
            tract_rows.append(dict(tract_name=names[tid],selected_fibers=n,eligible_fibers=den,selection_fraction=n/den))
        tract_rows.sort(key=lambda r:(-r['selected_fibers'],-r['selection_fraction'],r['tract_name']))
        write_csv(folder/'tables'/f'{region}_{tag}_tract_names.csv',tract_rows)
        return tract_rows
    for r,region in enumerate(REGIONS):
        p=np.zeros(len(tracts),dtype=bool)
        save_set(r,f'rank_top{plan["top_n"]}_abs',top_sets[r],p,dict(method='TopN individual fiber absolute final-output sensitivity; no spatial threshold',n=plan['top_n'],source_order_preserved=True,raw_threshold_applicable=False))
    for percentile in plan['percentiles']:
        fig,axes=plt.subplots(2,3,figsize=(14,9));detail=[]
        for r,region in enumerate(REGIONS):
            occupied=count[:,:,r]>0;field=magnitude[:,:,r];threshold=float(np.percentile(field[occupied],percentile));raw=(field>=threshold-1e-12)&occupied;core=legacy_style_core(raw,field,occupied)
            background=fa[:,:,r];maximum=float(np.percentile(background[background>0],99)) if (background>0).any() else 1.;background=np.clip(background/maximum,0,1)**.55
            vmax=max(float(np.percentile(field[occupied],99.)),threshold,1e-15)
            ix=np.flatnonzero(loc==r);x,y=xy[ix].T;passed_raw=np.zeros(len(tracts),dtype=bool);passed_raw[ids[ix]]=raw[x,y]
            for row,(method,mask) in enumerate([('raw',raw),('core',core)]):
                selected=np.sort(ids[ix[mask[x,y]]]);tag=f'P{percentile:g}_{method}'
                metadata=dict(subject=sid,region=region,method=method,percentile=percentile,threshold=threshold,score='Mean absolute final-output fiber sensitivity per original occupied320 pixel',core_parameters='two opening1/closing1 + top1 mean component min_area50' if method=='core' else None,core_added_pixels=int((core&~raw).sum()) if method=='core' else 0,source_order_preserved=True,no_transpose=True,no_resampling=True,raw_threshold_applicable=True)
                ranking=save_set(r,tag,selected,passed_raw,metadata)
                np.save(folder/'maps'/f'{region}_{tag}_mask.npy',mask)
                ax=axes[row,r];ax.imshow(background,cmap='gray',vmin=0,vmax=1);heat=ax.imshow(np.ma.masked_where(~mask,field),cmap='autumn',vmin=0,vmax=vmax,alpha=.95,interpolation='nearest')
                if method=='core' and mask.any():ax.contour(mask.astype(float),levels=[.5],colors='cyan',linewidths=.6)
                ax.set_title(f'{region} | {method} P{percentile:g}\n{int(mask.sum())} pixels; {len(selected)} fibers',fontsize=10);ax.axis('off')
                fig.colorbar(heat,ax=ax,fraction=.035,pad=.01)
                detail.append(dict(region=region,variant=method,percentile=percentile,threshold=threshold,selected_pixels=int(mask.sum()),selected_fibers=len(selected),core_added_pixels=int((mask&~raw).sum()) if method=='core' else 0,top_tracts=[r for r in ranking if r['selected_fibers']][:5]))
        label='ALS' if summary['label'] else 'HC'
        fig.suptitle(f'{sid} | true {label} | original P(ALS)={summary["baseline_p_als"]:.4f}\nFinal-output attribution, threshold top {100-percentile:g}% occupied pixels per region. Original grid and fiber geometry unchanged.\nTop: raw threshold; bottom: legacy-style morphology + one component (may fill small holes). Column-shared colors.',fontsize=11)
        fig.tight_layout();fig.savefig(folder/'heatmaps'/f'{sid}_P{percentile:g}_raw_vs_core.png',dpi=170);plt.close(fig);records.extend(detail)
    result=dict(subject=sid,label=summary['label'],baseline_p_als=summary['baseline_p_als'],input_fibers=len(ids),original_vtp=str(source/'tracts'/(sid+'.vtp')),map_density_exact=True,geometry_all_selected_vertices_exact=True,source_cell_order_preserved=True,top_n=plan['top_n'],threshold_results=records,vtk_paths=vtk_paths)
    write_json(folder/'summary.json',result);print('SUBJECT_COMPLETE',sid,len(vtk_paths),flush=True)
    del reader,mesh,points,offsets,connectivity;gc.collect();return result


def finalize(reports,plan,out):
    files=[];rows=[]
    for report in reports:
        for r in report['threshold_results']:
            rows.append(dict(subject=report['subject'],label=report['label'],region=r['region'],percentile=r['percentile'],variant=r['variant'],threshold=r['threshold'],selected_pixels=r['selected_pixels'],selected_fibers=r['selected_fibers'],core_added_pixels=r['core_added_pixels'],top_tract_names=';'.join(t['tract_name']+':'+str(t['selected_fibers']) for t in r['top_tracts'])))
        files.extend(report['vtk_paths'])
    write_csv(out/'all_subject_selection_counts.csv',rows)
    index=['# 阈值热点图和各区域高分纤维VTK','',
           '固定82.61% checkpoint的完整融合归因，23名该折val受试者。P95为最高5%有纤维像素，P90为最高10%；每人每个区域独立取分位数，不改变原始embedding网格或纤维三维几何。所有VTK按原始源VTP的相对cell顺序保存，贡献名次是字段，不以重排几何实现。', '',
           '| Subject | 类别 | P95：原始阈值与core | P90：原始阈值与core | Top100 Left | Top100 Right | Top100 Commissural |',
           '|---|---|---|---|---|---|---|']
    for r in reports:
        sid=r['subject'];base=f'{sid}/streamlines'
        index.append(f'| {sid} | {"ALS" if r["label"] else "HC"} | [查看]({sid}/heatmaps/{sid}_P95_raw_vs_core.png) | [查看]({sid}/heatmaps/{sid}_P90_raw_vs_core.png) | [VTK]({base}/Left/{sid}_Left_rank_top100_abs.vtk) | [VTK]({base}/Right/{sid}_Right_rank_top100_abs.vtk) | [VTK]({base}/Commissural/{sid}_Commissural_rank_top100_abs.vtk) |')
    (out/'阈值热图与VTK索引.md').write_text('\n'.join(index)+'\n')
    (out/'使用说明_中文.md').write_text('''# 阈值热图与Slicer纤维

本次只读取已有完整归因分数，未训练或修改模型；该分数不是原始attention权重。先在每个原始320×320像素内对实际输入纤维的绝对完整归因分数取平均，再在每人每个CLR区域的有纤维像素中计算P95/P90阈值。

每人有两张2×3图：列保持模型顺序Commissural、Left、Right；第一行raw，第二行core。背景为同位置FA图，筛选像素用红到黄色显示。每一列raw/core共用色阶，不同列不保证共用色阶，请读色标。青线仅标注core边界，raw不画密集轮廓，避免遮住分数。没有平滑分数或对embedding做旋转、转置、重排、插值或重新布局。

## Raw和core

- Raw：严格保留分数大于等于阈值的原始有纤维像素，不使用额外FA脑mask，不移除小热点。
- Core：从相同raw开始，做两轮opening(1次)→closing(1次)→按平均分选择一个连通区域(min_area=50)，并限制在原始有纤维像素内。此版本复现旧式形态学/单连通区域选择，不包含旧脚本的额外几何左右过滤。
- Closing会填入小孔，可能引入少量低于原阈值的邻近像素；数量记录在core_added_pixels，逐纤维CSV及VTK含PassedRawThreshold标记。core不应被当作严格阈值集合。Raw是完整阈值参考。
- 某区域core为空会如实保存空VTK并在图上显示0，不降低阈值或改变参数来制造热点；该区域仍有独立的Top100排名VTK。

## VTK路径

每人 `streamlines/Left/`、`Right/`、`Commissural/`：

- `*_rank_top100_abs.vtk`：该区域单条绝对完整归因分数前100的纤维。它与像素阈值无关，匹配此前区域排名CSV。
- `*_P95_raw.vtk`、`*_P90_raw.vtk`：落在严格阈值像素中的所有实际输入纤维。同一像素有多条纤维，所以并非其中每条都排名很高。
- `*_P95_core.vtk`、`*_P90_core.vtk`：core区域映射的纤维，包括可能由closing补入的边界/孔内纤维。

可在Slicer作为Model加载。保留原atlas配准后的RAS毫米坐标，不额外重采样或移动轨迹；每条轨迹的全部原点坐标及顺序均读回逐点核验，输出cell按原始FiberID递增保持源文件相对顺序。内部点编号因提取子集可能重新编号，但原始编号保留在OriginalSourcePointID，轨迹形状和位置不变。

字段：OriginalFiberID、TractID、ModelRegionID_CLR、FullFusionPresenceDerivative_ALS、AbsoluteSensitivity、ContributionRankWithinRegion、MeanAbsSensitivityAtPixel、PassedRawThreshold、RawThresholdApplicable。正导数局部支持ALS，负导数局部支持HC。Top100文件不适用raw阈值标记，RawThresholdApplicable为0。

tables目录含每个集合的原始纤维ID/分数，以及按DeepWMA原标签汇总的tract名称和条数。文件列的原始纤维ID指embedding配套VTP的cell编号。

阈值与形态学只改变被显示/选出的子集，不改变布局。它们也不能证明图更集中就训练得更好。原有图、归因文件和排名未被覆盖。
''')
    write_json(out/'verification_audit.json',dict(status='completed',checkpoint=plan['checkpoint'],subjects=len(reports),n_als=sum(r['label'] for r in reports),n_hc=sum(1-r['label'] for r in reports),vtk_files=len(files),all_input_density_reconstructions_exact=all(r['map_density_exact'] for r in reports),all_selected_polyline_vertices_and_order_exact=all(r['geometry_all_selected_vertices_exact'] for r in reports),source_cell_relative_order_preserved=True,no_transpose=True,no_resampling=True,slicer_gui_tested=False))
    write_json(out/'status.json',dict(status='completed',completed=len(reports),expected=23))
    print('ALL_THRESHOLD_VTK_COMPLETE',len(reports),len(files),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',required=True);args=p.parse_args();plan=json.loads(Path(args.plan).read_text())
    out=Path(plan['output_root']);out.mkdir(parents=True,exist_ok=True);write_json(out/'plan.json',plan)
    old=Path(plan['attribution_root']);spec=json.loads((Path(plan['model_code'])/'manifest.json').read_text())
    subjects=sorted(p.name for p in old.iterdir() if p.is_dir() and (p/'all_fiber_attribution.csv.gz').exists());assert len(subjects)==23
    reports=[]
    for sid in subjects:
        write_json(out/'status.json',dict(status='running',current_subject=sid,completed=len(reports),expected=23,pid=os.getpid()))
        cache=out/sid/'summary.json';reports.append(json.loads(cache.read_text()) if cache.exists() else subject_run(sid,plan,spec,out))
    finalize(reports,plan,out)


if __name__=='__main__':
    try:main()
    except Exception:
        traceback.print_exc();raise
