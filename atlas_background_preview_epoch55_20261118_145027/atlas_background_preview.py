"""Independent atlas-density background preview; original subject outputs read only."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from types import SimpleNamespace
import argparse,csv,hashlib,importlib.util,json,os,sys,time,xml.etree.ElementTree as ET,zipfile,gc
sys.dont_write_bytecode=True
import numpy as np
import torch
import vtk
from vtk.util.numpy_support import vtk_to_numpy
import nibabel as nib
from scipy import ndimage as ndi
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

BASE=Path('/data05/learn2reg/tanjiaxue/fyp')
SUBJECT_ROOT=BASE/'analysis/full_fusion_paperstyle_rot90_heldout23_epoch55_20261117'
ATLAS=Path('/data05/learn2reg/ORG_atlases/ORG-800FC-100HCP')
OPT=Path('/data05/learn2reg/tanjiaxue/TractoMFormer/Spectral-embedding/embed_tools/Tractofomer-Optimization/OPT')
HEMI=OPT.parents[2]/'als_embed_old_v1/vendor/TractoFormer/deepwma-hemi.csv'
REGIONS=['Commissural','Left','Right'];DISPLAY=[1,2,0]
sys.path.insert(0,str(SUBJECT_ROOT/'scripts'))
from paperstyle_rot90_hotspots import compact_field,cw


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,data):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2));tmp.replace(path)


def read_mesh(path):
    r=vtk.vtkXMLPolyDataReader();r.SetFileName(str(path));r.Update();m=r.GetOutput()
    assert m.GetNumberOfCells()==m.GetNumberOfLines() and m.GetNumberOfLines()>0
    return r,m


def resample(mesh,ids,npoints):
    offsets=vtk_to_numpy(mesh.GetLines().GetOffsetsArray());conn=vtk_to_numpy(mesh.GetLines().GetConnectivityArray());pts=vtk_to_numpy(mesh.GetPoints().GetData())
    ids=np.asarray(ids,dtype=np.int64);lengths=offsets[ids+1]-offsets[ids]
    # Exact historical rule: Python round(i*((line_length-1)/(n-1))).
    index=np.rint(((lengths.astype(float)-1)/(npoints-1))[:,None]*np.arange(npoints)[None,:]).astype(np.int64)
    return pts[conn[offsets[ids,None]+index]].astype(np.float64)


def pixels(embedding):
    xy=np.rint(embedding*(320/6.4)).astype(np.int64)+128
    valid=((xy>=-320)&(xy<320)).all(1)
    return xy%320,valid,int(((xy<0).any(1)&valid).sum())


def load_encoder():
    module_spec=importlib.util.spec_from_file_location('original_atlas_dgcnn',OPT/'models/dgcnn.py')
    module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
    args=SimpleNamespace(k=5,input_channel=3,emb_dims=1024,dropout=.5)
    model=module.DGCNN(args).double()
    raw=torch.load(OPT/'weights/Atlas-250.pt',map_location='cpu',weights_only=True)
    weights={k.replace('module.',''):v for k,v in raw.items()};model.load_state_dict(weights,strict=True)
    model=model.to('cuda:0').eval();model.requires_grad_(False)
    return model


def encode(model,geometry,batch=1024):
    output=[]
    with torch.inference_mode():
        for start in range(0,len(geometry),batch):
            a=geometry[start:start+batch].copy();a[:,:,0]=np.abs(a[:,:,0])
            tensor=torch.from_numpy(np.ascontiguousarray(a.transpose(0,2,1))).to('cuda:0')
            output.append(model(tensor).cpu().numpy())
    return np.concatenate(output)


def main(out):
    started=time.time();out.mkdir(parents=True,exist_ok=False);(out/'template').mkdir()
    write(out/'status.json',dict(status='calibrating',pid=os.getpid()))
    plan=json.loads((SUBJECT_ROOT/'data/threshold_reference/plan.json').read_text());spec=json.loads((Path(plan['model_code'])/'manifest.json').read_text())
    old_files=[]
    for sid in ['P098','C660']:
        old_files+=list((SUBJECT_ROOT/sid).rglob('*'))
    old_hash={str(p):sha(p) for p in old_files if p.is_file()}
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    torch.cuda.set_per_process_memory_fraction(.3)
    model=load_encoder();calibration=[]
    for sid in ['P098','C660']:
        source=Path(plan['original_data_root'])/sid;r,m=read_mesh(source/'tracts'/f'{sid}.vtp')
        ids=np.sort(np.random.default_rng(20261118).choice(m.GetNumberOfLines(),64,replace=False))
        xyz=resample(m,ids,14);pred=encode(model,xyz);expected=np.load(source/'embed.npy',mmap_mode='r')[ids]
        error=float(np.max(np.abs(pred-expected)));p1,v1,w1=pixels(pred);p2,v2,w2=pixels(expected)
        assert error<1e-6,(sid,error)
        assert np.array_equal(p1,p2) and np.array_equal(v1,v2),(sid,'pixel mismatch')
        calibration.append(dict(subject=sid,fibers=64,max_abs_embedding_error=error,pixel_coordinates_exact=True))
        del r,m;gc.collect()
    print('CALIBRATION_PASS',json.dumps(calibration),flush=True)
    mapping={}
    for scene in sorted(ATLAS.glob('T_*.mrml')):
        name=scene.stem
        if name=='T_FalsePositive':continue
        if name.startswith('T_Sup-'):name='T_Sup'
        if name.startswith('T_Intra-CBLM'):name='T_CBLM'
        for node in ET.parse(scene).iter():
            value=node.attrib.get('fileName','')
            if value.endswith('.vtp'):
                file=Path(value).name
                assert file not in mapping or mapping[file]==name,(file,name)
                mapping[file]=name
    with HEMI.open() as f:locations={Path(r['Tract']).stem:r['Location'] for r in csv.DictReader(f)}
    names=sorted(set(mapping.values()));assert len(names)==33 and all(n in locations for n in names)
    geometry=[];meta=[];labels=[];cluster_ids=[];native_ids=[];left_fraction=[]
    write(out/'status.json',dict(status='reading_atlas',clusters=len(mapping),completed=0))
    for i,(file,name) in enumerate(sorted(mapping.items())):
        r,m=read_mesh(ATLAS/file);ids=np.arange(m.GetNumberOfLines(),dtype=np.int64)
        xyz=resample(m,ids,14);geo40=resample(m,ids,40)
        geometry.append(xyz);labels.append(np.full(len(ids),names.index(name),dtype=np.int16));left_fraction.append((geo40[:,:,0]<0).mean(1))
        cluster_ids.append(np.full(len(ids),int(Path(file).stem.split('_')[1]),dtype=np.int16));native_ids.append(ids.astype(np.int32))
        meta.append(dict(cluster=file,atlas_tract=name,fibers=len(ids),source_bytes=(ATLAS/file).stat().st_size))
        if (i+1)%50==0:
            write(out/'status.json',dict(status='reading_atlas',clusters=len(mapping),completed=i+1));print('ATLAS_READ',i+1,len(mapping),flush=True)
        del r,m,geo40
    geometry=np.concatenate(geometry);labels=np.concatenate(labels);clusters=np.concatenate(cluster_ids);native=np.concatenate(native_ids);left_fraction=np.concatenate(left_fraction)
    regions=np.full(len(geometry),-1,dtype=np.int8);ties=0
    for tid,name in enumerate(names):
        ix=np.flatnonzero(labels==tid)
        if locations[name]=='c':regions[ix]=0
        else:
            l=left_fraction[ix]>.5001;rr=left_fraction[ix]<.4999;tie=~(l|rr)
            regions[ix[l]]=1;regions[ix[rr]]=2;regions[ix[tie]]=1 if l.sum()<=rr.sum() else 2;ties+=int(tie.sum())
    assert (regions>=0).all()
    print('ATLAS_GEOMETRY_READY',len(geometry),flush=True)
    write(out/'status.json',dict(status='encoding_atlas',fibers=len(geometry)))
    embedding=encode(model,geometry);assert np.isfinite(embedding).all()
    del geometry,model;torch.cuda.empty_cache();gc.collect()
    xy,valid,wrapped=pixels(embedding)
    count=np.bincount((xy[valid,0]*320+xy[valid,1])*3+regions[valid],minlength=320*320*3).reshape(320,320,3)
    cst=valid&(labels==names.index('T_CST'));cc4=valid&(labels==names.index('T_CC4'))
    cst_map=np.bincount((xy[cst,0]*320+xy[cst,1])*3+regions[cst],minlength=320*320*3).reshape(320,320,3)
    cc4_map=np.bincount((xy[cc4,0]*320+xy[cc4,1])*3+regions[cc4],minlength=320*320*3).reshape(320,320,3)
    np.savez_compressed(out/'template/atlas_embedding_reference.npz',embedding=embedding,region_CLR=regions,tract_id=labels,tract_names=np.array(names),cluster_id=clusters,original_cluster_fiber_id=native,in_original_grid=valid)
    np.savez_compressed(out/'template/atlas_density_native320.npz',density_CLR=count,CST_density_CLR=cst_map,CC4_density_CLR=cc4_map)
    with (out/'template/atlas_cluster_sources.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(meta[0]));writer.writeheader();writer.writerows(meta)
    background=[]
    for r in range(3):
        a=ndi.gaussian_filter(count[:,:,r].astype(float),.8,mode='constant',truncate=3)
        maximum=float(np.percentile(np.log1p(a[a>0]),99.5));background.append(np.clip(np.log1p(a)/maximum,0,1)**.7)
    background=np.stack(background,axis=2)
    np.save(out/'template/atlas_background_gray_native320.npy',background)
    def draw_background(ax,r,bg=None):
        a=background[:,:,r] if bg is None else bg
        ax.set_facecolor('black');ax.imshow(cw(a),cmap='gray',vmin=0,vmax=1,interpolation='nearest');ax.axis('off')
    fig,axes=plt.subplots(1,3,figsize=(12,4.6),facecolor='black')
    for col,r in enumerate(DISPLAY):
        draw_background(axes[col],r);axes[col].set_title(REGIONS[r],color='white',fontsize=15)
    fig.suptitle('Fixed ORG atlas embedding background',color='white',fontsize=15)
    fig.text(.5,.035,f'{len(regions):,} curated atlas fibers | same Atlas-250 encoder | density display | CW 90 deg\nBackground only; not an anatomical MRI slice.',ha='center',color='white',fontsize=9)
    fig.subplots_adjust(left=.02,right=.98,top=.85,bottom=.15,wspace=.03);fig.savefig(out/'atlas_background_only.png',dpi=180,facecolor='black');plt.close(fig)
    # Reference labels show atlas tract locations, independent of model attribution.
    fig,axes=plt.subplots(1,3,figsize=(12,4.6),facecolor='black')
    for col,r in enumerate(DISPLAY):
        ax=axes[col];draw_background(ax,r)
        for field,color,name in [(cst_map[:,:,r],'#00ffff','Atlas CST'),(cc4_map[:,:,r],'#ff55dd','Atlas CC4')]:
            if not field.any():continue
            smooth=ndi.gaussian_filter(field.astype(float),2);threshold=np.percentile(smooth[field>0],75);mask=smooth>=threshold
            ax.contour(cw(mask).astype(float),levels=[.5],colors=[color],linewidths=1.1)
        ax.set_title(REGIONS[r],color='white',fontsize=15)
    fig.suptitle('ORG atlas reference tracts | cyan: CST; magenta: CC4',color='white',fontsize=14)
    fig.text(.5,.035,'Reference tract contours are display summaries, not subject hotspot boundaries. CW 90 deg.',ha='center',color='white',fontsize=9)
    fig.subplots_adjust(left=.02,right=.98,top=.85,bottom=.13,wspace=.03);fig.savefig(out/'atlas_CST_CC4_reference.png',dpi=180,facecolor='black');plt.close(fig)
    subjects=[];overlap=[]
    for sid in ['P098','C660']:
        folder=out/sid;folder.mkdir();original=SUBJECT_ROOT/sid;s=json.loads((original/'summary.json').read_text())
        density=nib.load(Path(spec['data_root'])/sid/'tractoembedding/da-full'/f'{sid}-density_CLR_sz320.nii.gz').get_fdata()
        fa=nib.load(Path(spec['data_root'])/sid/'tractoembedding/da-full'/f'{sid}-FA1_CLR_sz320.nii.gz').get_fdata()
        contrasts=[];cores=[]
        for r,region in enumerate(REGIONS):
            field=np.load(SUBJECT_ROOT/'data/threshold_reference'/sid/'maps'/f'{region}_magnitude_native320.npy')
            smooth,raw,core,threshold,n,peak=compact_field(field,density[:,:,r]>0)
            assert np.array_equal(core,np.load(original/'maps'/f'{region}_compact_P99_peak_mask_native320.npy'))
            contrast=np.clip((smooth-threshold)/max(float(smooth[core].max())-threshold,1e-30),0,1)
            contrasts.append(contrast);cores.append(core)
            occupied_hotspot=core&(density[:,:,r]>0)
            overlap.append(dict(subject=sid,region=region,hotspot_occupied_pixels=int(occupied_hotspot.sum()),exact_atlas_pixel_coverage=float((count[:,:,r][occupied_hotspot]>0).mean()),visible_atlas_background_coverage=float((background[:,:,r][occupied_hotspot]>.03).mean()),hotspot_mask_unchanged=True))
        label='ALS' if s['label'] else 'HC'
        def overlay(ax,r,mode):
            if mode=='atlas':draw_background(ax,r)
            else:
                a=fa[:,:,r];maximum=float(np.percentile(a[a>0],99));draw_background(ax,r,np.clip(a/maximum,0,1)**.55)
            ax.imshow(np.ma.masked_where(~cw(cores[r]),cw(contrasts[r])),cmap='jet',vmin=0,vmax=1,alpha=.98,interpolation='nearest')
        fig,axes=plt.subplots(1,3,figsize=(12,4.8),facecolor='black')
        for col,r in enumerate(DISPLAY):overlay(axes[col],r,'atlas');axes[col].set_title(REGIONS[r],color='white',fontsize=15)
        fig.suptitle(f'{sid} | {label} | subject attribution on fixed atlas background',color='white',fontsize=14)
        fig.text(.5,.025,'Subject hotspot and scores unchanged | atlas density backdrop | CW 90 deg\nDisplay contrast: 0 = threshold, 1 = local peak. Not a raw attention map or anatomical slice.',ha='center',color='white',fontsize=9)
        fig.subplots_adjust(left=.02,right=.91,top=.85,bottom=.14,wspace=.03);cax=fig.add_axes([.935,.28,.012,.43]);bar=fig.colorbar(ScalarMappable(norm=Normalize(0,1),cmap='jet'),cax=cax);bar.ax.tick_params(colors='white')
        fig.savefig(folder/'atlas_background_hotspots.png',dpi=190,facecolor='black');plt.close(fig)
        fig,axes=plt.subplots(2,3,figsize=(12,8.5),facecolor='black')
        for row,mode in enumerate(['subject','atlas']):
            for col,r in enumerate(DISPLAY):
                overlay(axes[row,col],r,mode);axes[row,col].set_title(f'{REGIONS[r]} | '+('subject FA1 background' if row==0 else 'fixed atlas density background'),color='white',fontsize=10)
        fig.suptitle(f'{sid} | {label} | exactly the same subject hotspot on two backgrounds',color='white',fontsize=13)
        fig.text(.5,.018,'Only the background changes. Original subject streamline IDs, 3D geometry, rankings and prediction are retained.',ha='center',color='white',fontsize=9)
        fig.tight_layout(rect=[0,.035,1,.96]);fig.savefig(folder/'subject_vs_atlas_background.png',dpi=170,facecolor='black');plt.close(fig)
        subjects.append(dict(subject=sid,label=label,contrasts=contrasts,cores=cores))
    fig,axes=plt.subplots(2,3,figsize=(12,8.5),facecolor='black')
    for row,subject in enumerate(subjects):
        for col,r in enumerate(DISPLAY):
            ax=axes[row,col];draw_background(ax,r)
            ax.imshow(np.ma.masked_where(~cw(subject['cores'][r]),cw(subject['contrasts'][r])),cmap='jet',vmin=0,vmax=1,alpha=.98,interpolation='nearest')
            ax.set_title(f'{subject["subject"]} {subject["label"]} | {REGIONS[r]}',color='white',fontsize=12)
    fig.suptitle('ALS / HC on identical ORG atlas backgrounds',color='white',fontsize=15)
    fig.text(.5,.018,'Same fixed background per region; subject-local hotspot contrast is normalized independently and is not comparable probability.',ha='center',color='white',fontsize=8.5)
    fig.tight_layout(rect=[0,.035,1,.96]);fig.savefig(out/'atlas_hotspots_ALS_HC_overview.png',dpi=180,facecolor='black');plt.close(fig)
    assert all(sha(Path(p))==expected for p,expected in old_hash.items())
    audit=dict(status='completed',subjects=['P098','C660'],atlas_curated_clusters=len(meta),atlas_tract_categories=len(names),atlas_fibers=len(regions),atlas_region_fibers={name:int((regions==r).sum()) for r,name in enumerate(REGIONS)},out_of_grid_atlas_fibers=int((~valid).sum()),historical_negative_index_wraps=wrapped,hemisphere_ties=ties,encoder_calibration=calibration,hotspot_coverage=overlap,all_original_subject_files_sha256_unchanged=True,model_retrained=False,subject_classifier_input_changed=False,atlas_background_type='Fixed ORG curated fiber density after same pretrained DGCNN embedding, with display-only Gaussian sigma0.8 and log normalization',reference_label_method='Curated atlas MRML labels; merge Sup subclasses and intra-CBLM groups to match existing33 categories; h/c rules and40-point hemisphere majority from original pipeline',encoder_weights=str(OPT/'weights/Atlas-250.pt'),encoder_weights_sha256=sha(OPT/'weights/Atlas-250.pt'),source_atlas=str(ATLAS),display_rotation_clockwise=90,seconds=time.time()-started)
    write(out/'validation.json',audit)
    (out/'README_中文.md').write_text('''# Atlas底图预览

固定模型fold0/epoch55的两人探索性预览：P098 ALS、C660 HC。仅替换显示背景，旧结果目录全部文件SHA256未改变。atlas_hotspots_ALS_HC_overview.png为两人同底图总览；每人atlas_background_hotspots.png为独立图，subject_vs_atlas_background.png是原FA1底图与atlas密度底图对照。

底图来自本机ORG atlas的已标注纤维簇。T_Sup各子类合并为T_Sup，Intra-CBLM合并为T_CBLM；沿用当前流程的commissural强制归组、hemispheric40点多数侧规则。所有参考纤维通过同一个Atlas-250.pt DGCNN、14点最近点采样、绝对R坐标处理，得到二维embedding；使用相同320网格及历史负索引wrap。已重新编码两名subject各64条原纤维，核对其原embed.npy数值和像素坐标。

atlas底图显示参考纤维密度，经sigma0.8局部平滑及log对比度调整；不是atlas FA或解剖MRI切片。所有subject共用每个区域完全相同的背景。没有为了贴合atlas移动、裁剪或重排subject热点。验证文件同时报告原atlas占用像素和可见底图覆盖率；空间吻合仍应结合三维VTK检查。

前景沿用现有完整输出归因：sigma6、P99、最高峰连通区域、顺时针90度显示。归因分数、原始mask、streamline ID、三维几何及排名不变。0–1色条为每人每区的局部显示对比度，不是attention权重、概率或跨subject可直接比较的强度。

atlas_CST_CC4_reference.png的青色CST与洋红色CC4轮廓仅用于参考atlas位置，不能直接等同subject热点所属束；subject对应束仍以原逐纤维CSV为准。template/保留atlas参考embedding、来源ID、密度图和固定灰度底图，便于复现。本次没有重训分类模型或重新生成原来的归因结果。
''')
    write(out/'status.json',dict(status='completed',subjects=['P098','C660']))
    import shutil
    shutil.copy2(Path(__file__),out/'atlas_background_preview.py')
    archive=out.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(out.parent))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print('ATLAS_PREVIEW_COMPLETE',json.dumps(audit),archive.stat().st_size,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    try:main(args.output)
    except Exception as error:
        if args.output.exists():write(args.output/'status.json',dict(status='failed',error=repr(error)))
        raise
