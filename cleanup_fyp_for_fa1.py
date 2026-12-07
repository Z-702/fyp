"""Archive inactive experiments and delete explicitly superseded weights."""
from pathlib import Path
import argparse,hashlib,json,os,shutil,subprocess

BASE=Path('/data05/learn2reg/tanjiaxue/fyp')
LAUNCH=json.loads((BASE/'fa1_latest_launch.json').read_text())
NEW=Path(LAUNCH['code_root'])
ARCHIVE=BASE/'archive'
KEEP_CODE={
    'initial_tractomformer_paper_v1_20261025_205353',
    'stream75_60_epoch200_v1_20261115_141115',
    'stream75_60_seed1_v1_20261115_140335',
    'stream70_75_fivefold_v1_20261115_223307',
    'tenfold_adamw_v1_20261112_214121',
    'cross_bc_tenfold_v1_20261113_155918',
    'cross_region_fulltokens_v2_20261027_190411',
    'cross_region_scratch_v1_20261027_161543',NEW.name,
}
KEEP_RESULTS={
    'ALS_cross_bc_tenfold_v1_20261113_155918',
    'ALS_cross_region_fulltokens_v2_20261027_190411',
    'ALS_cross_region_scratch_v1_20261027_161543',
    'ALS_tenfold_adamw_v1_20261112_214121',
    'ALS_stream75_60_epoch200_v1_20261115_141115',
    'ALS_stream70_75_fivefold_v1_20261115_223307',
    'ALS_'+NEW.name,
}
DELETE_WEIGHT_RESULTS={
    'ALS_input_scale_ema_v2_20261108_143740',
    'ALS_input_scale_v1_20261108_142621',
    'ALS_da_step_screen_v1_20261111_203151',
    'ALS_da_sam_mp2_v1_20261112_200749',
    'ALS_da_sam_v1_20261112_191226',
    'ALS_da_sam_v1_retry2_20261112_200217',
    'ALS_mild48_52_full100_v1_20261110_200207',
    'ALS_cross_freeze_v1_20261028_201814',
    'ALS_shared_encoder_v1_20261031_222826',
    'ALS_stream75_60_seed1_v1_20261115_140335',
    'ALS_all_da_full100_v1_20261111_144955',
}
CODE_NAMES='''all_da_full100_v1_20261111_144955 balanced_batch_full100_v1_20261110_163115 balanced_fold_lowreg_v1 balanced_fold_v2_20261108_015749 balanced_full_finetune_v1 cross_bc_v1_20261029_134031 cross_param_v1_20261108_012856 cross_region_freeze_v1_20261028_201814 cross_region_mechanism_ablation_v1_20261027_225523 cross_region_trainshuffle_v1_20261028_162103 cross_search_queue_20261108_013518 da_sam_mp2_v1_20261112_200749 da_sam_v1_20261112_191226 da_sam_v1_retry2_20261112_200217 da_step_screen_v1_20261111_203151 deepwma223_embedding_stage_v1 embedding_mil_fusion_v1 frozen_depth5_ablation_v1 fusion_stage_comparison_v1 gate_fit_diagnostic_v1 gated_region_fusion_v1 heatmap_cross75_epoch55_v1_20261116_153353 input_scale_ema_v2_20261108_143254 input_scale_ema_v2_20261108_143740 input_scale_v1_20261108_142621 layerwise_cosine_ablation_v1 mild48_52_full100_v1_20261110_200207 region_aux_fixed_v3_20261026 region_aux_matched_depth7_v1_20261026 region_freeze_search_v2 region_frozen_v1 region_interaction_search_v2 region_interaction_v1 region_staged_v1 region_weight_tradeoff_v2_20261026 shallow_scale_ablation_v1 shared_encoder_v1_20261031_222826 spatial_adapter_upload_20261108 spatial_adapter_v1_20261108_214946 tract_ablation_v1_20261031_192421'''.split()
TOP_FILES='''README_lowLR_comparison.md README_param_search_v2.md README_param_sweep.md README_region_aux.md README_region_mlp.md run_local_search.py run_param_search_v2.py run_param_sweep.py train_lr_comparison.py train_region_aux.py train_region_mlp.py'''.split()


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot_metadata(folder):
    return {str(p.relative_to(folder)):sha(p) for p in folder.rglob('*') if p.is_file() and p.suffix in ['.json','.csv','.yaml','.py','.md'] and p.stat().st_size<16*1024**2}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--apply',action='store_true');args=parser.parse_args()
    assert not DELETE_WEIGHT_RESULTS&KEEP_RESULTS
    commands=subprocess.check_output(['ps','-u','learn2reg','-o','args='],text=True).splitlines()
    code=[BASE/n for n in CODE_NAMES if (BASE/n).is_dir()]
    results=[p for p in sorted((BASE/'result').iterdir()) if p.is_dir() and p.name not in KEEP_RESULTS]
    logs=[BASE/'log'/p.name for p in results if (BASE/'log'/p.name).is_dir()]
    for path in code+results+logs:
        assert path.name not in KEEP_CODE and path.name not in KEEP_RESULTS
        assert not any(str(path)+'/' in cmd for cmd in commands),'Live process references '+str(path)
    # Protect every existing path explicitly referenced by either live manifest.
    def referenced(obj):
        if isinstance(obj,str) and obj.startswith(str(BASE)) and Path(obj).exists():yield Path(obj)
        elif isinstance(obj,list):
            for v in obj:yield from referenced(v)
        elif isinstance(obj,dict):
            for k,v in obj.items():yield from referenced(k);yield from referenced(v)
    live=[]
    for p in [BASE/'stream75_60_epoch200_v1_20261115_141115/stream75_seed1/manifest.json',Path(LAUNCH['manifest']),BASE/'stream75_60_epoch200_v1_20261115_141115/plan.json']:
        live.extend(referenced(json.loads(p.read_text())))
    for target in code+results+logs:
        assert not any(p==target or target in p.parents for p in live),'Active manifest dependency '+str(target)
    checkpoints=[]
    for folder in results:
        if folder.name not in DELETE_WEIGHT_RESULTS:continue
        for p in folder.rglob('*'):
            if p.is_file() and p.suffix in ['.pyth','.pth','.pt','.ckpt']:
                evidence=[str(x.relative_to(folder)) for x in p.parent.iterdir() if x.is_file() and x.suffix in ['.json','.csv']]
                assert evidence,'No numeric record beside checkpoint '+str(p)
                checkpoints.append(dict(path=str(p),bytes=p.stat().st_size,numeric_evidence=evidence))
    moves=[dict(source=str(p),destination=str(ARCHIVE/category/p.name),metadata_sha256=snapshot_metadata(p)) for category,paths in [('code',code),('results',results),('logs',logs)] for p in paths]
    for name in TOP_FILES:
        p=BASE/name
        if p.is_file():moves.append(dict(source=str(p),destination=str(ARCHIVE/'legacy_top_level'/name),file_sha256=sha(p)))
    report=dict(stage='planned',delete_checkpoints=checkpoints,deleted_checkpoint_bytes=sum(x['bytes'] for x in checkpoints),moves=moves,
                protected_code=sorted(KEEP_CODE),protected_results=sorted(KEEP_RESULTS),raw_and_preprocessed_data_retained=True,
                reason='User authorized cleanup including checkpoints of abandoned experiments. Preserve numeric evidence and code; remove only explicitly listed inactive weights.')
    (NEW/'cleanup_plan.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(dict(checkpoints=len(checkpoints),delete_GiB=report['deleted_checkpoint_bytes']/1024**3,code_directories=len(code),result_directories=len(results),log_directories=len(logs),legacy_top_files=sum('file_sha256' in x for x in moves))),flush=True)
    if not args.apply:return
    # All destinations are validated before deleting any authorized weight.
    for move in moves:assert not Path(move['destination']).exists(),move['destination']
    for row in checkpoints:
        p=Path(row['path']);assert p.parents[len(p.relative_to(BASE/'result').parts)-2].exists()
        assert p.relative_to(BASE/'result').parts[0] in DELETE_WEIGHT_RESULTS
        assert p.stat().st_size==row['bytes'];p.unlink()
    for move in moves:
        source=Path(move['source']);dest=Path(move['destination']);dest.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(source),str(dest))
        if 'file_sha256' in move:assert sha(dest)==move['file_sha256']
        else:
            for relative,expected in move['metadata_sha256'].items():assert sha(dest/relative)==expected
    setup=NEW/'setup';setup.mkdir(exist_ok=True)
    for name in ['setup_fa1_75_tenfold.py','fa1_preflight_template.py','fa1_job_template.py']:
        p=BASE/name
        if p.exists():p.rename(setup/name)
    script=setup/'setup_fa1_75_tenfold.py'
    text=script.read_text().replace("BASE/'fa1_preflight_template.py'","Path(__file__).resolve().parent/'fa1_preflight_template.py'").replace("BASE/'fa1_job_template.py'","Path(__file__).resolve().parent/'fa1_job_template.py'")
    script.write_text(text)
    if (BASE/'__pycache__').exists():shutil.rmtree(BASE/'__pycache__')
    for target in KEEP_RESULTS:assert (BASE/'result'/target).is_dir()
    for target in KEEP_CODE:assert (BASE/target).is_dir()
    report['stage']='completed';report['metadata_predictions_code_preserved_and_hash_verified']=True
    ARCHIVE.mkdir(exist_ok=True);(ARCHIVE/'cleanup_for_FA1_20261117.json').write_text(json.dumps(report,indent=2));(NEW/'cleanup_plan.json').write_text(json.dumps(report,indent=2))
    (ARCHIVE/'README.md').write_text('历史实验归档：code为旧实现，results为旧指标和预测（部分已弃用checkpoint已按清单删除），logs为旧日志。路径映射和删除清单见cleanup_for_FA1_20261117.json。当前三通道、FA1和关键基线仍保留在fyp原路径。\n')
    (BASE/'README_当前实验.md').write_text('当前FA1实验：'+str(NEW)+'\n三通道75%十折：'+str(BASE/'stream75_60_epoch200_v1_20261115_141115')+'\n可视化和排名：analysis/full_fusion_paperstyle_rot90_heldout23_epoch55_20261117/\n历史代码、数值记录和日志统一在archive/；原始和75%/70%/60%数据均保留。\n')
    print('CLEANUP_COMPLETE',json.dumps(dict(deleted_checkpoints=len(checkpoints),freed_GiB=report['deleted_checkpoint_bytes']/1024**3,moved_directories=len(code)+len(results)+len(logs),all_numeric_records_verified=True)),flush=True)


if __name__=='__main__':main()
