"""Attach explicit two-subject deletion spot checks and verify final archive."""
from pathlib import Path
import json,shutil,zipfile

BASE=Path('/data05/learn2reg/tanjiaxue/fyp')
ROOT=BASE/'analysis/full_fusion_paperstyle_rot90_heldout23_epoch55_20261117'
CODE=BASE/'heatmap_cross75_epoch55_v1_20261116_153353'
assert json.loads((ROOT/'status.json').read_text())['status']=='completed'
checks=json.loads((ROOT/'hotspot_deletion_spotchecks.json').read_text());assert checks['status']=='completed'
audit=json.loads((ROOT/'verification_audit.json').read_text())
audit.pop('new_hotspots_finite_deletion_validated',None)
audit.update(all69_hotspots_finite_deletion_tested=False,finite_deletion_spotcheck_subjects=checks['subjects'],hotspot_deletion_spotchecks=len(checks['results']),matched_random_deletions=checks['matched_random_deletions'],spotchecks_exceeding_all5_matched_random=sum(r['absolute_effect_exceeds_all5_random'] for r in checks['results']))
(ROOT/'verification_audit.json').write_text(json.dumps(audit,indent=2))
for name in ['validate_compact_hotspots.py','package_paperstyle_hotspots.py']:
    shutil.copy2(CODE/name,ROOT/name)
readme=ROOT/'使用说明_中文.md';text=readme.read_text()
text=text.replace('本次新空间热点未重新进行有限删除验证，先前对Top1%排名集合的验证不能直接移用到这里。','本次对P018（ALS）和C065（HC）的六个新空间热点做了有限删除抽查，每个热点另有5组同受试者、同tract数量的随机对照；其余21人未做此项新热点删除。先前Top1%排名集合的验证不能直接移用到新热点。')
text+='\n## 两人删除抽查\n\n6个新热点中，5个的绝对预测变化超过各自全部5组匹配随机删除。这是探索性抽查，不是统计显著性结论，也不是对所有23人的验证。删除后在所有三个输入分辨率重新计算图像，并通过固定原checkpoint推理。详见hotspot_deletion_spotchecks.csv/json。delta_p_als=原P(ALS)-删除后P(ALS)：正值表示删除降低ALS概率，负值表示删除反而提高ALS概率；绝对敏感度热点可以包含两种方向。\n'
readme.write_text(text)
for sid in checks['subjects']:
    p=ROOT/sid/'个人热点说明.md';text=p.read_text().replace('未对本次新子集重新做删除验证。','该受试者已对三个新热点做有限删除及匹配随机对照，见下表。')
    text+='\n## 本人的新热点删除抽查\n\n| 区域 | 删除后P(ALS) | 原概率减删除后概率（百分点） | 匹配随机删除平均绝对变化（百分点） | 超过全部5次随机绝对变化 |\n|---|---:|---:|---:|---|\n'
    for r in checks['results']:
        if r['subject']!=sid:continue
        text+=f'| {r["region"]} | {100*r["after_deletion_p_als"]:.2f}% | {100*r["delta_p_als"]:+.3f} | {100*r["random_mean_absolute_delta"]:.3f} | {"是" if r["absolute_effect_exceeds_all5_random"] else "否"} |\n'
    p.write_text(text)
index=ROOT/'热图与集中热点索引.md'
text=index.read_text();text+='\n## 单人说明及三维纤维\n\n'+ '\n'.join(f'- [{p.parent.name}：区域纤维数、归因份额、tract名称和VTK]({p.parent.name}/个人热点说明.md)' for p in sorted(ROOT.glob('*/个人热点说明.md')))+'\n'
index.write_text(text)
archive=ROOT.with_suffix('.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(ROOT.rglob('*')):
        if p.is_file():z.write(p,p.relative_to(ROOT.parent))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,audit=audit)),flush=True)
