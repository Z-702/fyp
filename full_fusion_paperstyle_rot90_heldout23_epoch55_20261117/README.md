# Val 热点纤维束排名

本目录对应固定 fold0 / epoch55 模型的23名 val 受试者（10 ALS、13 HC），不是十折全部223人的汇总。

## 一键生成三个CSV

在本目录运行：

```bash
python3 rank_val_streamlines.py
```

脚本只使用 Python 标准库，不需要 GPU、torch、VTK 或其他目录的数据。每次运行读取所有 subject 的 summary.json 和 tables，重新生成：

- [Left 排名](rankings/Left_tract_rankings.csv)
- [Right 排名](rankings/Right_tract_rankings.csv)
- [Commissural 排名](rankings/Commissural_tract_rankings.csv)

## 如何读CSV

统计对象是 DeepWMA 的纤维束（tract），同一束包含多条 streamline。默认“支持”表示某 subject 的集中热点中存在该束至少一条真实输入纤维；每人每束只计一次。一个人可以支持多束，支持人数不能跨束相加当作独立人数。这里的支持表示热点覆盖，不代表支持ALS诊断。

每个CSV按如下规则排列：

1. 纤维束按支持subject人数降序；人数相同，按选中纤维原始绝对贡献的总和降序；再按束名排序。
2. 每束下面将支持它的 subject 按该束在本人热点中的原始绝对贡献降序逐行列出。分数相同，按热点纤维条数、subject ID 排序。
3. 该束的支持总人数、ALS人数、HC人数会在每个subject行重复，方便筛选；这些列不要逐行相加。没有支持者的束保留一行，人数为0，subject及其分数留空。
4. “热点绝对贡献”是已有原始局部纤维存在权重导数绝对值之和，未经平滑或显示归一化。不是热图0–1颜色，也不是概率变化。跨subject的原始敏感度会受到模型置信度影响，另外给出各自区域内的相对份额供对照。
5. 比例列用0–1小数保存，Excel中可设置为百分比。文件使用UTF-8 BOM，可直接用Excel打开。

如果以后只想将每人每区贡献最高的一束计为支持，可运行 `python3 rank_val_streamlines.py --support-mode top1 --output-dir rankings_top1`，它不会覆盖默认rankings。默认结果始终是any-hotspot。

## 文件位置

- [全部热图与个人结果索引](热图与集中热点索引.md)
- 每个subject文件夹：热图、个人说明、streamlines/下的VTK、tables/下的逐纤维数据和tract名称表、maps/下的精确原网格热点mask。
- scripts/：原可视化、Slicer加载及两人删除抽查程序；生成排名不依赖这些程序。
- metadata/：来源配置、原核验记录、两人删除抽查、可视化方法说明和清理记录。
- rankings/ranking_manifest.json：实际纳入的subject、排序规则、每束支持人数和源文件SHA256。

本次只清理了给定目录内的重复显示mask、可重新计算的平滑数组、合并重复统计及运行日志。热图、三维VTK、精确热点mask、逐纤维分数与名称表均保留。原始数据、checkpoint、训练结果及不相关实验目录保持原状。

## analysis旧归因结果清理

已移除6个旧归因目录与10个重复或过时压缩包，统一使用当前目录。data/full_attribution/保留23人的完整逐纤维分数、原始三路径图数组和逐束数值记录；data/threshold_reference/保留方向修正版热图需要的原始均值图和P90/P95 mask。metadata/legacy_validation/保存旧CST/CC4、单纤维删除和匹配随机对照数值记录。已修正可视化程序的读取路径；排名程序保持独立。逐文件核对见metadata/analysis_cleanup_manifest.json。
