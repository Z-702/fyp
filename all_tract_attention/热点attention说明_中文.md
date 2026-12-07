# 全部纤维束的Cross-attention热点：固定epoch55

23名同折留出受试者，10 ALS、13 HC；原模型Accuracy82.61%。阈值在每人每CLR区域的有输入纤维像素中计算，保留最高10%及其他指定阈值以上的所有像素。不使用FA脑mask、不做形态学或连通域筛选。

两个统计量必须区分：mean_top10_tract_coverage表示该纤维束自身有多少比例映射到热点；mean_top10_region_hotspot_share表示该束占整个区域热点覆盖纤维数量的比例。后者受纤维束大小影响，不是attention权重比例。两者均先按人计算，再按诊断组对人平均。

每名受试者的热点会变化，本文不将ALS/HC组间差异称为统计显著或疾病特异。Cross图也不同于主干self-attention。

## 热点中纤维数量占比最高的三束

| 区域 | ALS | HC |
|---|---|---|
| Commissural | T_CC2_comm (67.3%)；T_CC6_comm (18.9%)；T_MCP_comm (9.0%) | T_CC2_comm (61.3%)；T_CC6_comm (12.5%)；T_CC3_comm (11.9%) |
| Left | T_Sup_left (64.9%)；T_CBLM_left (11.9%)；T_TF_left (6.7%) | T_Sup_left (68.1%)；T_ILF_left (5.6%)；T_CBLM_left (5.4%) |
| Right | T_Sup_right (50.3%)；T_CBLM_right (11.5%)；T_TF_right (7.0%) | T_Sup_right (43.7%)；T_TF_right (12.1%)；T_CB_right (7.4%) |

## CST、CC4自身的热点覆盖率

| 目标 | ALS最高10% | HC最高10% | ALS最高20% | HC最高20% |
|---|---:|---:|---:|---:|
| T_CST_left | 0.56% | 2.56% | 5.61% | 3.67% |
| T_CST_right | 34.79% | 19.05% | 46.61% | 45.84% |
| T_CC4_comm | 0.00% | 2.79% | 3.44% | 12.08% |

完整每人/每束统计见subject_all_tract_attention.csv；组平均见cohort_all_tract_attention.csv；按各束自身覆盖率排名的前5名见top5_by_region_and_diagnosis.csv与PNG。
