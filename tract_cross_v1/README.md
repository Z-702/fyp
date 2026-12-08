# Tract-token Cross + 区域辅助损失（v1）

基于 `consistent_fusion_fix/` 的当前 FA1 训练代码，只增加两项改动；采样、Mixup、学习率、预算、选模规则全部不变，便于与现有 arm 配对比较。

## 改了什么

1. **区域辅助损失**（`model.objective`）
   `loss = CE(三区 logits 平均) + aux_weight × 平均(各区 CE)`。
   原目标只约束三个分类头偏置之和，各头偏置/尺度可任意互相补偿（`test_mock.py` 第 6 项验证：aux=0 时三个头的偏置梯度完全相同）。辅助项让每个区域头必须单独可分类，L/R 的 Cross 路径才真正影响输出，也能直接比较"同一区域头有/无 Cross"的 AUC。

2. **Tract-token Cross**（`model.TractCross`，`mode="tract"`）
   - 用每名受试者 da-full 中各 tract 纤维落在 10×10 patch 上的比例，把 100 个 patch token 加权汇总成 tract token：Commissural 8、Left 25、Right 25。
   - 每个区域的 CLS 读取：另外两区的 tract token + 25 个左右同名 tract 的**不对称 token**（左−右特征差）+ 1 个 null token。
   - 缺失的 tract 用 mask 屏蔽；null token 让模型可以"不读取"。
   - 输出投影零初始化，所以训练起点与无 Cross 模型完全相同；去掉了与输出投影尺度重复的 gamma。
   - 验证记录中新增每个区域注意力落在各来源（其他区域 / 不对称 / null）的比例，以及注意力最高的 10 个 tract token。

保留 `mode="none"`（无交互）和 `mode="full_patch"`（原 100-patch Cross，行为不变）用于消融。

## 文件

| 文件 | 作用 |
|---|---|
| `tracts.py` | 固定 58 个 tract 的顺序与左右配对 |
| `build_occupancy.py` | CPU 生成 `occupancy.npz`（223×58×100），并逐人核对与真实 FA1 sz320 图像的占用像素一致 |
| `occupancy_data.py` | 不改服务器 Dataset，给每个样本附上 occupancy |
| `model.py` | 三种交互模式、Mixup（同系数混合 occupancy）、目标函数 |
| `common.py` | 评估（含区域指标、注意力汇总）、保存预测等 |
| `train.py` | 由 `consistent_fusion_fix/train.py` 派生的训练入口 |
| `test_mock.py` | CPU 模拟主干检查（形状、零初始化等价、mask、梯度、辅助损失、Mixup、wrapper、builder 与 token 顺序） |

## 服务器运行步骤

```bash
# 1. 复制本目录到服务器，并放入当前 arm 的 schedule.py、da_dataset.py
cp ROOT/lr5e5/schedule.py ROOT/lr5e5/da_dataset.py tract_cross_v1/

# 2. 生成 occupancy（CPU，一次即可，所有 arm 共用）
python build_occupancy.py --data-root /data05/learn2reg/tanjiaxue/fyp/tractoembedding_ALS_deepwma_old_v1_20261021_153137 \
  --subject-csv /data05/learn2reg/tanjiaxue/fyp/tenfold_adamw_v1_20261112_214121/subjects_223_stratified10.csv \
  --out /data05/learn2reg/tanjiaxue/fyp/tract_occupancy_v1

# 3. 填好 manifest（见 manifest_template.json），先 smoke 再正式训练
python train.py --manifest manifest.json --smoke
python train.py --manifest manifest.json
```

## 建议的配对 arm（同种子、同折）

| arm | mode | aux_weight | 回答的问题 |
|---|---|---|---|
| 现有 lr5e5 | full_patch | 0 | 参照 |
| full_patch_aux03 | full_patch | 0.3 | 只修融合的效果 |
| none_aux03 | none | 0.3 | 无交互基线 |
| tract_aux03 | tract | 0.3 | tract-token Cross |
| tract_noasym_aux03 | tract（asymmetry=false） | 0.3 | 不对称 token 的贡献 |

## 尚未验证 / 注意

- 只在 CPU 模拟主干上验证；真实 MViT、数据与 GPU 上需先跑 `--smoke`。
- 期望参数量假设主干与当前 FA1 FFN2 配置相同（每个 34,272,218）；不一致时 smoke 会在断言处报错。
- patch↔像素块对应使用名义 stride 32；真实感受野更大、相互重叠，tract token 是近似的解剖汇总。
- 所有 DA view 共用 da-full 的 tract 布局（纤维坐标不变，仅重采样）。
- 这两项改动**不针对过拟合**；Cross 只占约 0.37% 参数。
