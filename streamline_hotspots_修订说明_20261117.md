# 当前 Full Cross 模型的 streamline 回溯修订

原 notebook 的思路可以用于展示 attention，但原样使用不足以确定当前模型的预测依据。应区分：attention 在哪里、输入敏感性在哪里、删除后预测是否变化、是否可以推断 ALS 病理。新版处理前三项，不能证明最后一项。

## 原 notebook 与现模型的具体冲突

核查对象：`/data05/learn2reg/tanjiaxue/TractoMFormer/TractoFormer-MVIT-main/evaluation_stream.ipynb`。以下 cell 索引从 0 开始。

1. **模型与输入版本不一致。** Cell 0 硬编码 `ALS_shared_ls01_0/checkpoint_epoch_00050.pyth`、旧 YAML、旧 CSV。当前模型为三个独立 MViT 加 Full 100-patch Cross，checkpoint 为十折 fold 0 的 epoch 55。只改 YAML 或 checkpoint 文件名不足以改变旧 `build_model` 的包装架构，必须使用训练时相同的 `ThreeRegionModel`、配置和输入根目录，严格加载参数。
2. **区域文件名可能错位。** 多个提取 cell 的 `mode_list=['Left','Right','Commissural']`，当前实际输入/分支顺序是 `['Commissural','Left','Right']`。Cell 14 的背景 channel 对照虽正确，也无法补救上游已错误命名的 attention 文件。新程序统一 CLR 顺序。
3. **批次平均与受试者错配。** Cell 11/17 对批内所有预测正确样本的 attention 求均值，却用 `sub_ids[0]` 命名；之后还存在硬编码 C027 的 embedding/tract 文件。只要 batch 中不止一人，就可能把混合 attention 映射到错误的个体。新版本逐人运行，不按是否预测正确筛选，不混合受试者。
4. **fiber_indices 语义猜测与 75% 输入冲突。** Cell 11 将 `x+y*D` 当作 fiber_indices 的索引；Cell 14 根据数组长度猜测它是 pixel→fiber 或 embedding-row→fiber。当前数据的 fiber_indices 实际是该 view 的原始纤维 ID 列表，通常不是 D×D。75% 后长度小于原 embedding 行数，旧代码会退回 embed-only 路径，可能把未输入模型的纤维也选中；该 fallback 还使用 `[dy,dx]`，和其他路径的 `[dx,dy]` 不同。新版本固定语义：只遍历实际输入 IDs，用原 embedding 计算每个 ID 的像素，允许多条纤维共享像素；不根据长度猜测。
5. **坐标与额外几何过滤。** Cell 14 的 clipping、可随意切换的 transpose、按中线重新划分左右/跨半球，并不等于当前图像生成规则。原 imaging 的少数负索引遵循 NumPy wrap；新版本严格复现，不 clip，不任意转置，也不再用新的几何规则排除模型已使用的纤维。
6. **过度筛选会产生假阴性。** P93/P97.5 后两轮 opening/closing、min_area=50、只留一个连通区域，会删除零散高分点。P141 的右 CST 在原始 P97.5 区域有 34 条，核心筛选后变为 0。新归因结果不使用形态学或单连通域限制；旧 core 仅作为历史可视化结果保留。
7. **旧 self-attention 没有覆盖当前 Cross。** 当前跨区域 CLS 查询另外两个区域的 200 个 K/V patch tokens；早期 block 的单层 self-attention 不能代表完整分类函数。中后层也混合了此前层与分辨率的信息，不能把某个 block 直接当作孤立分辨率的解剖贡献。
8. **attention、绝对梯度与类别支持方向不同。** 大 attention 不保证支持 ALS；原来的绝对梯度图也丢失了方向，而对每个尺度独立归一化后再平均，会改变尺度之间的相对强度。新主结果按实际 ALS 输出的有符号纤维敏感性排序，所有尺度直接按链式法则相加，不做逐尺度重新归一化。

前两轮已生成的 `heatmap_cross75_epoch55...` 和 `CST_CC4_threshold_audit...` 已修正数据路径、CLR、实际 75% ID 与像素映射，其统计不等于直接运行上述旧 notebook。本次是在这些映射修正之上，进一步增加模型输出贡献与删除验证。

## 新版本如何工作

1. 使用与训练相同的 Full Cross 构建代码和 YAML，`strict=True` 加载 epoch 55 checkpoint。复现原始预测；逐元素核对 9 个输入张量与真实 Dataset 输出一致。
2. 从实际保留的 fiber IDs、原始 embedding、FA1/trace1 每纤维测量重新生成三个分辨率下的三个 CLR 区域。9 个 NIfTI 的 density/FA1/trace1 数组均核对一致。
3. 计算完整模型 `P(ALS)` 对全部输入的梯度，通过原 count/mean imaging 的链式法则，得到每条纤维存在权重 w_i 在 1 处的导数：

   `dP/dw_i = sum_scales [g_FA*(FA_i-mean_FA)/count + g_density + g_trace*(trace_i-mean_trace)/count]`。

   正值为局部支持 ALS，负值为局部反对 ALS（相对支持 HC）。这是局部导数；尤其单纤维像素在删空时有有限变化，不能直接用导数保证删除效果。程序还通过真实重建和中心有限差分检查导数。
4. 按原输入纤维总数选取前 1% 与 3% 的正、负候选；Cross-attention 作为描述性对照。Cross 排序使用每个 CLR 区域内的 occupied-pixel 百分位，未引入 FA brain-mask 或形态学排除。
5. **真正移除纤维后重新生成全部输入**：density、FA 均值、trace 均值和三个分辨率全部更新，再通过原模型推理。不是只把某张 heatmap 或某个 FA 像素清零。
6. 每个候选集合对应 5 次随机删除对照，保持每个 tract 的删除数量相同。因此总删除数及 CLR 数量也一致。对照并未匹配像素 occupancy 或空间形状；仍可能存在输入扰动模式差异，不代表生物学因果效应。
7. 另外评估 58 个 tract 分别整体删除的实际影响。不同 tract 数量不同，这个表不是经过大小校正的 tract 病理重要性排序。
8. 对一小批候选再逐条删除：最多 12 条最强正导数、12 条最强负导数，以及 CST 左/右与 CC4 各 3 条绝对导数最大的纤维，去重后实际验证。只将 `|单条删除ΔP(ALS)|>1e-5` 的纤维放入“逐条检查”导出文件，方向由实际删除结果决定。每条另有一个同 tract 随机纤维作描述性对照。这不是全量逐条验证，也不是显著性检验。

## 已完成的集合删除结果

以下是 3 名留出验证受试者。`C027` 也运行了，但属于训练集，不混入此表。

| 受试者 | 原 P(ALS) | 删除新方法前 3% 支持 ALS 候选 | 同 tract 数量匹配随机删除的平均 P(ALS) | 删除 Cross 百分位排序前 3% |
|---|---:|---:|---:|---:|
| P018（ALS，原预测正确） | 64.62% | 27.03% | 68.32% | 66.07% |
| C308（HC，原预测正确） | 28.73% | 3.70% | 28.76% | 28.59% |
| P141（ALS，原预测为 HC） | 31.90% | 11.72% | 32.41% | 29.44% |

四个案例中，前 1%/3% 的有符号候选集合都产生了符合预期方向、且超过对应 5 次随机对照的变化。这里没有做群体显著性检验；“超过这 5 次”不等于统计显著，也不能证明每条候选都独立有效。逐条检查另看 `individual_fiber_deletion.csv`。

## CST 与 CC4 的解释需要更新

P018 原始 P(ALS)=64.62%。整体删除右 CST 后变为 63.77%，删除左 CST 后变为 65.60%，删除 CC4 后变为 85.37%。因此 CC4 即使出现在 self-attention/绝对梯度热点，也不能直接称作该个体的“支持 ALS”区域：该输入下整体删除 CC4 反而增加了 ALS 概率。

P141 的右 CST Cross-attention 较高，但整体删除后 P(ALS) 从 31.90% 升至 38.70%。这同样说明“关注”与“支持 ALS”是两回事。上述整体删除包含 tract 的 density、FA/trace 均值与共享像素变化，不能归因于其中某一条纤维的独立贡献。

逐条删除也已完成：P018/C308/P141/C027 分别检查 30/33/33/30 条候选，共 126 条，并各有一条同 tract 随机纤维对照。在这个有限候选集中，62 条实际删除后降低 P(ALS)，64 条删除后升高 P(ALS)，没有观察到导数方向与实际删除方向相反的情况。导出分界为绝对 ΔP 大于 1e-5，并非生物学效应或统计显著性的阈值。

特别是 P018 的 CC4 内部存在方向不同的纤维：单独删除原始 ID **32185**，P(ALS) 从 64.62% 降至 **63.11%**；删除 ID **31791** 后降至 **63.42%**。因此这两条在当前输入下实际支持 ALS 输出，而整束 CC4 删除后却使 P(ALS) 上升。不能给整束 tract 内的每条 streamline 指定相同作用，也不能把单条效应相加后当作整体效应。

## 输出与 Slicer 使用

- `fiber_presence_scores.csv.gz`：全部实际输入纤维的原始 ID、tract 名、CLR 区域、有符号局部导数与 Cross 百分位。
- `selected_tract_names.csv`：候选集合中的 tract 名、条数、在该 tract 中的覆盖率；`whole_subset_delta_p_als` 是整个集合的效果，不是单个 tract 的分摊效果。
- `hotspot_deletion_validation.csv`：真实集合删除及五次随机对照。
- `tract_deletion_effects.csv`：每个 tract 整体删除的效果。
- `individual_fiber_deletion.csv`：有限候选的真实逐条删除与一条同 tract 对照。
- `*_support_ALS_top1pct.vtk` / `*_support_HC_top1pct.vtk` 等：按局部导数筛出的候选集合，虽做过集合验证，但未逐条验证全体。
- `*_individually_checked_support_ALS.vtk`：经过实际逐条删除，P(ALS) 降低超过 1e-5 的少量候选。
- `*_individually_checked_oppose_ALS.vtk`：经过实际逐条删除，P(ALS) 升高超过 1e-5 的少量候选。
- `*_T_CST_left_all_input75_scored.vtk`、右 CST、CC4：完整目标 tract，并附连续有符号导数。不强行把目标 tract 选成高分热点。
- 全部 `.vtk` 有同内容 `.vtp`。在 Slicer 作为 Model 加载即可；坐标为原 atlas 配准后的 RAS 毫米，未重采样或移动纤维。字段包括 `OriginalFiberID`、`TractID`、`ModelRegionID_CLR`、相应分数及 tract 名称。
- 分数 `PresenceDerivative_ALS` 为局部导数；`IndividualDeletionDeltaP_ALS` 为实际单条删除的 `P原始-P删除后`。正值表示移除后 ALS 概率下降，负值表示移除后上升。集合效果不等于这些数值相加。
- `signed_presence_and_cross.png` 红色是局部支持 ALS，蓝色是局部反对 ALS；这是 embedding 平面。上图的颜色范围按各区域单独显示，不用颜色强度跨区域比较。
- 本次脚本 `faithful_streamline_hotspots.py`、逐条检查脚本和 notebook 一并保存。原 notebook 与训练结果未被覆盖。

## 使用范围

模型局部敏感性、有限删除效应、稳定疾病标志物是不同层次。新版本更直接地回答“这份输入的哪些纤维改变了当前 checkpoint 的预测”，但删除会改变输入分布与密度，仍不能证明病理因果。该 checkpoint 的验证集参与过 epoch 选择；四个案例也不是独立临床验证。

归因的有效性应通过输出变化检验，而不是凭图像红区的大小、集中程度或是否包含预期 tract 判断。相关方法学参考：[Sundararajan 等，2017](https://proceedings.mlr.press/v70/sundararajan17a.html)、[Adebayo 等，2018](https://proceedings.neurips.cc/paper/2018/hash/294a8ed24b1ad22ec2e7efea049b8737-Abstract.html)。本次没有把上述文献中的 Integrated Gradients 方法冒称为本程序使用的方法；本程序采用存在权重的局部导数、精确重建与删除验证。
