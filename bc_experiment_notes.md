# B/C 十折实验记录

服务器：learn2reg@121.48.163.93。实验目录：/data05/learn2reg/tanjiaxue/fyp/cross_bc_tenfold_v1_20261113_155918

B：MLP_RATIO 4→2，参数157,543,119→103,215,375（减少34.48%）。保留7block、三个独立主干、1344维CLS、完整100-patch Cross，全部从头训练。

C：模型与原十折基线完全相同。在每名受试者的每份现有视图内，每个非空tract保留ceil(0.75*N)个采样记录，无放回选取记录位置。da-full对应不重复的原始纤维；原DA本身有放回采样，保留其已有重复，不额外改变DA机制。保留原有非空组、原fiber_indices和source_view_positions，使用原embed.npy/embed_feat.npy重建FA1、density、trace1的80/160/320图像。density为采样后的实际计数。

C所需数据已核对：223名受试者，2453个视图；58个tract名称一致。153个原视图本身未包含全部58组，C不新增空组。数据输出目录：/data05/learn2reg/tanjiaxue/fyp/tract_inputs_stratified75_v1_20261113_155918

几何校验中发现原脚本允许负坐标按NumPy规则回绕。首轮严格禁止负坐标的C345、P102、P234未完成输出已移至_partial_before_geometry_fix。已改为忠实保留原索引行为，B训练没有重启；C会对全部223人、11视图、三尺寸的原始和采样图像逐一重建核验后才允许训练。此次没有改变原始数据或修复原数据坐标。

共同设置：沿用原十折CSV和hash，223人（102ALS+121HC），seed0，11个训练视图、da-full验证，AdamW LR1e-4/WD0.05，1600updates/fold，warmup80，eval40，batch20/micro10，Mixupalpha0.3/prob0.5/smoothing0.05，DropPath0.3。B先用GPU0、6训练，C在CPU准备，随后接着用同两张GPU训练。各组都有真实GPU smoke门槛。

唯一对照：/data05/learn2reg/tanjiaxue/fyp/result/ALS_tenfold_adamw_v1_20261112_214121/adamw
原十折均值Accuracy66.8577%、F1ALS0.58852、AUC0.64438。

评价限制：保留原先按同一验证折Accuracy选择最佳checkpoint的规则，便于探索性配对比较；不属于独立测试成绩，也不与旧71.11%两折均值直接比较。

当前调度：/data05/learn2reg/tanjiaxue/fyp/cross_bc_tenfold_v1_20261113_155918/continue_supervisor.py；主PID1545584，接管原B训练PID1540256（B不中断）。状态：/data05/learn2reg/tanjiaxue/fyp/result/ALS_cross_bc_tenfold_v1_20261113_155918/supervisor_status.json

日志：/data05/learn2reg/tanjiaxue/fyp/log/ALS_cross_bc_tenfold_v1_20261113_155918
完成后汇总：/data05/learn2reg/tanjiaxue/fyp/result/ALS_cross_bc_tenfold_v1_20261113_155918/comparison.json

最终启动检查：C的223名受试者、22077幅模型输入全部通过原始/采样图像的全尺寸重建及DataLoader检查。原始图重建最大误差8.88e-16，采样图重建误差0。B通过真实双GPU smoke，第一折已到720/1600步；C已就绪，B全部十折完成后自动启动。

