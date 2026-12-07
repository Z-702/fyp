# 75%重复与60%采样实验

已按用户2026-11-15后续指示替换为每折完整200epoch。本文件以下1600步记录仅为已停止的旧版本。当前启动记录见stream75_60_epoch200_launch.json；GPU3控制进程3097830，GPU4控制进程3097831。原60%数据预处理继续复用。新预算：200epoch，预热10epoch，每5epoch验证，均不提前停止。

用户选择：75%十折重复 + 60%十折。两个独立nohup，总共两张GPU。

- 75%重复：GPU3，控制进程3096037，当前训练子进程3096169。
- 60%：GPU4，控制进程3096038，预处理后自动真实GPU检查、再开始训练。
- 两组训练种子均为1；原75%实验种子为0。采样种子仍是20261113。
- 75%复用原数据；60%在每个原始subject/view/tract中保留ceil(0.60*N)记录，且嵌套在原75%采样中。固定旧75%随机抽样顺序，取相应前缀，从而控制采样变化。原DA的有放回重复保留。
- 十折CSV/hash保持不变，223人102ALS/121HC。全部58类组保留，不新增空组。
- 完整100-Patch Cross、三个独立7-block主干、FFNratio4、参数157543119、全部从头训练。
- 1600步每折，warmup80，eval40，AdamW LR1e-4/WD0.05，batch20/micro10，Mixupalpha0.3/prob0.5/smoothing0.05，DropPath0.3。11训练视图、da-full验证。
- 单卡运行仅改变设备放置，三条主干都在同一个逻辑cuda0；模型结构和参数名不变。两组CPU初始指纹完全一致：050b007a4dd5fce8fb5bcba43c7cfff3498cc63c18a3fe1d171038aa40454ea0。

B的结果已按授权删除：88文件、4131686131字节（约3.85GiB）；公共comparison.json中的B结果也已移除。B代码和日志保留，原75%结果保留。删除审计：/data05/learn2reg/tanjiaxue/fyp/result/ALS_cross_bc_tenfold_v1_20261113_155918/B_deletion_audit.json

实验代码：/data05/learn2reg/tanjiaxue/fyp/stream75_60_seed1_v1_20261115_140335
结果：/data05/learn2reg/tanjiaxue/fyp/result/ALS_stream75_60_seed1_v1_20261115_140335
日志：/data05/learn2reg/tanjiaxue/fyp/log/ALS_stream75_60_seed1_v1_20261115_140335
60%输入：/data05/learn2reg/tanjiaxue/fyp/tract_inputs_stratified60_v1_20261115_140335
每组状态在结果/组名/job_status.json，训练状态在结果/组名/training/status.json。
完成后自动保存每组summary.json和comparison.json；原验证Accuracy挑checkpoint规则保持不变，因此为探索性内部CV。

