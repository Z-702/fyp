# 70%与75%五折实验

用户确认同时运行70%和75%各一组五折，沿用取得82.61%单折val Accuracy的模型/训练参数。注意82.61%来自旧十折第一折，新五折改变训练/验证受试者划分，不加载旧折checkpoint，均从头训练。

- 60%十折已暂停：GPU4释放，保留最佳权重/日志。旧代码未保存每一步optimizer/RNG状态，不能精确接续被中断更新。
- 原75%十折继续在GPU3运行，未中断。
- 新75%五折：GPU4，nohup PID3355567，训练PID3355935，真实GPU检查通过。
- 新70%五折：GPU7，nohup PID3355568，CPU先生成输入并全量检查，随后自动真实GPU检查、训练。
- 两组均seed1，7-block独立区域主干，FFN ratio4，full100Cross，全部从头训练，参数157543119，初始指纹050b007a4dd5fce8fb5bcba43c7cfff3498cc63c18a3fe1d171038aa40454ea0。
- 共同五折CSV为subjects_223_reshuffled.csv，hash49f73cee4052019147b5e0ac5440d7fcfec500e69ea6332365c307e4445a8de0；223人102ALS/121HC，每折验证45/45/45/44/44人。
- 每折完整200epoch，warmup10epoch，每5epoch验证，选择首次最高valAccuracy的checkpoint，保留对应F1/AUC。无earlystopping。每epoch98或99次更新，总19600或19800次；末尾batch18或9也参与训练。
- AdamW LR1e-4 WD0.05，batch20/micro10，Mixupalpha0.3/prob0.5/smoothing0.05，DropPath0.3；11训练视图、da-full验证。
- 75%复用原已验证输入；70%按每个subject/view/tract从同一75%随机采样序列取前ceil(0.70*N)个记录，保存原纤维ID/视图位置。原DA有放回记录保留，density用实际计数；成像索引与原数据一致。
- 结果为探索性内部CV，验证折用于选择checkpoint。报告需同时给出最佳单折valAccuracy及已完成折的均值，不能把单折82.61%当作五折/十折平均。

代码：/data05/learn2reg/tanjiaxue/fyp/stream70_75_fivefold_v1_20261115_223307

结果：/data05/learn2reg/tanjiaxue/fyp/result/ALS_stream70_75_fivefold_v1_20261115_223307

日志：/data05/learn2reg/tanjiaxue/fyp/log/ALS_stream70_75_fivefold_v1_20261115_223307

70%输入：/data05/learn2reg/tanjiaxue/fyp/tract_inputs_stratified70_v1_20261115_223307
