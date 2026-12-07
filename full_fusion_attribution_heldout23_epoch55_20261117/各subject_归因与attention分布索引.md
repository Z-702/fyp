# 每个subject的完整归因与Cross-attention分布索引

固定82.61%的fold 0 / epoch55模型，全部23名该折留出受试者。这里每一行都是该人自己的统计，不是ALS/HC组平均。完整归因来自最终融合输出；Cross-attention是另一个单独模块的读取权重，两者分开呈现。

每人新热图有三列：Commissural、Left、Right。颜色为像素内实际输入纤维的平均绝对存在权重导数（完整输出归因），每人三列共用色阶、显示在P99截断；不同人颜色范围不同。它不是脑部解剖切片。正负方向和原始纤维ID见逐纤维CSV，单像素可对应多条、多束纤维。

| Subject | 真实类别 | P(ALS) | 个人平均单纤维敏感度前三束 | 热图 | 详细分布与文件 |
|---|---|---:|---|---|---|
| C065 | HC | 38.00% | T_CC5_comm → T_CC6_comm → T_CC4_comm | [查看](C065/full_fusion_magnitude_hotspots.png) | [个人索引](C065/个人结果索引.md) |
| C070 | HC | 40.04% | T_CC5_comm → T_CC4_comm → T_CC6_comm | [查看](C070/full_fusion_magnitude_hotspots.png) | [个人索引](C070/个人结果索引.md) |
| C082 | HC | 80.64% | T_CC4_comm → T_CC5_comm → T_CC1_comm | [查看](C082/full_fusion_magnitude_hotspots.png) | [个人索引](C082/个人结果索引.md) |
| C129 | HC | 37.16% | T_CR-P_right → T_AF_right → T_PLIC_right | [查看](C129/full_fusion_magnitude_hotspots.png) | [个人索引](C129/个人结果索引.md) |
| C308 | HC | 28.73% | T_PLIC_left → T_SLF-III_right → T_SO_right | [查看](C308/full_fusion_magnitude_hotspots.png) | [个人索引](C308/个人结果索引.md) |
| C343 | HC | 48.29% | T_CC4_comm → T_CC5_comm → T_CC3_comm | [查看](C343/full_fusion_magnitude_hotspots.png) | [个人索引](C343/个人结果索引.md) |
| C636 | HC | 28.47% | T_CC5_comm → T_CC1_comm → T_CC4_comm | [查看](C636/full_fusion_magnitude_hotspots.png) | [个人索引](C636/个人结果索引.md) |
| C660 | HC | 48.28% | T_PLIC_right → T_TO_right → T_SO_right | [查看](C660/full_fusion_magnitude_hotspots.png) | [个人索引](C660/个人结果索引.md) |
| C661 | HC | 45.73% | T_CC5_comm → T_CC4_comm → T_CC6_comm | [查看](C661/full_fusion_magnitude_hotspots.png) | [个人索引](C661/个人结果索引.md) |
| C670 | HC | 13.84% | T_CC4_comm → T_CC1_comm → T_CC5_comm | [查看](C670/full_fusion_magnitude_hotspots.png) | [个人索引](C670/个人结果索引.md) |
| C681 | HC | 60.14% | T_CC5_comm → T_CC4_comm → T_CC6_comm | [查看](C681/full_fusion_magnitude_hotspots.png) | [个人索引](C681/个人结果索引.md) |
| C698 | HC | 37.94% | T_CC5_comm → T_CC4_comm → T_CC6_comm | [查看](C698/full_fusion_magnitude_hotspots.png) | [个人索引](C698/个人结果索引.md) |
| C714 | HC | 46.08% | T_CC5_comm → T_CC6_comm → T_CC1_comm | [查看](C714/full_fusion_magnitude_hotspots.png) | [个人索引](C714/个人结果索引.md) |
| P018 | ALS | 64.62% | T_CC4_comm → T_CC5_comm → T_CC6_comm | [查看](P018/full_fusion_magnitude_hotspots.png) | [个人索引](P018/个人结果索引.md) |
| P038 | ALS | 50.47% | T_CC5_comm → T_CC4_comm → T_CC6_comm | [查看](P038/full_fusion_magnitude_hotspots.png) | [个人索引](P038/个人结果索引.md) |
| P041 | ALS | 30.19% | T_CC5_comm → T_CC6_comm → T_CC4_comm | [查看](P041/full_fusion_magnitude_hotspots.png) | [个人索引](P041/个人结果索引.md) |
| P043 | ALS | 57.25% | T_CC5_comm → T_CC4_comm → T_CC6_comm | [查看](P043/full_fusion_magnitude_hotspots.png) | [个人索引](P043/个人结果索引.md) |
| P061 | ALS | 87.07% | T_ICP_left → T_PLIC_left → T_CR-P_left | [查看](P061/full_fusion_magnitude_hotspots.png) | [个人索引](P061/个人结果索引.md) |
| P070 | ALS | 64.48% | T_CR-P_right → T_PLIC_right → T_AF_right | [查看](P070/full_fusion_magnitude_hotspots.png) | [个人索引](P070/个人结果索引.md) |
| P098 | ALS | 82.43% | T_CC1_comm → T_CC4_comm → T_CC5_comm | [查看](P098/full_fusion_magnitude_hotspots.png) | [个人索引](P098/个人结果索引.md) |
| P120 | ALS | 56.52% | T_CC6_comm → T_CC4_comm → T_CC5_comm | [查看](P120/full_fusion_magnitude_hotspots.png) | [个人索引](P120/个人结果索引.md) |
| P141 | ALS | 31.90% | T_EC_right → T_CR-P_right → T_SLF-II_right | [查看](P141/full_fusion_magnitude_hotspots.png) | [个人索引](P141/个人结果索引.md) |
| P159 | ALS | 68.32% | T_CC4_comm → T_SP_right → T_CC5_comm | [查看](P159/full_fusion_magnitude_hotspots.png) | [个人索引](P159/个人结果索引.md) |
