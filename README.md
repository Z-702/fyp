# FYP: ALS classification and tract attribution

本仓库保存本地工作目录中的 TractoMFormer / Cross-Attention 实验脚本、配置、结果记录及可视化输出，上传快照准备日期为 2026-12-08。

## 代码与方法说明

- [FA1 Cross 模型实现说明](FA1_Cross_模型实现说明_20261201.md)
- `consistent_fusion_fix/`：训练与验证融合方式一致性的代码快照和验证记录。
- 根目录 Python 脚本：训练配置、实验队列、均衡采样、归因、heatmap、streamline 导出和统计。
- 根目录 Markdown / JSON：数据来源、实验配置、指标及结果说明。

这些文件是本地已有代码的快照。部分脚本依赖服务器上的 MViT 工程、数据和绝对路径；仓库不包含服务器上未下载到本地的代码、原始影像或模型 checkpoint，不能直接视为独立可运行的完整训练工程。

## 结果目录

- `full_fusion_paperstyle_rot90_heldout23_epoch55_20261117/`：论文风格、顺时针旋转 90° 的阈值热点图及相关排名。
- `full_fusion_attribution_heldout23_epoch55_20261117/`：完整融合归因结果。
- `full_fusion_threshold_vtk_heldout23_epoch55_20261117/`：阈值图与 streamline 统计；VTK/VTP 几何文件仅在本地保留。
- `CST_CC4_ALS_HC_heldout23_epoch55_20261117/`、`CST_CC4_threshold_audit_20261117/`：CST / CC4 分析。
- `all_tract_attention/`、`faithful_streamline_hotspots_epoch55_20261117/`、`heatmap_cross75_epoch55_20261116/`：历史分析及可视化。
- `atlas_background_preview_epoch55_20261118_145027/`：atlas 底图可视化预览。

目录名中的 `heldout23` 表示对应的 23 名留出受试者分析，不表示覆盖全部十折验证受试者。不同历史目录的归因和阈值方法可能不同，比较时请同时阅读各目录内说明。

## 上传范围

保留本地已有的 CSV、JSON、PNG、NumPy 数组等结果和原始目录布局。`UPLOAD_MANIFEST.csv` 记录上传文件的大小与 Git blob SHA-1，可用于核对完整性。

VTK、VTP（包括 ZIP 内的这两类文件）、SSH 私钥、认证文件、系统缓存及重复 ZIP 不上传。历史地图压缩包的上传副本为 `full_fusion_paperstyle_rot90_heldout23_epoch55_20261117_without_geometry.zip`，已排除其中的 VTK/VTP；本地原压缩包和其他原始结果均不删除、不修改。
