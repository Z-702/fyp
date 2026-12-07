# 82.61% checkpoint: heatmaps and streamline exports

Checkpoint: full100Cross +75% sampling, trainingseed1, fold0, epoch55/update6050. All23 held-out subjects reproduced: Accuracy82.61%,ALS F1=0.8000,AUC=0.7769. Max probability discrepancy2.98e-7.
Four examples: C027(training HC, reproduction example); P018(held-out ALS, correct); C308(held-out HC, correct); P141(held-out ALS, false negative).
These examples were not selected to establish group-level disease biomarkers.

## First files to open
- P018/heatmaps/cross_incoming_heatmap_and_core.png
- P018/heatmaps/fullmodel_gradxinput_heatmap_and_core.png
- P018/heatmaps/legacy_self_all_scales.png
- P018/heatmaps/streamline_3d_preview.png
- selected_tracts_summary.csv and selection_counts.csv
- Eachsubject/tract_names/*_tract_names.txt provides tract names and fiber counts.
- Eachsubject/streamlines/*_core.vtk and *_core.vtp provide the actual mapped fibers.
Use VTP preferentially for metadata; legacy VTK is also provided.

## What the four methods mean
legacy_self320: original notebook CLS-to-patch self-attention from block0, head averaged. All-scale figures use blocks0/2/4 with overlays320/160/80; later blocks already mix previous input scales, so these are scale/block-associated visualizations, not isolated scale explanations.
self_final: block6 CLS-to-patch self-attention after multiscale fusion, projected from10x10 to320.
cross_incoming: for each source region, average incoming attention from the other two regional CLS queries, averaged over heads. Individual directions/head weights are saved in maps/cross_query_*_heads.npy.
fullmodel_gradxinput: gradient of fused P(ALS) w.r.t. all input channels through the complete model. Absolute gradient-times-input, separately normalized within each scale, resized to320 and averaged across scales. Signed per-scale maps are saved too. Magnitude denotes sensitivity, not positive ALS evidence.
These methods are deliberately separate and are not numerically comparable on one common color scale.
Attention concentration or a small red core is NOT a validated criterion for better training.

## Mapping and geometry validation
Region order matches model input: Commissural=0,Left=1,Right=2.
Only the actual75% da-full fiber IDs are eligible. fiber_indices.npy is a list of original fiber IDs, NOT a flattened pixel-to-fiber lookup table.
Pixel coordinates are reconstructed using round(embed*D/6.4)+D/2-D/10 and the exact historical negative-index wrap. Density images are exactly reconstructed at80/160/320 for each subject, checking pixel/region alignment.
Mapping uses core_mask[dx,dy] with no arbitrary transpose. Every selected fiber is checked against the sampled input IDs.
Tract names are original DeepWMA labels from the corresponding h5 file; counts and per-tract selection fractions are provided to expose bundle-size effects.
Core extraction follows notebook functions: percentile93 forCommissural,97.5 forLeft/Right; opening/closing; top1 connected component by mean attention; minarea50, plus occupied-pixel restriction.
An empty *_core file means the core did not survive the fixed filter, NOT that the model ignored the region. In that case *_raw_percentile_ONLY.vtk/vtp preserves the unfiltered selection. Do not compare empty cleaned cores as evidence of zero importance.
Primary exports retain the model's channel/tract-region definition. Additional *_geo_filtered files reproduce the legacy median-X,60% hemisphere,1mm gray-zone,40point geometric filter. Native streamline coordinates/point sampling remain unchanged in exported geometry.
All exports are vtkPolyData polylines, not UnstructuredGrid. Both .vtk and .vtp were read back and verified for cell counts, original IDs, and bounds.

## 3D Slicer
Files are atlas-registered RAS coordinates in millimeters, not subject-native MRI coordinates. Align anatomical context to the same registered space before overlaying.
Legacy VTK contains SPACE=RAS in its header; VTP contains a SPACE field array=RAS. This prevents default LPS axis flipping in Slicer:
https://slicer.readthedocs.io/en/latest/user_guide/data_loading_and_saving.html#specifying-the-coordinate-system-in-model-files
Open files as Models (lines); SlicerDMRI is not required for this basic viewing. Region colors: Cblue,Lgreen,Rred.
Cell arrays: OriginalFiberID,TractID,ModelRegionID_CLR,LegacyGeometryRegionID,AttentionScore,MeanFA1,MeanTrace1.
For automatic loading, run in Slicer's Python console:
exec(open('/path/to/package/load_in_slicer.py').read())
load_subject('/path/to/package', 'P018', 'cross_incoming')
Or use method 'legacy_self320','self_final','fullmodel_gradxinput'.
The package was checked with VTK readers; no Slicer GUI was launched here.

## Reproduction
run_heatmap.py + legacy_notebook_helpers.py are the scripts used on the server.
notebook_provenance.json records the exact original evaluation_stream.ipynb hash/cell14 functions extracted.
plan.json records checkpoint/model/data paths. Re-execution needs those server-side model and original data paths.
evaluation_stream_cross75_epoch55.ipynb provides a notebook viewer for these generated outputs and tract rankings.
No model training jobs were stopped or modified by this visualization task.
