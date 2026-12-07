"""Run in 3D Slicer's Python console; load original-position region VTKs."""
from pathlib import Path
import json
import slicer


def load_threshold_subject(root_dir,subject='P018',variant='rank_top100_abs'):
    """Variants: rank_top100_abs, P95_raw, P95_core, P90_raw, P90_core."""
    if variant not in ['rank_top100_abs','P95_raw','P95_core','P90_raw','P90_core']:
        raise ValueError(variant)
    root=Path(root_dir);summary=json.loads((root/subject/'summary.json').read_text())
    colors={'Commissural':(.3,.65,1.),'Left':(.25,.9,.45),'Right':(1.,.35,.3)}
    loaded=[]
    for region,color in colors.items():
        if variant!='rank_top100_abs':
            percentile=int(variant[1:3]);method=variant.split('_',1)[1]
            record=next(r for r in summary['threshold_results'] if r['region']==region and r['percentile']==percentile and r['variant']==method)
            if record['selected_fibers']==0:
                print('Empty selection:',subject,region,variant);continue
        path=root/subject/'streamlines'/region/f'{subject}_{region}_{variant}.vtk'
        if not path.exists():print('Missing:',path);continue
        node=slicer.util.loadModel(str(path))
        if node is None:print('Could not load:',path);continue
        poly=node.GetPolyData()
        if poly is None or poly.GetNumberOfLines()==0:
            print('Empty model:',path);slicer.mrmlScene.RemoveNode(node);continue
        node.SetName(f'{subject}_{region}_{variant}')
        node.SetDescription('Original atlas RAS mm; source fiber and point order preserved. OriginalFiberID and ContributionRankWithinRegion are cell arrays. Signed score: positive locally supports ALS, negative locally supports HC.')
        display=node.GetDisplayNode();display.SetScalarVisibility(False);display.SetColor(*color);display.SetOpacity(1.);display.SetLineWidth(2)
        loaded.append(node);print(region,poly.GetNumberOfLines(),'streamlines')
    slicer.util.resetThreeDViews()
    return loaded


print("Usage: load_threshold_subject('/path/to/full_fusion_threshold_vtk_heldout23_epoch55_20261117', 'P018', 'rank_top100_abs')")
print('Other variants: P95_raw, P95_core, P90_raw, P90_core')
