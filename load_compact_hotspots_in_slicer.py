"""Execute in 3D Slicer. All VTKs retain original atlas coordinates."""
from pathlib import Path
import slicer


def load_compact_hotspots(root_dir, subject='P018'):
    root=Path(root_dir);loaded=[]
    for region,color in [('Left',(.25,.9,.45)),('Right',(1.,.35,.3)),('Commissural',(.3,.65,1.))]:
        path=root/subject/'streamlines'/f'{subject}_{region}_smoothed_P99_peak.vtk'
        if not path.exists():
            print('Missing:',path);continue
        node=slicer.util.loadModel(str(path))
        if node is None:
            print('Load failed:',path);continue
        node.SetName(f'{subject}_{region}_compact_P99')
        node.SetDescription('Spatially selected full-output attribution hotspot. Native RAS fiber coordinates unchanged; 90-degree rotation was applied only to 2D figures. Selection is not the complete model evidence.')
        display=node.GetDisplayNode();display.SetScalarVisibility(False);display.SetColor(*color);display.SetLineWidth(2)
        loaded.append(node)
        print(region,node.GetPolyData().GetNumberOfLines(),'original streamlines')
    slicer.util.resetThreeDViews()
    return loaded


print("Usage: load_compact_hotspots('/path/to/full_fusion_paperstyle_rot90_heldout23_epoch55_20261117', 'P018')")
