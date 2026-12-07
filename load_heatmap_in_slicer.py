"""Run this file in 3D Slicer's Python console, then call load_subject(...)."""
from pathlib import Path
import slicer


def load_subject(root_dir, subject='P018', method='fullmodel_gradxinput', geometry_filtered=False, context=True):
    """Load region-colored native RAS line PolyData; choose .vtp to retain metadata."""
    directory = Path(root_dir) / subject / 'streamlines'
    colors = {'Commissural': (.3, .65, 1.), 'Left': (.25, .9, .45), 'Right': (1., .35, .3)}
    loaded = []
    if context:
        path = directory / (subject + '_input75_context1500.vtp')
        if path.exists():
            node = slicer.util.loadModel(str(path))
            node.SetName(subject + '_sampled_input_context')
            display = node.GetDisplayNode()
            display.SetScalarVisibility(False)
            display.SetColor(.7, .7, .7)
            display.SetOpacity(.08)
            display.SetLineWidth(1)
            loaded.append(node)
    for region, color in colors.items():
        suffix = '_geo_filtered' if geometry_filtered else ''
        path = directory / f'{subject}_{method}_{region}_core{suffix}.vtp'
        if not path.exists():
            print('Missing:', path)
            continue
        node = slicer.util.loadModel(str(path))
        if node.GetPolyData().GetNumberOfLines() == 0:
            print('Empty core:', region, '; see raw-percentile export and summary.json')
            slicer.mrmlScene.RemoveNode(node)
            continue
        node.SetName(f'{subject}_{method}_{region}')
        node.SetDescription('Atlas-registered RAS mm. Cell arrays: OriginalFiberID,TractID,AttentionScore. Descriptive attention/sensitivity,not pathology proof.')
        display = node.GetDisplayNode()
        display.SetScalarVisibility(False)
        display.SetColor(*color)
        display.SetOpacity(1.)
        display.SetLineWidth(2)
        loaded.append(node)
        print(region, ':', node.GetPolyData().GetNumberOfLines(), 'streamlines')
    slicer.util.resetThreeDViews()
    return loaded


print("Usage: load_subject('/path/to/extracted/package', 'P018', 'cross_incoming')")
print("Methods: legacy_self320, self_final, cross_incoming, fullmodel_gradxinput")
