"""Improve threshold overlays from saved native maps/masks, no score changes."""
from pathlib import Path
import json
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CODE=Path('/data05/learn2reg/tanjiaxue/fyp/heatmap_cross75_epoch55_v1_20261116_153353')
plan=json.loads((CODE/'threshold_hotspots_and_vtk_plan.json').read_text())
root=Path(plan['output_root'])
spec=json.loads((Path(plan['model_code'])/'manifest.json').read_text())
regions=['Commissural','Left','Right']
for path in sorted(root.glob('*/summary.json')):
    summary=json.loads(path.read_text());sid=summary['subject'];folder=path.parent
    fa=nib.load(Path(spec['data_root'])/sid/'tractoembedding'/'da-full'/f'{sid}-FA1_CLR_sz320.nii.gz').get_fdata()
    density=nib.load(Path(spec['data_root'])/sid/'tractoembedding'/'da-full'/f'{sid}-density_CLR_sz320.nii.gz').get_fdata()
    for percentile in plan['percentiles']:
        fig,axes=plt.subplots(2,3,figsize=(14,9))
        for r,region in enumerate(regions):
            field=np.load(folder/'maps'/f'{region}_magnitude_native320.npy');occupied=density[:,:,r]>0
            selected=[x for x in summary['threshold_results'] if x['percentile']==percentile and x['region']==region]
            threshold=selected[0]['threshold'];vmax=max(float(np.percentile(field[occupied],99)),threshold,1e-15)
            background=fa[:,:,r];maximum=float(np.percentile(background[background>0],99)) if (background>0).any() else 1.
            background=np.clip(background/maximum,0,1)**.55
            for row,method in enumerate(['raw','core']):
                record=next(x for x in selected if x['variant']==method)
                mask=np.load(folder/'maps'/f'{region}_P{percentile:g}_{method}_mask.npy')
                assert int(mask.sum())==record['selected_pixels']
                ax=axes[row,r];ax.imshow(background,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
                heat=ax.imshow(np.ma.masked_where(~mask,field),cmap='autumn',vmin=0,vmax=vmax,alpha=.95,interpolation='nearest')
                if method=='core' and mask.any():ax.contour(mask.astype(float),levels=[.5],colors='cyan',linewidths=.6)
                ax.set_title(f'{region} | {method} P{percentile:g}\n{record["selected_pixels"]} pixels; {record["selected_fibers"]} fibers',fontsize=10);ax.axis('off')
                fig.colorbar(heat,ax=ax,fraction=.035,pad=.01)
        label='ALS' if summary['label'] else 'HC'
        fig.suptitle(f'{sid} | true {label} | original P(ALS)={summary["baseline_p_als"]:.4f}\nFinal-output attribution, threshold top {100-percentile:g}% occupied pixels per region. Original grid and fiber geometry unchanged.\nTop: raw threshold; bottom: legacy-style morphology + one component (may fill small holes). Column-shared colors.',fontsize=11)
        fig.tight_layout();fig.savefig(folder/'heatmaps'/f'{sid}_P{percentile:g}_raw_vs_core.png',dpi=170);plt.close(fig)
    print('REPLOTTED',sid,flush=True)
print('ALL_REPLOTTED',flush=True)
