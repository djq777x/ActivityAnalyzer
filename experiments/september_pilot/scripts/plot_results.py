"""Plot only aggregate measurements in the published pilot tables."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

pilot = Path(__file__).resolve().parents[1]
runs = json.loads((pilot / 'results/experiment_log.json').read_text(encoding='utf-8'))['runs']
overlap = pd.read_csv(pilot / 'results/september_method_overlap.csv')
fig, axes = plt.subplots(1, 2, figsize=(10, 5), layout='constrained')
ax = axes[0]
ax.barh([r['video_id'] for r in runs], [r['runtime']['total_wall'] / 60 for r in runs], color='#28766e')
ax.invert_yaxis()
ax.set(xlabel='Wall time (minutes)', title='Time per 10-minute recording')
ax.tick_params(axis='y', labelsize=8)
for (left, right), group in overlap.groupby(['method_a', 'method_b']):
    values = group.groupby('budget').temporal_iou.mean()
    axes[1].plot(values.index * 100, values, marker='o', label=f'{left} / {right}')
axes[1].set(xlabel='Sampling budget (%)', ylabel='Mean temporal IoU',
            title='Overlap between sampling methods', ylim=(0, 1.02), xticks=[5, 10, 20, 40])
axes[1].legend(fontsize=8, ncol=2)
fig.savefig(pilot / 'figures/pilot_summary.png', dpi=140)
plt.close(fig)
