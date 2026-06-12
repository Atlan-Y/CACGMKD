"""Generate publication-quality Figures 2 and 3."""
import sys, os
os.environ['PATH'] = r'D:\Anaconda\envs\pytorch\Library\bin;' + os.environ.get('PATH', '')
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from My.beta.beta_loader import BetaValues

OUT = os.path.join(os.path.dirname(__file__), 'saved')
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 10,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
})

# ====== FIGURE 2: Shapley heatmap (horizontal: 100 cols x 4 rows) ======
weights = np.load(os.path.join(OUT, 'class_teacher_weights.npy'))  # (100, 4)
weights_h = weights.T  # (4, 100) — horizontal layout

fig, ax = plt.subplots(figsize=(18, 3.5))
# Custom colormap: white -> light orange -> deep red
cmap = mcolors.LinearSegmentedColormap.from_list('custom', ['#f7fbff', '#fc8d59', '#7f0000'])
im = ax.imshow(weights_h, aspect='auto', cmap=cmap, vmin=0.15, vmax=0.40)

# Ticks
ax.set_yticks(range(4))
ax.set_yticklabels(['ResNet32x4', 'VGG13', 'WRN-40-2', 'ShuffleNetV2'], fontsize=11)
ax.set_xticks(range(0, 100, 5))
ax.set_xticklabels([str(i) for i in range(0, 100, 5)], fontsize=7)
ax.set_xlabel('Class Index (CIFAR-100)', fontsize=12)
ax.set_title('Figure 2: Category-Teacher Shapley Weight Matrix  $W \in \mathbb{R}^{C \\times n}$',
             fontsize=14, fontweight='bold', pad=10)

# Colorbar
cbar = plt.colorbar(im, ax=ax, shrink=0.95, pad=0.02)
cbar.set_label(r'$w_i^c$', fontsize=11)

# Add grid lines between classes every 10
for x in range(0, 101, 10):
    ax.axvline(x=x-0.5, color='white', linewidth=0.5, alpha=0.5)

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig2_shapley_heatmap.svg'), format='svg', bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.close()
print('Fig2 saved (horizontal layout)')

# ====== FIGURE 3: Channel weights — cleaner, grouped by teacher ======
bv = BetaValues()

# Teacher configs: name, label, layers with (layer_idx, n_channels)
teacher_groups = [
    ('resnet32x4', 'ResNet32x4', [(2, 128), (3, 256)]),
    ('vgg13', 'VGG13', [(2, 256), (3, 512)]),
    ('wrn_40_2', 'WRN-40-2', [(2, 64), (3, 128)]),
    ('shufflenetv2', 'ShuffleNetV2', [(1, 116), (2, 232), (3, 464)]),
]
t_list = ['resnet32x4', 'vgg13', 'wrn_40_2', 'shufflenetv2']

class_idx = 16
w_c = weights[class_idx]  # teacher weights for this class

# Count total subplots
total_plots = sum(len(layers) for _, _, layers in teacher_groups)  # 2+2+2+3 = 9
ncols = 3
nrows = (total_plots + ncols - 1) // ncols  # 3 rows

fig, axes = plt.subplots(nrows, ncols, figsize=(15, 9))
axes = axes.flatten()
plot_idx = 0

colors = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63']  # one per teacher

for t_grp_idx, (t_key, t_label, layers) in enumerate(teacher_groups):
    t_actual_idx = t_list.index(t_key)
    color = colors[t_grp_idx]

    for layer_idx, n_ch in layers:
        ax = axes[plot_idx]
        beta = bv.get_beta(t_key, layer_idx).numpy()
        lam = w_c[t_actual_idx] * beta

        n_show = min(n_ch, 40)
        top_k = min(5, n_show)
        sorted_idx = np.argsort(lam[:n_show])[::-1]
        top_channels = sorted_idx[:top_k]

        bars = ax.bar(range(n_show), lam[:n_show], color=color, edgecolor='white',
                      linewidth=0.3, alpha=0.85)

        # Highlight top-5 channels
        for k in top_channels:
            bars[k].set_color('#D32F2F')
            bars[k].set_alpha(1.0)
            bars[k].set_edgecolor('black')
            bars[k].set_linewidth(0.8)

        # Mean line
        ax.axhline(y=lam.mean(), color='gray', linestyle='--', linewidth=1.2,
                   alpha=0.7, label=f'mean={lam.mean():.4f}')

        ax.set_title(f'{t_label}  Layer {layer_idx}  ($C$={n_ch})',
                     fontsize=11, fontweight='medium')
        ax.set_xlabel('Channel', fontsize=9)
        ax.set_ylabel(r'$\lambda_{i,k}$', fontsize=9)
        ax.legend(fontsize=8, loc='upper right')
        ax.tick_params(labelsize=8)

        plot_idx += 1

# Hide unused axes
for idx in range(plot_idx, len(axes)):
    axes[idx].set_visible(False)

fig.suptitle(
    f'Figure 3: Channel Joint Weights  $\\lambda_{{i,k}}^{{c}} = w_i^c \\cdot \\beta_{{i,k}}$  '
    f'for Class {class_idx}\n'
    f'$w^c$: [{w_c[0]:.3f}, {w_c[1]:.3f}, {w_c[2]:.3f}, {w_c[3]:.3f}]  '
    f'(red bars = top-5 most important channels)',
    fontsize=14, fontweight='bold', y=1.01)

plt.tight_layout()
plt.savefig(os.path.join(OUT, 'fig3_channel_weights.svg'), format='svg', bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.close()
print('Fig3 saved (improved layout)')
print('Done!')
