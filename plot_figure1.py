"""Figure 1: Framework with network architecture visualization."""
import os
os.environ['PATH'] = r'D:\Anaconda\envs\pytorch\Library\bin;' + os.environ.get('PATH', '')
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np

OUT = os.path.join(os.path.dirname(__file__), 'saved')
plt.rcParams.update({'font.family': 'Arial', 'font.size': 8})

fig = plt.figure(figsize=(22, 14))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 22)
ax.set_ylim(0, 14)
ax.axis('off')

# ===== COLOR SCHEME =====
C_HEADER = '#1A237E'
C_OFFLINE_BG = '#ECEFF1'
C_ONLINE_BG = '#FFF8E1'
C_T_RESNET = '#4CAF50'
C_T_VGG = '#2196F3'
C_T_WRN = '#FF9800'
C_T_SHUFFLE = '#9C27B0'
C_STUDENT = '#E91E63'
C_SHAPLEY = '#00BCD4'
C_BETA = '#009688'
C_LOSS = '#F44336'
C_FEAT = '#FFEB3B'
C_LOGITS = '#FF5722'
C_ARROW = '#455A64'

# Helper: draw a conv block (rectangle representing feature map)
def draw_feat_map(x, y, w, h, n_channels, color, label='', alpha=0.8):
    rect = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05',
                          facecolor=color, edgecolor='#333', linewidth=1,
                          alpha=alpha)
    ax.add_patch(rect)
    if n_channels:
        ax.text(x + w/2, y + h/2, str(n_channels) + 'ch', ha='center', va='center',
                fontsize=7, fontweight='bold', color='white' if alpha > 0.6 else '#333')
    if label:
        ax.text(x + w/2, y - 0.3, label, ha='center', va='top', fontsize=7, color='#333')

# Helper: draw a conv layer (trapezoid or small block)
def draw_conv(x, y, w, h, text, color, fontsize=7):
    rect = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.08',
                          facecolor=color, edgecolor='#333', linewidth=1)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fontsize,
            fontweight='bold', color='white')

def add_arrow(x1, y1, x2, y2, color=C_ARROW, lw=1.5, style='->'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw,
                               connectionstyle='arc3,rad=0'))

def add_curved_arrow(x1, y1, x2, y2, rad=0.3, color=C_ARROW, lw=1.5):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw,
                               connectionstyle=f'arc3,rad={rad}'))

# ============================================================
# TITLE
# ============================================================
ax.text(11, 13.5, 'Figure 1: Overall Framework of Category-Aware Cooperative Game Multi-Teacher Knowledge Distillation',
        ha='center', va='center', fontsize=16, fontweight='bold', color=C_HEADER)

# ============================================================
# SECTION: OFFline (left ~1/3)
# ============================================================
# Background
rect = FancyBboxPatch((0.2, 0.3), 7.0, 12.8, boxstyle='round,pad=0.2',
                      facecolor=C_OFFLINE_BG, edgecolor='#90A4AE', linewidth=1.5, alpha=0.5)
ax.add_patch(rect)
ax.text(3.7, 12.8, 'Phase 1: Offline Pre-computation', ha='center', fontsize=14,
        fontweight='bold', color='#37474F')

# ---- D_val dataset ----
draw_conv(0.6, 11.5, 1.5, 0.8, r'$D_{val}$' + '\n20/class', '#546E7A')

# ---- 4 Teacher Networks ----
teacher_y = 9.0
teacher_w = 1.3
teacher_gap = 0.1
t_configs = [
    ('ResNet\n32x4', C_T_RESNET),
    ('VGG\n13', C_T_VGG),
    ('WRN\n40-2', C_T_WRN),
    ('Shuffle\nNetV2', C_T_SHUFFLE),
]

for i, (name, color) in enumerate(t_configs):
    tx = 0.5 + i * (teacher_w + teacher_gap)
    # Network body
    rect = FancyBboxPatch((tx, teacher_y), teacher_w, 1.8, boxstyle='round,pad=0.1',
                          facecolor=color, edgecolor='#333', linewidth=1.2)
    ax.add_patch(rect)
    ax.text(tx + teacher_w/2, teacher_y + 1.35, name, ha='center', va='top',
            fontsize=8, fontweight='bold', color='white')
    # Feature map inside
    draw_feat_map(tx + 0.15, teacher_y + 0.2, teacher_w - 0.3, 0.7,
                  None, 'white', alpha=0.4)
    ax.text(tx + teacher_w/2, teacher_y + 0.55, 'Feat Map', ha='center',
            fontsize=7, color='#333')

# Arrow D_val -> Teachers
add_arrow(1.35, 11.5, 1.15, 10.8)

# ---- Shapley Pipeline ----
shapley_x = 3.0
# v_cache
draw_conv(shapley_x, 10.5, 1.8, 0.7, r'$v_c(S)$' + '\nCategory-wise\nCharacteristic\nFunction', C_SHAPLEY)
add_arrow(2.35, 10.0, shapley_x, 10.85)

# Shapley values
draw_conv(shapley_x + 1.8, 10.5, 1.8, 0.7, r'$\phi_i^c$' + '\nClass-level\nShapley Values', C_SHAPLEY)
add_arrow(shapley_x + 1.8, 10.85, shapley_x + 3.6, 10.85)

# Weight matrix W
draw_conv(shapley_x + 3.6, 10.5, 1.8, 0.7, r'$W \in \mathbb{R}^{C \times n}$' + '\nCategory-Teacher\nWeight Matrix', C_SHAPLEY)

# ---- Beta Pipeline ----
beta_x = 3.0
# Gradient computation (from teachers, with grad)
draw_conv(beta_x, 8.0, 1.8, 0.7, r'$g_{i,k}^{(l)}(x)$' + '\nGradient\nResponse', C_BETA)
add_curved_arrow(2.35, 9.0, beta_x, 8.35, rad=-0.5, color='#666')

# Beta table
draw_conv(beta_x + 1.8, 8.0, 1.8, 0.7, r'$\beta_{i,k}^{(l)}$' + '\nChannel\nImportance (L2)', C_BETA)
add_arrow(beta_x + 1.8, 8.35, beta_x + 3.6, 8.35)

draw_conv(beta_x + 3.6, 8.0, 1.8, 0.7, r'$\beta$ Table' + '\nPer teacher,\nper layer, per ch', C_BETA)

# ---- Joint Weight Cache ----
draw_conv(0.6, 6.0, 6.4, 1.0,
          r'Offline Cache: $w_i^c$ matrix + $\beta_{i,k}^{(l)}$ table' + '\n'
          r'Joint weight: $\lambda_{i,k}^{c,(l)} = w_i^c \cdot \beta_{i,k}^{(l)}$ (lookup by class c at runtime)',
          '#7E57C2')
add_arrow(5.4, 10.85, 3.8, 7.0)
add_arrow(5.4, 8.35, 3.8, 6.5)

# ---- D_val for teachers arrow also goes to beta ----
add_arrow(1.35, 11.5, 3.9, 8.7)

# ============================================================
# SECTION: Online (right ~2/3)
# ============================================================
rect = FancyBboxPatch((7.5, 0.3), 14.2, 12.8, boxstyle='round,pad=0.2',
                      facecolor=C_ONLINE_BG, edgecolor='#90A4AE', linewidth=1.5, alpha=0.5)
ax.add_patch(rect)
ax.text(14.6, 12.8, 'Phase 2: Online Distillation (200 epochs)', ha='center', fontsize=14,
        fontweight='bold', color='#37474F')

# ---- Teacher Networks (frozen, inference only) ----
t_online_x = 8.5
for i, (name, color) in enumerate(t_configs):
    tx = t_online_x + i * 1.5
    draw_conv(tx, 11.2, 1.2, 1.5, name, color)
    # Feature maps
    for j in range(3):
        fy = 10.5 - j * 0.6
        draw_feat_map(tx + 0.1, fy, 1.0, 0.35, None, 'white', alpha=0.3)
    # Arrow from cache to teachers
    add_arrow(4.5, 6.5, 7.2, 6.5)
    add_arrow(7.2, 6.5, t_online_x, 10.5)

# ---- Student Network (trainable) ----
student_x = 8.5
student_y = 8.5
draw_conv(student_x, student_y + 0.5, 5.0, 0.8, 'Student: MobileNetV2 (trainable)', C_STUDENT, 10)
# Feature map stages
for j in range(4):
    sx = student_x + 0.2 + j * 1.2
    draw_feat_map(sx, student_y - 0.6, 1.0, 0.4, None, C_STUDENT, alpha=0.4)
# Projection layer
draw_conv(student_x, student_y - 1.2, 5.0, 0.5, r'1x1 Conv Projection $Proj_l$', '#FF80AB', 8)

# ---- Data Input ----
draw_conv(8.5, 12.1, 2.0, 0.6, r'Training Batch $(x, y=c)$', '#546E7A', 9)
add_arrow(9.5, 12.1, 9.5, 11.2)  # to teachers
add_arrow(9.5, 12.1, student_x + 2.5, student_y + 1.3)  # to student

# ---- Logits Path ----
# Teacher logits
draw_conv(8.5, 9.7, 5.0, 0.5, r'Teacher Logits: $p_1(x), p_2(x), p_3(x), p_4(x)$', '#BBDEFB', 8)
add_arrow(t_online_x + 2.5, 11.2, t_online_x + 2.5, 10.2)

# Weighted ensemble
draw_conv(8.5, 9.0, 5.0, 0.5, r'Weighted Ensemble: $p_T(x) = \sum_i w_i^c \cdot \sigma(z_i(x)/\tau)$', C_SHAPLEY, 8)
add_arrow(11.0, 9.7, 11.0, 9.5)

# Student logits
draw_conv(student_x, 7.5, 2.5, 0.5, r'Student Logits $z_S(x)$', C_STUDENT, 8)
add_arrow(student_x + 1.25, student_y + 0.5, student_x + 1.25, 8.0)

# KL divergence
draw_conv(8.5, 6.8, 5.0, 0.5,
          r'$\mathcal{L}_{KD} = \tau^2 \cdot \text{KL}(\sigma(z_S/\tau) \| p_T(x))$', C_LOGITS, 8)
add_arrow(11.0, 9.0, 11.0, 7.3)
add_curved_arrow(student_x + 1.25, 7.5, 4.5, 7.05, rad=-0.3, color=C_LOGITS)

# ---- Feature Path ----
# Teacher features
for i, (name, color) in enumerate(t_configs):
    tx = t_online_x + i * 1.5
    draw_feat_map(tx + 0.1, 9.9, 1.0, 0.35, None, color, alpha=0.5)

# Student features for matching
draw_conv(8.5, 6.0, 2.5, 0.5, r'Student Projected Feat $\tilde{F}_S^{(l)}$', '#FF80AB', 8)
add_arrow(student_x + 1.25, student_y - 0.7, student_x + 1.25, 6.5)

# Channel-weighted MSE
draw_conv(11.5, 6.0, 3.5, 0.8,
          r'Channel-Weighted Feature Distillation' + '\n'
          r'$\mathcal{L}_{feat}^{(l)} = \sqrt{HW}\sum_{i,k}\lambda_{i,k}^{c,(l)} \cdot$' + '\n'
          r'$\quad\frac{1}{HW}\|\tilde{F}_S^{(l)}[k] - F_i^{(l)}[k]\|_2^2$',
          C_FEAT, 7)
add_arrow(11.0, 6.25, 11.5, 6.4)

# Joint weight lookup
add_arrow(4.5, 6.0, 8.5, 5.5)

# ---- Total Loss ----
draw_conv(8.5, 5.0, 6.5, 0.7,
          r'$\mathcal{L}_{total} = \mathcal{L}_{CE} + \alpha\mathcal{L}_{KD} + \beta\mathcal{L}_{feat}$'
          + r'     ($\alpha=0.9, \beta=0.5, \tau=4$)',
          C_LOSS, 9)
add_arrow(11.0, 6.8, 11.0, 5.7)
add_arrow(11.0, 6.0, 11.0, 5.7)

# CE loss
draw_conv(8.5, 3.8, 2.5, 0.5, r'$\mathcal{L}_{CE}$ (Cross-Entropy)', '#FFCDD2', 8)
add_arrow(student_x + 1.25, 7.5, student_x + 1.25, 4.3)

# ---- Backprop ----
draw_conv(8.5, 2.8, 6.5, 0.7,
          r'Backprop: Update only Student $S$ + $\{Proj_l\}$   '
          r'(Teachers frozen, Weights $W$ & $\beta$ frozen)',
          C_STUDENT, 9)
add_arrow(11.75, 5.0, 11.75, 3.5)
add_arrow(9.75, 3.8, 9.75, 3.5)

# ============================================================
# FLOW LABELS
# ============================================================
# Phase transition arrow
add_arrow(7.0, 6.5, 7.5, 6.5, color=C_HEADER, lw=3)
ax.text(7.25, 7.0, 'Lookup\nby class c', ha='center', fontsize=9,
        fontweight='bold', color=C_HEADER)

# ============================================================
# LEGEND
# ============================================================
ly = 1.8
items = [
    (C_T_RESNET, 'ResNet32x4'), (C_T_VGG, 'VGG13'),
    (C_T_WRN, 'WRN-40-2'), (C_T_SHUFFLE, 'ShuffleNetV2'),
    (C_STUDENT, 'Student (MobileNetV2)'), (C_SHAPLEY, 'Shapley Module'),
    (C_BETA, 'Beta Module'), (C_LOSS, 'Loss'),
]
for i, (color, label) in enumerate(items):
    lx = 0.3 + i * 2.6
    rect = FancyBboxPatch((lx, ly), 2.2, 0.5, boxstyle='round,pad=0.1',
                          facecolor=color, edgecolor='#333', linewidth=1)
    ax.add_patch(rect)
    ax.text(lx + 1.1, ly + 0.25, label, ha='center', va='center', fontsize=8,
            color='white' if color not in [C_FEAT] else '#333')

out_path = os.path.join(OUT, 'fig1_framework.svg')
plt.savefig(out_path, format='svg', bbox_inches='tight', facecolor='white', edgecolor='none')
plt.close()
print(f'Saved: {out_path}')
