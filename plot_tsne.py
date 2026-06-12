"""Generate Figure 4: t-SNE feature space visualization."""
import sys, os
os.environ['PATH'] = r'D:\Anaconda\envs\pytorch\Library\bin;' + os.environ.get('PATH', '')
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR100

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

PROJ_ROOT = os.path.dirname(os.path.dirname(__file__))
OUT = os.path.join(os.path.dirname(__file__), 'saved')
plt.rcParams.update({'font.family': 'Arial', 'font.size': 10})

device = torch.device('cuda')
print(f'Device: {device}')

# ---- Teachers ----
from My.teacher.params import build_teacher_with_feat
teachers = {}
for name in ['resnet32x4', 'vgg13', 'wrn_40_2', 'shufflenetv2']:
    teachers[name] = build_teacher_with_feat(name, pretrained=True).to(device).eval()
print('Teachers loaded')

# ---- Students ----
from My.train_distill import build_student
teacher_names = list(teachers.keys())

student_kd = build_student(teacher_names, num_classes=100).to(device)
cp = 'My/checkpoints/distill/ours_cat_feat/cifar100/best.pth'
student_kd.load_state_dict(torch.load(cp, map_location=device)['student'])
student_kd.eval()

student_rand = build_student(teacher_names, num_classes=100).to(device)
student_rand.eval()
print('Students ready')

# ---- Data ----
from My.dataset.cifar100 import get_cifar100_transforms
_, _, test_tf = get_cifar100_transforms()
test_set = CIFAR100(root=os.path.join(PROJ_ROOT, 'data'), train=False,
                    download=True, transform=test_tf)

np.random.seed(42)
selected = [0,10,20,30,40,50,60,70,80,90]
indices = []
for c in selected:
    ci = np.where(np.array(test_set.targets) == c)[0]
    indices.extend(np.random.choice(ci, min(30, len(ci)), replace=False).tolist())

loader = DataLoader(Subset(test_set, indices), batch_size=64, shuffle=False)

# ---- Extract ----
kd_list, rand_list, teacher_list, label_list = [], [], [], []
with torch.no_grad():
    for imgs, tgt in loader:
        imgs = imgs.to(device)
        _, ff, _, _ = student_kd(imgs, is_feat=True)
        kd_list.append(ff.squeeze(-1).squeeze(-1).cpu().numpy())
        _, rf, _, _ = student_rand(imgs, is_feat=True)
        rand_list.append(rf.squeeze(-1).squeeze(-1).cpu().numpy())
        feats, _ = teachers['resnet32x4'](imgs, is_feat=True)
        teacher_list.append(feats[-1].cpu().numpy())
        label_list.append(tgt.numpy())

kd = np.concatenate(kd_list)
rand = np.concatenate(rand_list)
teacher = np.concatenate(teacher_list)
labels = np.concatenate(label_list)
print(f'Features: kd={kd.shape} rand={rand.shape} teacher={teacher.shape}')

# ---- t-SNE ----
# t-SNE: compare KD vs random student (same 1280-dim space)
all_feats = np.concatenate([kd, rand])
print('Running t-SNE...')
tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000)
all_2d = tsne.fit_transform(all_feats)
n = kd.shape[0]
kd_2d = all_2d[:n]
rand_2d = all_2d[n:]
print('t-SNE done')

# ---- Plot ----
names = ['apple','bridge','castle','dolphin','elephant',
         'forest','girl','house','lion','maple_tree']
colors = plt.cm.tab10(np.linspace(0,1,10))

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

for ax_idx, (data, title) in enumerate([
    (rand_2d, '(a) Student — Random Initialization'),
    (kd_2d, '(b) Student — Ours-Cat+Feat (Distilled)'),
]):
    ax = axes[ax_idx]
    for i, c in enumerate(selected):
        mask = labels == c
        ax.scatter(data[mask,0], data[mask,1], c=[colors[i]], s=18,
                   label=names[i][:8], alpha=0.7, edgecolors='none')
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xlabel('t-SNE dim 1'); ax.set_ylabel('t-SNE dim 2')
    if ax_idx == 0:
        ax.legend(fontsize=7, loc='lower right', ncol=2)

fig.suptitle('Figure 4: t-SNE Feature Space Visualization (10 CIFAR-100 Classes)',
             fontsize=15, fontweight='bold')
plt.tight_layout()
out_path = os.path.join(OUT, 'fig4_tsne.svg')
plt.savefig(out_path, format='svg', bbox_inches='tight', facecolor='white')
plt.close()
print(f'Saved: {out_path}')
