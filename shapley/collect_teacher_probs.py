from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F

from My.dataset.Shapley_D_val import build_shapley_d_val_loader
from My.teacher import build_teacher, get_teacher_weight_path, load_teacher_checkpoint


def build_eval_teacher(name: str, map_location: str | torch.device = "cpu"):
    if name.lower() == "vgg13":
        from RepDistiller.models.vgg import vgg13_bn as repdistiller_vgg13_bn

        model = repdistiller_vgg13_bn(num_classes=100)
        state_dict = load_teacher_checkpoint(get_teacher_weight_path(name), map_location=map_location)
        model.load_state_dict(state_dict)
        return model

    return build_teacher(name, pretrained=True, map_location=map_location)


def collect_teacher_probs(models, data_loader, device):
    num_samples = len(data_loader.dataset)
    num_classes = 100
    probs_list = [torch.zeros((num_samples, num_classes), dtype=torch.float32) for _ in models]

    offset = 0
    with torch.no_grad():
        for inputs, _ in data_loader:
            inputs = inputs.to(device, non_blocking=True)
            batch_size = inputs.size(0)
            for i, model in enumerate(models):
                outputs = model(inputs)
                probs = F.softmax(outputs, dim=1).cpu()
                probs_list[i][offset : offset + batch_size] = probs
            offset += batch_size

    return probs_list


def main():
    parser = argparse.ArgumentParser(description="Collect teacher softmax predictions on D_val")
    parser.add_argument("--models", nargs="+", default=["resnet32x4", "vgg13", "wrn_40_2", "shufflenetv2"])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--output",
        type=str,
        default=str(PROJECT_ROOT / "My" / "saved" / "teacher_probs_val.pt"),
    )
    args = parser.parse_args()

    val_dataset, val_loader = build_shapley_d_val_loader(
        k_per_class=args.k,
        seed=args.seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        data_root=args.data_root,
        download=not args.no_download,
    )

    device = torch.device(args.device)
    teacher_models = []
    for name in args.models:
        model = build_eval_teacher(name, map_location="cpu")
        model = model.to(device)
        model.eval()
        teacher_models.append(model)

    teacher_probs = collect_teacher_probs(teacher_models, val_loader, device)
    val_labels = [val_dataset.dataset.targets[idx] for idx in val_dataset.indices]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "teacher_probs": teacher_probs,
            "val_labels": val_labels,
            "val_indices": list(val_dataset.indices),
            "model_names": args.models,
        },
        output_path,
    )
    print(f"Saved teacher probabilities to {output_path}")


if __name__ == "__main__":
    main()
