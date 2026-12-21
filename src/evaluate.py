
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import yaml
import torch
import torch.nn as nn

from src.data_loader import make_loaders
from src.model import build_model
from src.preprocess_gpu import preprocess_batch_gpu


def main(checkpoint_path, device_str):
    device = torch.device(device_str)

    # Load the checkpoint and its exact training configuration
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )
    cfg = checkpoint["cfg"]

    # Recreate ONLY the test split using the original seed and fractions
    loaders, splits = make_loaders(
        cfg,
        device=device.type,
        gpu_preprocess=(device.type == "cuda" and cfg["preprocess"].get("gpu", False)),
        which=("test",)
    )

    print(f"Test images: {len(splits['test'])}")

    # Rebuild model and load the best validation checkpoint
    model = build_model(
        cfg["train"]["model"],
        cfg["data"]["num_classes"]
    ).to(device)

    model.load_state_dict(checkpoint["model"])

    channels_last = (
        bool(cfg["train"].get("channels_last", False))
        and device.type == "cuda"
    )

    if channels_last:
        model = model.to(memory_format=torch.channels_last)

    model.eval()

    # Evaluation uses the same preprocessing, but NEVER augmentation
    gpu_pre = None
    if device.type == "cuda" and cfg["preprocess"].get("gpu", False):
        gpu_pre = lambda batch: preprocess_batch_gpu(
            batch,
            cfg,
            augment=False,
            device=device
        )

    criterion = nn.CrossEntropyLoss()

    num_classes = cfg["data"]["num_classes"]
    confusion = torch.zeros(
        num_classes,
        num_classes,
        dtype=torch.long,
        device=device
    )

    loss_sum = 0.0
    total = 0
    correct = 0

    amp = bool(cfg["train"].get("amp", False)) and device.type == "cuda"

    with torch.inference_mode():
        for images, labels in loaders["test"]:
            labels = labels.to(device, non_blocking=True)

            if gpu_pre is not None:
                images = gpu_pre(images)
            else:
                images = images.to(device, non_blocking=True)

            if channels_last:
                images = images.contiguous(
                    memory_format=torch.channels_last
                )

            with torch.autocast(
                device_type=device.type,
                enabled=amp
            ):
                logits = model(images)
                loss = criterion(logits, labels)

            predictions = logits.argmax(dim=1)

            batch_size = labels.size(0)
            total += batch_size
            correct += (predictions == labels).sum().item()
            loss_sum += loss.item() * batch_size

            confusion += torch.bincount(
                labels * num_classes + predictions,
                minlength=num_classes * num_classes
            ).view(num_classes, num_classes)

    # Calculate metrics
    accuracy = correct / total
    avg_loss = loss_sum / total

    tp = confusion.diag().float()
    fp = confusion.sum(0).float() - tp
    fn = confusion.sum(1).float() - tp

    precision = tp / (tp + fp).clamp(min=1)
    recall = tp / (tp + fn).clamp(min=1)
    f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-12)

    print("\n========== FINAL TEST RESULTS ==========")
    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Best validation accuracy: {checkpoint['val_acc']:.4f}")
    print(f"Test loss: {avg_loss:.4f}")
    print(f"Test accuracy: {accuracy:.4f}")
    print(f"Macro precision: {precision.mean().item():.4f}")
    print(f"Macro recall: {recall.mean().item():.4f}")
    print(f"Macro F1: {f1.mean().item():.4f}")

    print("\nPer-class metrics:")
    for i in range(num_classes):
        print(
            f"Class {i}: "
            f"precision={precision[i].item():.4f}, "
            f"recall={recall[i].item():.4f}, "
            f"F1={f1[i].item():.4f}, "
            f"support={confusion[i].sum().item()}"
        )

    print("\nConfusion matrix (rows=true, columns=predicted):")
    print(confusion.cpu().numpy())

    # Save results separately from training history
    output_dir = os.path.join(
        "results",
        os.path.basename(os.path.dirname(checkpoint_path))
    )
    os.makedirs(output_dir, exist_ok=True)

    results = {
        "checkpoint": checkpoint_path,
        "checkpoint_epoch": checkpoint["epoch"],
        "best_val_acc": checkpoint["val_acc"],
        "test_loss": avg_loss,
        "test_accuracy": accuracy,
        "macro_precision": precision.mean().item(),
        "macro_recall": recall.mean().item(),
        "macro_f1": f1.mean().item(),
        "confusion_matrix": confusion.cpu().tolist()
    }

    output_path = os.path.join(output_dir, "test_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        import json
        json.dump(results, f, indent=2)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/benchmark_final_gpu/best.pt"
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu"
    )

    args = parser.parse_args()
    main(args.checkpoint, args.device)
