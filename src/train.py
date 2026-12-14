"""Training loop. The CPU reference works as is; assignments A5 and A6 add the GPU path.

Outputs are per run name so configurations never overwrite each other:
    results/<run>/history.json, checkpoints/<run>/best.pt
"""
import os, sys, argparse, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import yaml
import torch
import torch.nn as nn

from src.utils import set_seed, GpuTimer, save_json
from src.data_loader import make_loaders
from src.model import build_model
from src.preprocess_gpu import preprocess_batch_gpu
from src.prefetcher import CudaPrefetcher


def macro_f1(conf):
    """Macro-F1 from a (C, C) confusion matrix (rows: true class, columns: predicted)."""
    tp = conf.diag().float()
    fp, fn = conf.sum(0) - conf.diag(), conf.sum(1) - conf.diag()
    return (2 * tp / (2 * tp + fp + fn).clamp(min=1)).mean().item()


def run_epoch(
    model, loader, criterion, device,
    optimizer=None, conf=None, gpu_pre=None,
    scaler=None, amp=False, channels_last=False
):
    """One pass over loader. Returns (mean loss, accuracy, n_images)."""
    train = optimizer is not None
    model.train() if train else model.eval()

    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), device=device, dtype=torch.long)
    total = 0

    with torch.enable_grad() if train else torch.no_grad():
        for x, y in loader:
            y = y.to(device, non_blocking=True)

            if gpu_pre is not None:
                x = gpu_pre(x)
            else:
                x = x.to(device, non_blocking=True)

            if channels_last and device.type == "cuda":
                x = x.contiguous(memory_format=torch.channels_last)

            # Mixed precision applies to the forward pass and loss.
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(x)
                loss = criterion(logits, y)

            if train:
                optimizer.zero_grad(set_to_none=True)

                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            loss_sum += loss.detach().float() * x.size(0)
            pred = logits.argmax(1)
            correct += (pred == y).sum()

            if conf is not None:
                conf += torch.bincount(
                    y * conf.size(0) + pred,
                    minlength=conf.numel()
                ).view_as(conf)

            total += x.size(0)

    # .item() synchronizes with the GPU; doing it inside the loop
    # would force a host-GPU synchronization on every batch.
    return (
        loss_sum.item() / max(total, 1),
        correct.item() / max(total, 1),
        total
    )

def resolve_gpu_preprocess(cfg, device, override=None):
    """Enable GPU preprocessing only when requested and CUDA is available."""
    requested = cfg["preprocess"].get("gpu", False)

    if override is not None:
        requested = override

    return bool(requested) and device.type == "cuda"


def make_gpu_pre(cfg, device, augment):
    """Create a callable that preprocesses a complete batch on the GPU."""
    return lambda batch: preprocess_batch_gpu(
        batch,
        cfg,
        augment=augment,
        device=device
    )


def main(cfg_path, device_str, run=None, gpu_preprocess=None, epochs=None,
         monitor=False, out_root="results", ckpt_root="checkpoints"):
    t_start = time.perf_counter()
    cfg = yaml.safe_load(open(cfg_path))
    if epochs is not None:
        cfg["train"]["epochs"] = epochs
    run = run or os.path.splitext(os.path.basename(cfg_path))[0]
    set_seed(cfg["seed"])
    device = torch.device(device_str)
    gpu_pre_on = resolve_gpu_preprocess(cfg, device, gpu_preprocess)
    augment = bool(cfg["preprocess"].get("augment", False))
    # TODO(A6.1): amp = cfg["train"].get("amp", False) and device.type == "cuda"; create a
    #             torch.amp.GradScaler("cuda", enabled=amp) and pass both to run_epoch.
    # TODO(A6.2): read cfg["train"].get("channels_last", False); convert the model with
    #             model.to(memory_format=torch.channels_last) and pass the flag to run_epoch.
    # TODO(A6.3, optional): read cfg["train"].get("compile", False); when true on CUDA, train through
    #             torch.compile(model) but save the state_dict of the ORIGINAL model so
    #             checkpoint keys stay clean. Record the cold-epoch cost in the report.
    #             torch.compile needs Triton (Linux). On Windows skip it and say so in the report.

    gpu_pre_train = None
    gpu_pre_val = None

    if gpu_pre_on:
        gpu_pre_train = make_gpu_pre(cfg, device, augment=augment)
        gpu_pre_val = make_gpu_pre(cfg, device, augment=False)
    # TODO(A5.5): read cfg["data"].get("prefetch_gpu", False); when true on CUDA, wrap every loader
    #             in src.prefetcher.CudaPrefetcher(loader, device).

    loaders, splits = make_loaders(cfg, device.type, gpu_preprocess=gpu_pre_on, which=("train", "val"))

    prefetch_gpu = (
    bool(cfg["data"].get("prefetch_gpu", False))
    and device.type == "cuda"
    )

    print(f"[DEBUG] config path={cfg_path}")
    print(f"[DEBUG] prefetch_gpu value={repr(cfg['data'].get('prefetch_gpu', None))}")

    if prefetch_gpu:
        loaders = {
            name: CudaPrefetcher(loader, device)
            for name, loader in loaders.items()
        }

    print(f"[train] CUDA prefetch enabled={prefetch_gpu}")

    split_sizes = {k: len(v) for k, v in splits.items()}
    print(f"[train:{run}] device={device} gpu_preprocess={gpu_pre_on} "
          f"augment={augment} splits={split_sizes}", flush=True)

    model = build_model(cfg["train"]["model"], cfg["data"]["num_classes"]).to(device)
    amp = bool(cfg["train"].get("amp", False)) and device.type == "cuda"

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp
    )

    print(f"[train] AMP enabled={amp}")

    channels_last = (
    bool(cfg["train"].get("channels_last", False))
        and device.type == "cuda")

    if channels_last:
        model = model.to(memory_format=torch.channels_last)

    print(f"[train] channels_last enabled={channels_last}")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"],
                            weight_decay=cfg["train"].get("weight_decay", 0.0))
    sched = None
    if cfg["train"].get("scheduler") == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["train"]["epochs"])
    crit = nn.CrossEntropyLoss(label_smoothing=cfg["train"].get("label_smoothing", 0.0))

    ckpt_dir, out_dir = os.path.join(ckpt_root, run), os.path.join(out_root, run)
    os.makedirs(ckpt_dir, exist_ok=True)
    setup_s = time.perf_counter() - t_start

    mon = None
    if monitor:
        from benchmarks.resource_monitor import ResourceMonitor
        mon = ResourceMonitor(os.path.join(out_dir, "resources.csv")).__enter__()
    history, best_val = [], -1.0
    try:
        for epoch in range(cfg["train"]["epochs"]):
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            # A5.3, A6.1, A6.2: pass gpu_pre, scaler, amp and channels_last to both run_epoch calls
            with GpuTimer(device) as ttr:
                tr_loss, tr_acc, n_tr = run_epoch(model, loaders["train"], crit, device, opt, gpu_pre=gpu_pre_train, scaler=scaler, amp=amp, channels_last=channels_last)
            conf = torch.zeros(cfg["data"]["num_classes"], cfg["data"]["num_classes"],
                               dtype=torch.long, device=device)
            with GpuTimer(device) as tva:
                va_loss, va_acc, n_va = run_epoch(model, loaders["val"], crit, device, conf=conf, gpu_pre=gpu_pre_val, scaler=scaler, amp=amp, channels_last=channels_last)
            va_f1 = macro_f1(conf)
            if sched is not None:
                sched.step()
            peak_mb = (torch.cuda.max_memory_allocated(device) / 2**20
                       if device.type == "cuda" else None)
            history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                            "val_loss": va_loss, "val_acc": va_acc, "val_f1": va_f1,
                            "train_time_s": ttr.elapsed, "val_time_s": tva.elapsed,
                            "train_imgs_per_s": n_tr / ttr.elapsed,
                            "val_imgs_per_s": n_va / tva.elapsed,
                            "gpu_peak_mem_mb": peak_mb})
            print(f"epoch {epoch}: train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
                  f"val_acc={va_acc:.4f} val_f1={va_f1:.4f} train_time={ttr.elapsed:.2f}s "
                  f"({n_tr / ttr.elapsed:.0f} img/s)", flush=True)
            if va_acc > best_val:          # model selection on VAL only, never on test
                best_val = va_acc
                torch.save({"model": model.state_dict(), "cfg": cfg, "val_acc": va_acc,
                            "epoch": epoch}, os.path.join(ckpt_dir, "best.pt"))
    finally:
        if mon is not None:
            mon.__exit__(None, None, None)

    wall_s = time.perf_counter() - t_start
    epoch_times = [h["train_time_s"] + h["val_time_s"] for h in history]
    steady = epoch_times[1:] or epoch_times
    save_json({"run": run, "config": cfg_path, "cfg": cfg, "device": device_str,
               "gpu_preprocess": gpu_pre_on, "augment": augment, "splits": split_sizes,
               "setup_time_s": setup_s, "wall_time_s": wall_s,
               "cold_epoch_s": epoch_times[0], "steady_epoch_s": sum(steady) / len(steady),
               "best_val_acc": best_val, "history": history},
              os.path.join(out_dir, "history.json"))
    print(f"[train:{run}] best val_acc={best_val:.4f}; wall={wall_s:.1f}s; "
          f"history -> {out_dir}/history.json", flush=True)
    return history


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--run", default=None, help="output name (default: config basename)")
    ap.add_argument("--gpu-preprocess", dest="gpu_preprocess", action="store_true", default=None,
                    help="force GPU preprocessing (default: preprocess.gpu from config)")
    ap.add_argument("--cpu-preprocess", dest="gpu_preprocess", action="store_false")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--monitor", action="store_true", help="log CPU/GPU utilization")
    args = ap.parse_args()
    main(args.config, args.device, args.run, args.gpu_preprocess, args.epochs, args.monitor)
