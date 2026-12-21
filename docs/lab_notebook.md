# Lab notebook

One entry per experiment. Write the prediction BEFORE you run anything. A wrong prediction with a good explanation is worth more than a right one you cannot explain.

## Entry template
## A1.3 Baseline configuration review

- **Required keys (`seed`, split fractions, `image_size`, `num_classes`)**:
  - `seed: 42`: fixes Python, NumPy, and PyTorch RNGs (`src/utils.py::set_seed`) for reproducible splits, weight initialization, and shuffling.
  - `train_frac: 0.70`, `val_frac: 0.15` (leaving `0.15` for `test`): defines the 70/15/15 dataset split (`2116 / 425 / 458` images on `data/dr_dataset`).
  - `image_size: [224, 224]` and `num_classes: 5`: match the 5 Diabetic Retinopathy severity grades and standard 224x224 CNN input resolution.
- **Patient-level split enforcement**:
  - Enforced in `src/data_loader.py` (`patient_id` extraction and grouping before splitting into `train` / `val` / `test`), verified by `tests/test_data_pipeline.py::test_split_is_patient_safe`.
- **Checkpoint selection rule and test-set isolation**:
  - In `src/train.py::main`, `checkpoints/<run>/best.pt` is overwritten only when `va_acc > best_val` (validation accuracy only). `loaders["test"]` is never loaded or touched during training; it is only evaluated in `src/evaluate.py`.
- **Keys kept identical vs keys added/varied for fair comparison**:
  - **Kept identical**: `seed`, `data.root`, `data.image_size`, `data.num_classes`, `data.train_frac`, `data.val_frac`, `preprocess` parameters (`clahe`, `circular_crop`, `normalize`, `gamma`), and training budget (`epochs`, optimizer family/base objective).
  - **Added / varied (one factor per experiment)**: `data.cache_dir` (`data/cache`), `data.prefetch_factor`, `data.prefetch_gpu`, `preprocess.gpu`, `train.model` (`resnet18`), `train.amp`, `train.channels_last`, `train.compile`.

## Entries

### A1/A2 CPU baseline stage & epoch profiling          date: 2026-12-13
Config / commit:      configs/baseline.yaml @ 037cc42
Question:             Which stage dominates CPU execution time in the uncached baseline pipeline?
Prediction:           Image loading (disk read + JPEG decode + resize) and forward/backward passes on CPU will dominate (>50% combined), while CPU OpenCV preprocessing will be secondary.
Command:              python benchmarks/profile_baseline.py
Result:               wall=147.0-148.3s (1 epoch, num_workers=0); loading (decode+resize)=85.61-86.88s (58.3-58.6%), backward=19.1-19.6%, forward=15.0-15.2%, preprocessing=4.0%; train_acc=0.2282, val_acc=0.3129, val_f1=0.2244. Stage micro-benchmark (--n 100 --repeats 3): loading=2934.53 ms (34.08 img/s), train_step=2487.38 ms (40.20 img/s), preprocessing=216.08 ms.
Prediction vs result: Confirmed: loading alone accounts for nearly 59% of total CPU wall time on epoch 0.
Explanation:          Every batch decodes JPEG files from disk and resizes them on the fly before preprocessing. By Amdahl's law, caching decoded uint8 arrays on disk is the highest-leverage first optimization.
Decision:             Keep baseline.yaml untouched as reference; implement uint8 disk memmap cache (A3.1-A3.3).

### A3 Disk uint8 memmap cache (single factor)          date: 2026-12-13
Config / commit:      configs/exp_cache.yaml @ 037cc42
Question:             How much does caching decoded/resized uint8 images in data/cache speed up CPU training?
Prediction:           Once cached, epoch train_time should drop by ~2x on reference_cnn while keeping exact numerical parity on train/val metrics.
Command:              python src/train.py --config configs/exp_cache.yaml --device cpu --epochs 1 --run exp_cache_1ep
Result:               setup_time_s=50.07s (initial cache build), train_time_s=59.08s (35.75 img/s vs ~17 img/s baseline), val_time_s=9.21s (46.14 img/s), wall_time_s=118.38s; train_loss=1.5901, train_acc=0.2282, val_acc=0.3129, val_f1=0.2244. Direct val split check: 5.78s cold build vs 1.27s warm memmap read (~4.5x faster).
Prediction vs result: Train epoch time dropped by >2.1x (from ~125.05s to 59.08s) with exact metric parity; cold run wall time includes one-time cache creation in setup_time_s.
Explanation:          Reading contiguous uint8 slices from a memory-mapped file eliminates repeated JPEG decoding and resizing overhead while preserving identical pixel values (verified by test_cache_matches_direct_decode).
Decision:             Keep data/cache memmap caching in the optimized pipeline.

### A6.6 Alternative model architecture: ResNet-18 (single factor)          date: 2026-12-13
Config / commit:      configs/exp_resnet18.yaml @ 037cc42
Question:             How does pretrained ResNet-18 compare to ReferenceCNN in accuracy and CPU throughput when changed alone?
Prediction:           ResNet-18 (11,179,077 params vs 619,077 for ReferenceCNN) will achieve substantially higher val_acc/val_f1 on epoch 0 due to ImageNet features, at the cost of slower CPU train_time.
Command:              python src/train.py --config configs/exp_resnet18.yaml --device cpu --epochs 1 --run exp_resnet18_1ep
Result:               train_time=140.48s (15 img/s), wall=206.9s (includes one-time ImageNet checkpoint download); train_loss=1.3138, train_acc=0.4134, val_acc=0.5035, val_f1=0.4901.
Prediction vs result: Confirmed: val_acc jumped from 0.3129 to 0.5035 (+19.06 pts) and val_f1 from 0.2244 to 0.4901 (+26.57 pts), while CPU train_time increased from ~125.05s to 140.48s.
Explanation:          Pretrained residual blocks extract stronger retinal representations immediately, whereas 18x more parameters increase CPU conv/backward compute per batch.
Decision:             Keep resnet18 as the justified alternative architecture and combine with warm disk cache next.

### A3 + A6.6 Warm disk cache + ResNet-18 on CPU          date: 2026-12-13
Config / commit:      configs/exp_resnet18_cache.yaml @ 037cc42
Question:             How much does a warm disk cache speed up ResNet-18 training on CPU?
Prediction:           Relative speedup will be smaller than on ReferenceCNN because ResNet-18 is compute-bound on CPU rather than I/O-bound, while metrics remain identical to exp_resnet18_1ep.
Command:              python src/train.py --config configs/exp_resnet18_cache.yaml --device cpu --epochs 1 --run exp_resnet18_cache_1ep
Result:               train_time=129.63s (16 img/s), wall=144.7s; train_loss=1.3138, train_acc=0.4134, val_acc=0.5035, val_f1=0.4901.
Prediction vs result: Confirmed: train_time improved by 10.85s (140.48s -> 129.63s) and wall dropped from 206.9s to 144.7s with identical metrics.
Explanation:          Once ResNet-18 dominates forward/backward compute on CPU, eliminating JPEG decoding removes the remaining I/O latency (~11s), illustrating Amdahl's law shifting the bottleneck from I/O to compute.
Decision:             Use warm disk cache + ResNet-18 as the primary accuracy-oriented candidate; evaluate checkpoints on the test set only after model selection is finalized.

### A5.1 DataLoader num_workers sweep with warm memmap cache          date: 2026-12-13
Config / commit:      configs/exp_cache_nw0.yaml & configs/exp_cache_nw4.yaml (vs exp_cache_1ep, nw=2) @ 037cc42
Question:             Does changing DataLoader num_workers (0, 2, 4) improve CPU training throughput once uint8 memmap cache is warm?
Prediction:           With decoded images already cached in data/cache, num_workers=0 or 2 should match or beat num_workers=4 on Windows because worker spawning/IPC overhead outweighs I/O parallelism.
Command:              python src/train.py --config configs/exp_cache_nw0.yaml --device cpu --epochs 1 --run exp_cache_nw0_1ep ; python src/train.py --config configs/exp_cache_nw4.yaml --device cpu --epochs 1 --run exp_cache_nw4_1ep
Result:               nw=0: train_time=61.15s (35 img/s), wall=68.9s; nw=2 (exp_cache_1ep): train_time=59.08s (36 img/s), wall=118.38s (initial cache build); nw=4: train_time=63.63s (33 img/s), wall=78.9s; all runs give train_acc=0.2282, val_acc=0.3129, val_f1=0.2244.
Prediction vs result: Confirmed: nw=4 is slightly slower than nw=0 (63.63s vs 61.15s) and nw=2 train_time (59.08s), with identical metrics.
Explanation:          Once JPEG decoding is removed by the memmap cache, Windows process spawning and inter-process batch transfer add overhead without speeding up CPU forward/backward passes.
Decision:             Keep num_workers modest (0 or 2) on Windows CPU runs rather than scaling to 4 workers; proceed to test-set evaluation on the selected checkpoint.

### A6.4 + A6.6 Final test-set evaluation (ResNet-18 vs ReferenceCNN)          date: 2026-12-14
Config / commit:      configs/exp_resnet18_cache.yaml & configs/exp_cache.yaml @ 037cc42
Question:             How do the selected ResNet-18 and ReferenceCNN checkpoints generalize on the held-out test set (n=458)?
Prediction:           ResNet-18 will strongly outperform ReferenceCNN on test accuracy and macro-F1, while ReferenceCNN will achieve higher CPU inference throughput.
Command:              python src/evaluate.py --config configs/exp_resnet18_cache.yaml --run exp_resnet18_cache_1ep --device cpu ; python src/evaluate.py --config configs/exp_cache.yaml --run exp_cache_1ep --device cpu
Result:               exp_resnet18_cache_1ep: acc=0.5437, macro_P=0.5555, macro_R=0.5427, macro_F1=0.5350, inference=16 img/s; exp_cache_1ep (reference_cnn): acc=0.2904, macro_P=0.2455, macro_R=0.2904, macro_F1=0.2079, inference=26 img/s.
Prediction vs result: Confirmed: ResNet-18 gains +25.33 pts in test accuracy and +32.71 pts in macro-F1 over ReferenceCNN, while ReferenceCNN is ~1.6x faster at CPU inference (26 vs 16 img/s).
Explanation:          ImageNet-pretrained residual representations generalize well to unseen patient test images even after 1 epoch, whereas ReferenceCNN is lightweight enough to run faster on CPU forward passes.
Decision:             Keep ResNet-18 + uint8 disk cache as the best-performing model; test set remains untouched for any further tuning.
