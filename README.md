# Curtain

**Crop a screenshot from a movie, and Curtain finds the exact frame it came from.**

**[Try it at curtain.koushikkoushik.com →](https://curtain.koushikkoushik.com)**

![A crop covering 16% of a frame from The Matrix, matched to the exact frame](docs/images/hero.jpg)

837 movies · 12.1M frames · 607.5M embeddings

## Model architecture

Curtain uses a custom **RepVGG-A0** backbone (`curtain_ml/model.py`) with a **128-D L2-normalized** projection head (5.77M deployed parameters; 25 MB checkpoint / 11 MB exported ONNX trunk).

- **Structural reparameterization:** During training, each block runs parallel `3×3` conv, `1×1` conv, and identity skip branches with BatchNorm (stage widths `48 → 48 → 96 → 192 → 512`, total stride 32). Before serving or ONNX export (`fuse_for_inference()`), all branches and BatchNorms fold algebraically into a straight chain of plain `3×3 Conv + ReLU` layers with no skip connections.
- **Shared-trunk tile indexing (`rcmindex/`):** A tight crop looks very different from its full frame, so every movie frame is indexed as **49 overlapping tiles** (a 4×4 grid stepped by half a tile) plus **1 whole-frame vector** (50 × 128-D FP16 vectors per frame). Running the trunk once on a `768×768` frame yields a `512×24×24` feature map, and custom CUDA/HIP kernels (`rcmindex/src/kernels.hip`) pool and project all 50 embeddings in one pass (~3,780 fps on an NVIDIA L40S).
- **Search & verification (`apps/server.py`, `rcmindex/search.py`):** Uploaded queries are embedded alongside overlapping crops/readings (~93 ms on CPU), looked up in an on-disk FAISS `IVF16384-PQ32` index over all 607.5M vectors, re-scored exactly against memory-mapped FP16 tile vectors, and verified with SIFT geometry alignment (with a DINOv2 ViT-B/14 scene index for non-exact stills/other angles).

## How we trained it

The active model (`repvgg-a0-v1`) was trained from scratch in BF16 on an A100-80GB (`curtain_ml/gpu_training.py`) across **787,768 frames from 838 films** (6 movies held out for validation):

- **Joint global + local InfoNCE (τ = 0.07):** Every training step combines whole-frame contrastive loss (`0.5`) and overlapping 4×4 tile contrastive loss (`0.5`), using 3-neighbour temporal hard negatives alongside in-batch negatives (`batch_size=256`, `accumulate=2`).
- **Degradation augmentations:** Positive pairs apply GPU-native random tight crops, blur, letterboxing, subtitles/overlays, compression artifacts, and strong release/web colour regrades (`web_colour=True`).
- **Clean-anchor distillation:** Alongside InfoNCE, the student is distilled (weight `4.0`) from a frozen ResNet-18 teacher (`tight-v1`). The teacher only sees the clean anchor view, pulling both clean and heavily degraded/regraded student views toward the same clean embedding space.

## Repository

```text
curtain_ml/   RepVGG/ResNet encoder, GPU augmentations, contrastive + distillation training
rcmindex/     C++/CUDA/HIP shared-trunk tile indexer, FAISS builder, search & SIFT alignment
apps/         Flask web server and search UI
```
