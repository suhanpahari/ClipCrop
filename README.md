# VdoSem — Semantic Temporal Video Retrieval

**Find any moment in any video using an image, clip, or natural language.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch 2.6](https://img.shields.io/badge/PyTorch-2.6-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Models: HuggingFace](https://img.shields.io/badge/models-HuggingFace-yellow.svg)](https://huggingface.co/)

VdoSem is a **training-free** semantic video retrieval engine. Index a long video once; then query it with an image, a short clip, or a text description to retrieve the exact timestamps where that content appears — down to sub-second precision.

---

## How it works

```
                         INDEX
  ┌─────────────────────────────────────────────────────────┐
  │                                                         │
  │  Video ──► Scene Detection ──► KTS Segmentation         │
  │                                      │                  │
  │                                 Clip List               │
  │                                      │                  │
  │                        ┌─────────────┼─────────────┐    │
  │                      V-JEPA 2.1   CLIP ViT-L   DINOv2   │
  │                      (1024-d)    (768-d)      (1024-d)  │
  │                        └─────────────┼─────────────┘    │
  │                                      │                  │
  │                             Fused Embedding             │
  │                               (2816-d, L2)             │
  │                                      │                  │
  │                             FAISS HNSW Index            │
  └─────────────────────────────────────────────────────────┘

                         QUERY
  ┌─────────────────────────────────────────────────────────┐
  │                                                         │
  │  Image / Clip / Text ──► Query Encoder                  │
  │                                │                        │
  │                          ANN Search (top-50)            │
  │                                │                        │
  │                     Multi-signal Reranker               │
  │              (semantic · temporal coherence · object)   │
  │                                │                        │
  │                  Bidirectional Boundary Expansion        │
  │                                │                        │
  │                    Ranked Results + Timestamps           │
  └─────────────────────────────────────────────────────────┘
```

### Three encoders, fused

| Encoder | Model | Dim | What it captures |
|---|---|---|---|
| V-JEPA 2.1 | `facebook/vjepa2-vitl-fpc64-256` | 1024 | Spatiotemporal dynamics, motion, causality |
| CLIP | `openai/clip-vit-large-patch14` | 768 | Semantic content, text–visual alignment |
| DINOv2 | `facebook/dinov2-large` | 1024 | Object identity, fine-grained appearance |

All three embeddings are concatenated and L2-normalized into a single **2816-d** fused vector. The index uses FAISS HNSW for sub-millisecond ANN search at any scale.

---

## Demo

```
$ ./run.sh index --video demo/long_video.mp4 --output demo/index/

[build_index] Fused embedding dim: 2816 (vjepa=1024, clip=768, dino=1024)
[build_index] Segmenting video...
[build_index] 185 segments in 31.4s
[build_index] Encoding 185 clips...
[build_index] Saved index (185 clips) to demo/index/
```

```
$ ./run.sh query --index demo/index/ --image demo/query_image.jpg --top_k 5

============================================================
  Top 5 retrieval results
============================================================

  #1  [117.96s → 120.88s]  (dur: 2.92s)
       score: 0.4185  (sem=1.000  tc=0.185)
       clip_id: 33  |  long_video.mp4

  #2  [163.29s → 166.21s]  (dur: 2.92s)
       score: 0.2909  (sem=0.533  tc=0.776)
       clip_id: 48  |  long_video.mp4
  ...
```

```
$ ./run.sh query --index demo/index/ --text "bunny in a sunny meadow" --top_k 3

  #1  [169.54s → 173.54s]  (dur: 4.00s)
       score: 0.4622  (sem=1.000  tc=0.622)

  #2  [156.38s → 159.38s]  (dur: 3.00s)
       score: 0.4209  (sem=0.897  tc=0.622)

  #3  [79.96s → 82.96s]  (dur: 3.00s)
       score: 0.4058  (sem=0.764  tc=1.000)
```

> **Clip query accuracy:** querying with a clip extracted from `t=55–60s` returns `#1: [58.08s → 61.08s]` — the exact source location.

---

## Installation

### 1. Clone

```bash
git clone https://github.com/your-username/vdosem.git
cd vdosem
```

### 2. Create conda environment

```bash
conda env create -f environment.yml
conda activate vdo
```

Or with pip:

```bash
pip install -r requirements.txt
```

### 3. Download model weights

Weights are fetched automatically from HuggingFace Hub on first run (~12 GB total). To pre-download:

```bash
conda run -n vdo python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download("facebook/vjepa2-vitl-fpc64-256")
snapshot_download("openai/clip-vit-large-patch14")
snapshot_download("facebook/dinov2-large")
EOF
```

### 4. GPU note

The launcher pins to a specific GPU via `CUDA_VISIBLE_DEVICES`. Edit [run.sh](run.sh) if your setup differs:

```bash
CUDA_VISIBLE_DEVICES=0   # change to your GPU index
```

---

## Usage

### Index a video

```bash
./run.sh index --video /path/to/video.mp4 --output ./index/
```

### Query with an image

```bash
./run.sh query --index ./index/ --image /path/to/frame.jpg --top_k 5
```

### Query with a short clip

```bash
./run.sh query --index ./index/ --clip /path/to/clip.mp4 --top_k 5
```

### Query with text

```bash
./run.sh query --index ./index/ --text "two people shaking hands" --top_k 5
```

### JSON output (for scripting)

```bash
./run.sh query --index ./index/ --text "explosion" --top_k 10 --json
```

```json
[
  {
    "rank": 1,
    "start_time": 312.417,
    "end_time": 315.417,
    "duration": 3.0,
    "score": 0.5831,
    "video": "/path/to/video.mp4",
    "clip_id": 104,
    "score_breakdown": {
      "semantic": 1.0,
      "object": 0.0,
      "temporal": 0.622
    }
  }
]
```

---

## Configuration

All parameters live in [`config.yaml`](config.yaml):

```yaml
segmentation:
  method: "kts+scene"       # fixed | scene | kts | kts+scene
  scene_threshold: 27.0     # HSV histogram change threshold
  min_clip_duration: 2.0    # seconds
  max_clip_duration: 60.0

encoding:
  vjepa_model: "facebook/vjepa2-vitl-fpc64-256"
  clip_model:  "openai/clip-vit-large-patch14"
  dino_model:  "facebook/dinov2-large"
  num_frames_per_clip: 8
  device: "cuda"

retrieval:
  top_k_ann: 50             # ANN candidates before reranking
  top_k_final: 5

reranking:
  weights:
    semantic: 0.40
    temporal_coherence: 0.10
    object: 0.25            # requires use_sam2: true
    motion: 0.15            # requires use_motion: true
    jepa_predictive: 0.10
  use_sam2: false
  use_motion: false

localization:
  method: "bidirectional"   # bidirectional | none
  similarity_threshold: 0.60
  step_size: 0.5            # seconds per expansion step
  max_expansion: 30.0
```

### Segmentation methods

| Method | Description | Best for |
|---|---|---|
| `fixed` | Equal-length windows | Baseline, no GPU needed |
| `scene` | Hard cut detection (HSV) | Action footage, films |
| `kts` | Kernel Temporal Segmentation | Semantic content changes |
| `kts+scene` | Scene cuts + KTS within shots | **Recommended** |

---

## Project structure

```
vdosem/
├── pipeline.py                  # CLI entrypoint (index + query)
├── run.sh                       # Launcher with env isolation
├── config.yaml                  # All hyperparameters
│
├── segmentation/
│   ├── scene_detector.py        # HSV histogram shot detector
│   ├── kts.py                   # Kernel Temporal Segmentation (KTS)
│   ├── segmenter.py             # Orchestrates scene + KTS pipeline
│   └── video_utils.py           # Frame extraction utilities
│
├── encoders/
│   ├── clip_encoder.py          # CLIP ViT-L/14 wrapper
│   ├── dino_encoder.py          # DINOv2-Large wrapper
│   ├── vjepa_encoder.py         # V-JEPA 2.1 context encoder
│   └── fusion.py                # Concat + L2-normalize fusion
│
├── indexing/
│   ├── build_index.py           # Offline indexing pipeline
│   ├── faiss_index.py           # FAISS HNSW wrapper
│   └── metadata_store.py        # SQLite clip metadata store
│
├── retrieval/
│   ├── query_encoder.py         # Encodes image / clip / text queries
│   ├── ann_search.py            # ANN lookup → enriched candidate list
│   └── reranker.py              # Multi-signal reranker
│
├── localization/
│   └── boundary_expansion.py    # Bidirectional boundary refinement
│
└── sam2_utils/                  # Optional: SAM2 object matching
    ├── segmenter.py
    └── object_matcher.py        # Hungarian matching on DINOv2 features
```

---

## Optional: SAM2 object matching

For more precise object-level matching, install [SAM2](https://github.com/facebookresearch/segment-anything-2) and enable it in config:

```yaml
reranking:
  use_sam2: true
```

This adds Hungarian-matched DINOv2-masked features per object, improving results for queries involving specific objects or people.

---

## Performance

Tested on a single A100-80GB with Big Buck Bunny (596s, 24fps):

| Step | Time |
|---|---|
| Segmentation (KTS+scene, 185 clips) | ~31s |
| Encoding (185 clips, 3 encoders) | ~45s |
| Query (image/clip/text) | ~8s |
| ANN search (HNSW, 185 vectors) | <1ms |

Index size scales linearly with clip count. HNSW search stays sub-millisecond up to millions of clips.

---

## Acknowledgements

This project builds on:

- **[V-JEPA 2 / 2.1](https://arxiv.org/abs/2603.14482)** — Meta AI. Dense predictive self-supervised learning for video.
- **[CLIP](https://arxiv.org/abs/2103.00020)** — OpenAI. Contrastive language–image pretraining.
- **[DINOv2](https://arxiv.org/abs/2304.07193)** — Meta AI. Self-supervised vision features.
- **[FAISS](https://github.com/facebookresearch/faiss)** — Meta AI. Efficient similarity search.
- **[KTS](https://link.springer.com/chapter/10.1007/978-3-319-10590-1_3)** — Potapov et al. Kernel temporal segmentation for video summarization.

---

## License

[MIT](LICENSE) © 2025
