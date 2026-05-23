# CLAUDE.md — Semantic Temporal Video Retrieval System

> **Mission**: Build a system that takes a long video and retrieves the most semantically related
> temporal clip(s) given either a single image or a short query video clip as the query.
> Retrieval must be semantic — robust to viewpoint, lighting, scale, occlusion, motion changes.

---

## 0. What This System Is

This is **not** a frame matcher. It is a **semantic retrieval engine** operating over time.

Given:
- A long video `V` (source)
- A query `Q` — either a single image `Q_img` or a short clip `Q_vid`

Return:
```
[(start_t1, end_t1, score1), (start_t2, end_t2, score2), ...]
```

The retrieved clips should be **conceptually related** even when visually dissimilar. A query of
someone approaching a red building from the side should retrieve clips where the same building
appears from another angle, in different lighting, or with the person partially occluded.

---

## 1. System Architecture (Top-Down)

```
OFFLINE (indexing a long video V):
─────────────────────────────────────────────────────────────
V  ──► Scene Segmentation  ──► [clip_1, clip_2, ..., clip_N]
                                        │
                                        ▼
                              Multi-Encoder Embedding
                              (global + object-level)
                                        │
                                        ▼
                              FAISS Index  +  Metadata Store
                              (timestamps, segment IDs, features)

ONLINE (query Q):
─────────────────────────────────────────────────────────────
Q  ──► Query Encoder  ──► Query Embedding
                                │
                                ▼
                       FAISS ANN Search  ──► top-K candidates
                                │
                                ▼
                       Reranker
                       (motion consistency, temporal coherence,
                        object overlap, predictive JEPA features)
                                │
                                ▼
                       Return: (start_t, end_t, score, explanation)
```

---

## 2. Stage 1 — Video Chunking / Temporal Segmentation

> **Goal**: Divide the long video into semantically coherent, non-arbitrary clips.

### 2.1 Why this matters

Fixed-length windows (e.g., every 2 seconds) are the lazy baseline. They cut scenes mid-event,
create semantically incoherent chunks, and produce redundant overlapping embeddings. Use
**content-aware segmentation** instead.

### 2.2 Methods (pick one or stack them)

**Shot boundary detection (fast, low-level):**
- `PySceneDetect` with `detect-content` mode — histogram-based, frame-to-frame HSV diff.
  Good for hard cuts. Fast. Use as a first pass.
- `TransNetV2` — deep model trained on shot transitions. Better than histogram on subtle cuts.
  GitHub: `soCzech/TransNetV2`

**Semantic scene boundary detection (better for your task):**
- **Kernel Temporal Segmentation (KTS)** — unsupervised change-point detection on feature
  trajectories. Extract DINOv2 or CLIP frame embeddings at ~1 FPS → build a kernel matrix
  over frame features → KTS finds semantic change points. This gives variable-length clips
  that respect content boundaries.
  Paper: *Revisiting KTS as an Adaptive Tokenizer for Long-form Video Understanding* (Afham et al., 2023)
  GitHub: `TatsuyaShirakawa/KTS`
- **EFS (Event-Anchored Frame Selection)** — uses DINO embeddings to partition into visually
  homogeneous temporal segments (semantic events). Training-free. Plug-and-play.
  Paper: *Event-Anchored Frame Selection for Effective Long-Video Understanding* (2025)

**Recommended stack:**
```
TransNetV2 → hard shot cuts → merge short shots using KTS on CLIP/DINOv2 features
→ adaptive clips of 3–30s each
```

### 2.3 Clip Metadata

For each clip `i`, store:
```python
{
  "clip_id": int,
  "start_time": float,   # seconds
  "end_time": float,     # seconds
  "keyframes": [frame_idx, ...],  # representative frame indices
  "duration": float
}
```

---

## 3. Stage 2 — Clip Encoding (The Heart of the System)

> **Goal**: Map every clip and every possible query into the same semantic embedding space.

### 3.1 The Core Tension

CLIP-style contrastive models are strong at vision-language alignment but learn **appearance
similarity**, not **semantic continuity**. V-JEPA-style predictive models learn **abstract,
high-level, temporally coherent representations** that are robust to low-level variability.

**Your system should use both.** They are complementary.

### 3.2 Model Stack

#### A. Global Semantic Embedding — V-JEPA 2 / VL-JEPA

**V-JEPA 2** (Meta AI, 2025): Self-supervised, predicts masked video content in feature space
(not pixel space). The latent representations are:
- Spatially and temporally consistent
- Invariant to non-deterministic pixel-level details (lighting, texture noise, motion blur)
- Abstract: captures *what is happening* not *what it looks like*

Use V-JEPA as the primary video encoder for your clips. Pool patch tokens temporally to get
a clip-level embedding.

**VL-JEPA** (Dec 2025): Bridges V-JEPA 2 video encoder with language. Supports text-to-video
retrieval natively. Outperforms CLIP and SigLIP2 on 8 video retrieval datasets at 1.6B params.
If you want caption-augmented retrieval or text queries in addition to visual queries, use this.
ArXiv: `2512.10942`

**How to use for your system:**
```python
# For a clip of N frames
clip_frames: Tensor[N, C, H, W]
# V-JEPA encodes with high masking ratio in feature space
# Get CLS or mean-pooled patch features
clip_embedding: Tensor[D]  # D = 1024 or 1280 depending on ViT size
```

#### B. Dense Visual Features — DINOv2

**DINOv2** (Meta AI): Self-supervised ViT. Key properties for your task:
- **Augmentation invariance**: trained with multi-crop + geometric/photometric augmentation →
  representations invariant to viewpoint, illumination, color shifts, minor distortions
- **Semantic clustering**: patches from semantically similar content cluster tightly
- Strong for **scene change detection** and **object-level feature matching**

Use DINOv2 patch features (not just CLS) for:
1. Computing frame-level features for KTS segmentation
2. Object-level matching in the reranker (see Stage 4)
3. Coarse visual similarity fallback

Model: `dinov2-vitl14` or `dinov2-vitg14` (larger = better for retrieval robustness)

#### C. Cross-Modal Alignment — CLIP / InternVideo2

**CLIP** (OpenAI): The universal baseline. Use it for:
- Initial ANN search (its embedding space is well-studied and FAISS-friendly)
- Cross-modal alignment between image queries and video clips
- Ensemble with V-JEPA (their signals are orthogonal — CLIP sees appearance, JEPA sees semantics)

**InternVideo2** (1B or 6B): Strong video foundation model with spatiotemporal modeling.
Excels at temporal action localization, video-text alignment, and video moment retrieval.
Used as a temporal feature extractor in Grounded-VideoLLM (96 frames, 12 segments).
Use InternVideo2 features as input to a temporal grounding head (CG-DETR) for precise
boundary prediction.

### 3.3 Multi-Scale Embedding Strategy

For each clip `i`, compute and store:

```python
clip_features[i] = {
    # Global semantic (what's happening)
    "vjepa_embedding": Tensor[D_jepa],         # V-JEPA 2 pooled
    
    # Visual-semantic (what it looks like + semantics)
    "clip_embedding": Tensor[D_clip],           # CLIP mean frame pooled
    "internvideo_embedding": Tensor[D_iv],      # InternVideo2
    
    # Dense spatial (patch-level, for object matching)
    "dino_patches": Tensor[T, N_patches, D_dino],  # DINOv2 patch tokens per keyframe
    
    # Metadata
    "start_time": float,
    "end_time": float,
    "clip_id": int
}
```

**Fused embedding** for FAISS indexing:
```python
# Concatenate and L2-normalize
fused = concat([vjepa_embedding, clip_embedding, internvideo_embedding])
fused = L2_normalize(fused)  # store this in FAISS
```

Or learn a lightweight fusion MLP (see Stage 5).

### 3.4 Query Encoding

**Image query `Q_img`:**
```python
# CLIP image encoder → CLIP embedding
# DINOv2 → patch features for object matching
# V-JEPA context encoder → single-frame predictive embedding
query_embedding = fuse(clip_embed, vjepa_embed, dino_cls)
```

**Short video query `Q_vid`:**
```python
# Treat exactly like a clip — same encoding pipeline
# V-JEPA handles both images and videos natively
query_embedding = encode_clip(Q_vid)  # same function as for gallery clips
```

This cross-modal symmetry is why V-JEPA is the right backbone — it encodes images and videos
in the same representation space without special handling.

---

## 4. Stage 3 — Indexing and ANN Search

### 4.1 FAISS Index

```python
import faiss

d = fused_embedding_dim  # e.g., 2048 after fusion

# For <100k clips: exact search
index = faiss.IndexFlatIP(d)  # inner product (after L2 norm = cosine sim)

# For >100k clips: approximate
index = faiss.IndexHNSWFlat(d, 32)  # HNSW, fast and accurate

# Store
index.add(clip_embeddings_matrix)  # [N_clips, d]
faiss.write_index(index, "video_index.faiss")
```

**Metadata store** (alongside FAISS): Use SQLite or a simple JSON/pickle for
`clip_id → {start_time, end_time, video_path, keyframe_paths}`.

### 4.2 Search

```python
query_emb = encode_query(Q).reshape(1, -1)  # [1, d]
distances, indices = index.search(query_emb, k=50)  # retrieve top-50 candidates
```

Return top-K=50 candidates, then rerank to top-5.

---

## 5. Stage 4 — Reranking (Semantic Refinement)

> ANN search gives you fast retrieval but it's noisy. Reranking is where semantic precision happens.

### 5.1 Object-Level Matching via SAM 2

**SAM 2** (Meta AI, 2024): Streaming memory-attention segmentation model. Segments objects in
images and tracks them consistently across video frames. Key for your task because:
- Two clips showing the same building from different angles → SAM 2 segments the building
  in both → compare shape/structure features, not pixel values
- A partially occluded person in the query → SAM 2 isolates the person region → match against
  non-occluded instances in candidates

**How to use SAM 2 in reranker:**
```python
# For query image Q_img:
# 1. Run SAM 2 automatic mask generation → get object masks
# 2. Extract DINOv2 patch features within each mask → object_features_query

# For each candidate clip:
# 1. Run SAM 2 on keyframe(s) → object masks
# 2. Extract DINOv2 features within masks → object_features_candidate

# Score = Hungarian matching between object feature sets
# (best assignment of objects between query and candidate)
object_score = hungarian_match(object_features_query, object_features_candidate)
```

This gives you **object-aware semantic overlap** that's robust to scale, viewpoint, and occlusion.

### 5.2 Motion Consistency

For video query → video clip retrieval:
```python
# Extract optical flow (RAFT or FlowFormer) from query clip
# Extract optical flow from candidate clip
# Compare dominant motion direction/magnitude
motion_score = cosine_sim(
    aggregate_flow(query_flow),
    aggregate_flow(candidate_flow)
)
```

Or simpler: use the V-JEPA temporal difference features — the model already captures motion
as a first-class signal in its latent space.

### 5.3 Temporal Coherence Score

Prefer candidates that form a **temporally continuous region** in the source video. If
top-K candidates include clips at times [10s, 11s, 12s, 50s, 51s], the [10-12s] and
[50-51s] clusters are temporally coherent — score clusters higher than isolated clips.

```python
# Group top-K candidates by temporal proximity (< gap_threshold apart)
# Score each group by (avg semantic score * group_size_bonus)
# Return highest-scoring contiguous group
```

### 5.4 JEPA Predictive Compatibility Score (Research Direction)

**This is the open research question in your task.** Can V-JEPA's predictive ability score
how well a query "anticipates" a candidate?

Intuition: V-JEPA is trained to predict masked regions in latent space. If you use the query
as context, the model predicts what a semantically related continuation would look like in
embedding space. Candidates whose embeddings are closer to this predicted continuation should
rank higher.

```python
# Experimental — needs validation
predicted_continuation = vjepa_predictor(query_context_tokens)
jepa_score = cosine_sim(predicted_continuation, candidate_embedding)
```

### 5.5 Final Reranking Score

```python
final_score = (
    λ1 * semantic_score       # ANN cosine sim (CLIP + V-JEPA fused)
  + λ2 * object_score         # SAM2 object-level matching
  + λ3 * motion_score         # Optical flow / JEPA temporal
  + λ4 * temporal_coherence   # Cluster bonus
  + λ5 * jepa_predictive      # JEPA compatibility (experimental)
)
# λ values: start with [0.4, 0.25, 0.15, 0.1, 0.1], tune empirically
```

---

## 6. Stage 5 — Precise Temporal Boundary Localization

> Reranking gives you the right clip. Boundary localization gives you exact (start_t, end_t).

### 6.1 Coarse → Fine

**Coarse**: Your KTS segments already provide initial boundaries.

**Fine**: Run a temporal grounding head on the winning candidate region:
- Use **CG-DETR** (Moment-DETR variant) with InternVideo2 features as input
- Input: query embedding + candidate segment features
- Output: refined (start_t, end_t) within the candidate window

Alternatively, use the **GRAB** approach (Lightweight Moment Retrieval, CVPR 2025):
1. Select pivot keyframe from top candidate
2. Run adaptive bidirectional temporal search from pivot
3. Expand left/right while semantic similarity stays above threshold

```python
def bidirectional_expand(pivot_time, threshold=0.6):
    start = pivot_time
    end = pivot_time
    while sim(embed(frame(start - Δt)), query_embed) > threshold:
        start -= Δt
    while sim(embed(frame(end + Δt)), query_embed) > threshold:
        end += Δt
    return start, end
```

---

## 7. Research Directions to Explore

### 7.1 JEPA vs Contrastive for Semantic Retrieval

**Central hypothesis**: V-JEPA predictive embeddings capture semantic continuity that contrastive
models (CLIP) miss. A query of "person entering a building" should retrieve "person approaching
a vehicle" in a V-JEPA space because both encode the same abstract trajectory/interaction.

**How to test**:
- Encode query set with V-JEPA only, CLIP only, and fused
- Compare retrieved clips for semantic diversity vs relevance
- Build a small annotated test set of "semantically related but visually different" pairs
- Measure: recall at different similarity thresholds, not just visual matching metrics

### 7.2 Object Graph Matching

Replace raw object feature matching with **scene graph comparison**:
- Detect objects with a detector (YOLO-World or Grounding DINO for open-vocabulary)
- Build relationships: [person → near → door], [car → parked → building]
- Match scene graphs, not just object features
- Related work: structured scene representations for retrieval

### 7.3 Adaptive Query Representation

Single images are ambiguous. A photo of a red building could be querying:
- The building's location
- An event that happened there
- A specific time of day

Use an LLM/VLM (VL-JEPA or LLaVA) to generate multiple textual interpretations of the
query, embed each, and retrieve for all interpretations → ensemble results. This is
**query expansion** via multimodal captioning.

### 7.4 Uncertainty Estimation

Not all retrieval results are equally trustworthy. Sources of uncertainty:
- Query is visually ambiguous (multiple valid interpretations)
- Candidate clips have high variance in semantic content
- Embedding space boundary (query is far from any training distribution)

Use **temperature scaling** on similarity scores, or ensemble multiple encoders and use
**disagreement** as an uncertainty proxy.

### 7.5 Learning a Joint Embedding Space (If You Want to Train)

If you want to go beyond frozen pretrained models:

**Triplet / Contrastive training:**
```
Anchor: query image/clip
Positive: semantically related clip (same event, different viewpoint)
Negative: visually similar but semantically unrelated clip (hard negatives)
Loss: InfoNCE / NT-Xent
```

Hard negative mining is critical — easy negatives (random clips) teach the model nothing.

**Data augmentation for semantic robustness:**
- Random crop / zoom (scale invariance)
- Color jitter, grayscale (lighting invariance)
- Horizontal flip (viewpoint invariance)
- Random masking (occlusion invariance) — this is exactly what V-JEPA uses during training

---

## 8. Implementation Plan (Concrete Steps)

### Phase 1: Baseline Pipeline (Get Something Running)

```
[Week 1-2]
1. Video ingestion: given video file → extract frames with ffmpeg/decord
2. KTS segmentation using DINOv2 frame features → get clip boundaries
3. CLIP embedding of each clip (mean frame pooling)
4. FAISS flat index
5. CLIP query encoding (image or mean frame of short video)
6. Top-K retrieval → return timestamps
→ Baseline: semantic CLIP retrieval with scene-aware chunking
```

### Phase 2: V-JEPA Integration

```
[Week 3-4]
1. Add V-JEPA 2 clip encoding (use HuggingFace or Meta's official weights)
2. Fuse CLIP + V-JEPA embeddings
3. Compare: CLIP-only vs V-JEPA-only vs fused on your test cases
4. Add InternVideo2 encoding for motion-aware features
```

### Phase 3: Reranking

```
[Week 5-6]
1. Add SAM 2 object segmentation on query + top-K candidates
2. DINOv2 patch-level object feature extraction
3. Hungarian matching for object-level similarity
4. Temporal coherence grouping
5. Weighted reranking
```

### Phase 4: Boundary Refinement + Experiments

```
[Week 7-8]
1. Bidirectional temporal expansion for precise boundaries
2. Test JEPA predictive compatibility hypothesis
3. Ablation: which components matter most
4. Query expansion via VL-JEPA captioning
```

---

## 9. Key Models — What to Use and Where

| Component | Model | Why |
|-----------|-------|-----|
| Scene segmentation | KTS + TransNetV2 + DINOv2 | Semantic-aware, unsupervised |
| Global video embedding | V-JEPA 2 (ViT-L or ViT-H) | Abstract, temporally coherent, robust |
| Cross-modal alignment | CLIP ViT-L/14 | Universal, FAISS-compatible |
| Temporal video features | InternVideo2-1B | Strong spatiotemporal modeling |
| Dense spatial features | DINOv2 ViT-L/14 | Viewpoint/lighting invariant patches |
| Object segmentation | SAM 2 (Hiera-L) | Streaming memory, video-native |
| Cross-modal VLM | VL-JEPA | V-JEPA + language, retrieval-native |
| ANN index | FAISS (HNSW or Flat) | Fast, well-tested |
| Boundary localization | Bidirectional expansion or CG-DETR | Precise start/end |

---

## 10. Key Papers (Read These)

### Must-Read

1. **V-JEPA 2** — Assran et al., 2025. Predictive video representation learning.
   `arxiv.org/abs/2506.xxxxx` (check Meta AI blog)

2. **VL-JEPA** — Chen et al., Dec 2025. `arxiv: 2512.10942`
   Joint embedding + language. Outperforms CLIP/SigLIP2 on video retrieval.

3. **InternVideo2** — Wang et al., 2024. `arxiv: 2403.15377`
   Scaling video foundation models. State-of-art on temporal grounding benchmarks.

4. **SAM 2** — Ravi et al., 2024. `arxiv: 2408.00714`
   Streaming memory segmentation for images and video.

5. **DINOv2** — Oquab et al., 2023. `arxiv: 2304.07193`
   Robust, viewpoint-invariant features without supervision.

6. **KTS (Revisited)** — Afham et al., 2023. `arxiv: 2309.11569`
   Adaptive tokenizer for long-form video using kernel temporal segmentation.

### Important Related Work

7. **Composed Video Retrieval (CoVR)** — Thawakar et al., 2024. `arxiv: 2403.16997`
   Vision + language query for video retrieval. Close to your image→video task.

8. **HUD (Composed Video Retrieval)** — 2025. `arxiv: 2512.02792`
   Hierarchical uncertainty-aware disambiguation for CVR.

9. **GRAB** — Nguyen-Nhu et al., CVPR 2025.
   Lightweight moment retrieval with global reranking + adaptive bidirectional search.

10. **OneClip-RAG** — 2025. `arxiv: 2512.08410`
    Query-guided video chunking + cross-modal retrieval for long video understanding.

11. **ConTra** — Fragomeni et al., 2022. `arxiv: 2210.04341`
    Context transformer for cross-modal clip retrieval from long videos.

12. **Video Temporal Grounding Survey with MLLMs** — 2025. `arxiv: 2508.10922`
    Comprehensive survey covering VTG tasks: MR, DVC, HD, TGVQA.

---

## 11. Codebase Structure (Suggested)

```
semantic_video_retrieval/
├── CLAUDE.md                    ← this file
│
├── segmentation/
│   ├── kts.py                   # Kernel Temporal Segmentation
│   ├── transnet.py              # TransNetV2 wrapper
│   └── scene_detector.py        # Main segmentation pipeline
│
├── encoders/
│   ├── vjepa_encoder.py         # V-JEPA 2 clip encoder
│   ├── clip_encoder.py          # CLIP image/video encoder
│   ├── dino_encoder.py          # DINOv2 patch + CLS features
│   └── internvideo_encoder.py   # InternVideo2 encoder
│
├── indexing/
│   ├── build_index.py           # Offline: encode + index all clips
│   ├── faiss_index.py           # FAISS wrapper
│   └── metadata_store.py        # SQLite/JSON metadata
│
├── retrieval/
│   ├── query_encoder.py         # Encode image or video query
│   ├── ann_search.py            # FAISS search → top-K
│   └── reranker.py              # Object matching, motion, temporal coherence
│
├── localization/
│   ├── boundary_expansion.py    # Bidirectional temporal expansion
│   └── cgdetr.py                # (Optional) fine-grained grounding head
│
├── sam2_utils/
│   ├── segmenter.py             # SAM 2 wrapper for object masks
│   └── object_matcher.py        # Hungarian matching on object features
│
├── pipeline.py                  # End-to-end: index video + run query
└── config.yaml                  # All hyperparameters
```

---

## 12. Configuration Defaults

```yaml
# config.yaml

segmentation:
  method: "kts+transnet"       # "fixed", "transnet", "kts", "kts+transnet"
  kts_n_segments: null         # null = auto
  transnet_threshold: 0.5
  min_clip_duration: 2.0       # seconds
  max_clip_duration: 60.0      # seconds
  fps_for_features: 1.0        # 1 FPS for KTS feature extraction

encoding:
  vjepa_model: "vjepa2-vitl"
  clip_model: "ViT-L/14"
  dino_model: "dinov2-vitl14"
  internvideo_model: "internvideo2-1b"
  device: "cuda"
  batch_size: 8
  num_frames_per_clip: 8       # frames sampled from each clip for encoding

indexing:
  fusion: "concat_normalize"   # or "mlp_fusion" if trained
  index_type: "hnsw"           # "flat" for <10k clips, "hnsw" for larger
  hnsw_m: 32

retrieval:
  top_k_ann: 50                # candidates from ANN
  top_k_final: 5               # returned after reranking

reranking:
  weights:
    semantic: 0.40
    object: 0.25
    motion: 0.15
    temporal_coherence: 0.10
    jepa_predictive: 0.10
  use_sam2: true
  use_motion: true             # requires optical flow extraction
  temporal_gap_threshold: 5.0  # seconds, for grouping adjacent candidates

localization:
  method: "bidirectional"      # "bidirectional" or "cgdetr"
  similarity_threshold: 0.60
  step_size: 0.5               # seconds, expansion step
```

---

## 13. Key Failure Modes to Watch For

1. **Over-segmentation**: KTS splits clips too finely → many tiny clips → noisy embeddings.
   Fix: enforce `min_clip_duration`.

2. **Modality collapse in fusion**: CLIP dominates fused embedding → V-JEPA signal drowned out.
   Fix: normalize each modality independently before fusion; check PCA of fused space.

3. **SAM 2 over-masks**: On complex frames, SAM 2 produces hundreds of masks.
   Fix: filter by mask area (ignore tiny/huge masks), keep top-5 by mask score.

4. **Temporal boundary drift**: Bidirectional expansion expands too far on scenes with
   slow semantic change.
   Fix: also constrain by shot boundary (from TransNetV2) — don't cross hard cuts.

5. **Query-gallery domain gap**: Image query is stylistically different from video frame
   (e.g., query is a painting or sketch).
   Fix: DINOv2 is the most robust to domain shift here; weight it more for out-of-domain queries.

6. **V-JEPA feature collapse**: If using V-JEPA without its teacher target (EMA), embeddings
   may collapse.
   Fix: always use the official pretrained weights; don't fine-tune without proper collapse prevention.

---

## 14. The Open Research Question

> "Can a retrieval system learn semantic continuity rather than appearance similarity?"

Your system is designed to test this. The key experiment:

**Build a test set** of (query, positive_clip, hard_negative_clip) where:
- `positive_clip` is semantically related but visually different (different angle, lighting)
- `hard_negative_clip` is visually similar but semantically unrelated (same building, different event)

**Run ablations**:
- CLIP only → likely retrieves `hard_negative` (appearance bias)
- V-JEPA only → hypothesis: better at retrieving `positive`
- Fused → should get the best of both

**The answer** will tell you exactly how much the JEPA-style predictive embedding helps over
pure contrastive learning for *semantic* retrieval. This is publishable if it holds.

---

## 15. Quick Start Commands

```bash
# Install core deps
pip install torch torchvision faiss-gpu decord opencv-python
pip install git+https://github.com/facebookresearch/segment-anything-2.git
pip install git+https://github.com/soCzech/TransNetV2.git
pip install transformers  # for CLIP, DINOv2, InternVideo2

# Index a video
python pipeline.py index --video /path/to/video.mp4 --output ./index/

# Query with image
python pipeline.py query --index ./index/ --image /path/to/query.jpg --top_k 5

# Query with short clip
python pipeline.py query --index ./index/ --clip /path/to/query.mp4 --top_k 5
```

---

*Last updated: May 2026. Models and papers are current as of this date.*
*Check `emergentmind.com` for V-JEPA 2, VL-JEPA, and SAM 2 latest developments.*