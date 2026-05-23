"""
Offline indexing pipeline: video → clip segments → embeddings → FAISS + SQLite.

Usage:
    python -m indexing.build_index \\
        --video /path/to/video.mp4 \\
        --output ./index/ \\
        --config config.yaml
"""

from __future__ import annotations
import argparse
import time
from pathlib import Path

import numpy as np
import yaml

from segmentation.segmenter import segment_video
from segmentation.video_utils import get_video_info, extract_frames_uniform
from encoders.clip_encoder import CLIPEncoder
from encoders.dino_encoder import DINOEncoder
from encoders.vjepa_encoder import VJEPAEncoder
from encoders.fusion import fuse_embeddings, fused_dim
from indexing.faiss_index import FAISSIndex
from indexing.metadata_store import MetadataStore


def build_index(
    video_path: str,
    output_dir: str,
    cfg: dict,
) -> tuple[FAISSIndex, MetadataStore]:
    """
    Index a single video.

    Returns the populated FAISSIndex and MetadataStore.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    enc_cfg = cfg.get("encoding", {})
    seg_cfg = cfg.get("segmentation", {})
    idx_cfg = cfg.get("indexing", {})
    device = enc_cfg.get("device", "cuda")
    num_frames = enc_cfg.get("num_frames_per_clip", 8)

    # ── Load encoders ────────────────────────────────────────────────────────
    print("[build_index] Loading encoders...")
    clip_enc = CLIPEncoder(model_name=enc_cfg.get("clip_model", "openai/clip-vit-large-patch14"), device=device) \
        if enc_cfg.get("use_clip", True) else None
    dino_enc = DINOEncoder(model_name=enc_cfg.get("dino_model", "facebook/dinov2-large"), device=device) \
        if enc_cfg.get("use_dino", True) else None
    vjepa_enc = VJEPAEncoder(model_name=enc_cfg.get("vjepa_model", "facebook/vjepa2-vitl-fpc64-256"), device=device) \
        if enc_cfg.get("use_vjepa", True) else None

    vjepa_dim = vjepa_enc.embed_dim if (vjepa_enc and vjepa_enc.available()) else None
    clip_dim  = clip_enc.embed_dim  if clip_enc else None
    dino_dim  = dino_enc.embed_dim  if dino_enc else None
    total_dim = fused_dim(vjepa_dim, clip_dim, dino_dim)
    print(f"[build_index] Fused embedding dim: {total_dim} "
          f"(vjepa={vjepa_dim}, clip={clip_dim}, dino={dino_dim})")

    # ── Segment video ────────────────────────────────────────────────────────
    print("[build_index] Segmenting video...")
    t0 = time.time()
    segments = segment_video(
        video_path=video_path,
        dino_encoder=dino_enc,
        method=seg_cfg.get("method", "kts+scene"),
        scene_threshold=seg_cfg.get("scene_threshold", 27.0),
        kts_n_segments=seg_cfg.get("kts_n_segments", None),
        min_clip_duration=seg_cfg.get("min_clip_duration", 2.0),
        max_clip_duration=seg_cfg.get("max_clip_duration", 60.0),
        fps_for_features=seg_cfg.get("fps_for_features", 1.0),
        device=device,
    )
    print(f"[build_index] {len(segments)} segments in {time.time()-t0:.1f}s")

    info = get_video_info(video_path)
    fps = info["fps"]

    # ── Encode clips and build index ─────────────────────────────────────────
    faiss_idx = FAISSIndex(
        dim=total_dim,
        index_type=idx_cfg.get("index_type", "hnsw"),
        hnsw_m=idx_cfg.get("hnsw_m", 32),
        hnsw_ef_construction=idx_cfg.get("hnsw_ef_construction", 200),
    )
    meta_store = MetadataStore(str(output_dir / "metadata.db"))

    embeddings_matrix = []
    batch_size = enc_cfg.get("batch_size", 8)

    print(f"[build_index] Encoding {len(segments)} clips...")
    for i, seg in enumerate(segments):
        t1 = time.time()
        frames = extract_frames_uniform(
            video_path,
            n_frames=num_frames,
            start_frame=seg["start_frame"],
            end_frame=seg["end_frame"],
            size=(224, 224),
        )

        vjepa_emb = vjepa_enc.encode_clip(frames) if (vjepa_enc and vjepa_enc.available()) else None
        clip_emb  = clip_enc.encode_clip(frames, batch_size=batch_size) if clip_enc else None
        dino_emb  = dino_enc.encode_clip(frames, batch_size=batch_size) if dino_enc else None

        fused = fuse_embeddings(vjepa_emb, clip_emb, dino_emb)
        embeddings_matrix.append(fused)

        meta_store.add_clip(
            clip_id=seg["clip_id"],
            video_path=video_path,
            start_time=seg["start_time"],
            end_time=seg["end_time"],
            duration=seg["duration"],
            start_frame=seg["start_frame"],
            end_frame=seg["end_frame"],
            keyframes=seg.get("keyframes", []),
        )

        if (i + 1) % 20 == 0 or i == len(segments) - 1:
            print(f"  [{i+1}/{len(segments)}] {time.time()-t1:.2f}s/clip")

    # Add all embeddings at once for efficiency
    embeddings_matrix = np.stack(embeddings_matrix, axis=0)
    faiss_idx.add(embeddings_matrix)

    # ── Save ─────────────────────────────────────────────────────────────────
    faiss_idx.save(str(output_dir / "index.faiss"))
    print(f"[build_index] Saved index ({len(faiss_idx)} clips) to {output_dir}")

    # Save embedding dim for later loading
    (output_dir / "index_info.yaml").write_text(
        yaml.dump({"dim": total_dim, "video_path": video_path, "n_clips": len(segments)})
    )

    return faiss_idx, meta_store


def main():
    parser = argparse.ArgumentParser(description="Index a video for semantic retrieval.")
    parser.add_argument("--video", required=True, help="Path to video file.")
    parser.add_argument("--output", required=True, help="Output directory for index files.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml.")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    build_index(args.video, args.output, cfg)


if __name__ == "__main__":
    main()
