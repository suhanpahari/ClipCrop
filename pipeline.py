"""
Semantic Temporal Video Retrieval — end-to-end pipeline.

Commands:
  index  — Segment + encode a video, build FAISS index.
  query  — Query an existing index with an image or short video clip.

Usage:
  # Index
  python pipeline.py index --video /path/to/video.mp4 --output ./index/

  # Query with image
  python pipeline.py query --index ./index/ --image /path/to/query.jpg --top_k 5

  # Query with short video clip
  python pipeline.py query --index ./index/ --clip /path/to/query.mp4 --top_k 5

  # Query with text (CLIP text encoder)
  python pipeline.py query --index ./index/ --text "person entering a red building" --top_k 5
"""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import yaml
import numpy as np


# ── Helpers ──────────────────────────────────────────────────────────────────

def _load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def _load_encoders(cfg: dict):
    """Load all encoders according to config. Returns (clip_enc, dino_enc, vjepa_enc)."""
    enc_cfg = cfg.get("encoding", {})
    device = enc_cfg.get("device", "cuda")

    clip_enc = dino_enc = vjepa_enc = None

    if enc_cfg.get("use_clip", True):
        from encoders.clip_encoder import CLIPEncoder
        clip_enc = CLIPEncoder(
            model_name=enc_cfg.get("clip_model", "openai/clip-vit-large-patch14"),
            device=device,
        )

    if enc_cfg.get("use_dino", True):
        from encoders.dino_encoder import DINOEncoder
        dino_enc = DINOEncoder(
            model_name=enc_cfg.get("dino_model", "facebook/dinov2-large"),
            device=device,
        )

    if enc_cfg.get("use_vjepa", True):
        from encoders.vjepa_encoder import VJEPAEncoder
        vjepa_enc = VJEPAEncoder(
            model_name=enc_cfg.get("vjepa_model", "facebook/vjepa2-vitl-fpc64-256"),
            device=device,
            num_frames=enc_cfg.get("num_frames_per_clip", 8),
        )

    return clip_enc, dino_enc, vjepa_enc


def _load_index(index_dir: str):
    """Load FAISS index + metadata store from directory."""
    from indexing.faiss_index import FAISSIndex
    from indexing.metadata_store import MetadataStore

    index_dir = Path(index_dir)
    faiss_idx = FAISSIndex.load(str(index_dir / "index.faiss"))
    meta_store = MetadataStore(str(index_dir / "metadata.db"))
    return faiss_idx, meta_store


def _print_results(results: list[dict], json_output: bool = False):
    if json_output:
        out = [
            {
                "rank": i + 1,
                "start_time": round(r["start_time"], 3),
                "end_time": round(r["end_time"], 3),
                "duration": round(r["duration"], 3),
                "score": round(r["final_score"], 4),
                "video": r["video_path"],
                "clip_id": r["clip_id"],
                "score_breakdown": {
                    "semantic": round(r.get("score_semantic", 0), 4),
                    "object": round(r.get("score_object", 0), 4),
                    "temporal": round(r.get("score_temporal", 0), 4),
                },
            }
            for i, r in enumerate(results)
        ]
        print(json.dumps(out, indent=2))
        return

    print(f"\n{'='*60}")
    print(f"  Top {len(results)} retrieval results")
    print(f"{'='*60}")
    for i, r in enumerate(results):
        print(f"\n  #{i+1}  [{r['start_time']:.2f}s → {r['end_time']:.2f}s]"
              f"  (dur: {r['duration']:.2f}s)")
        print(f"       score: {r['final_score']:.4f}"
              f"  (sem={r.get('score_semantic',0):.3f}"
              f"  tc={r.get('score_temporal',0):.3f})")
        print(f"       clip_id: {r['clip_id']}  |  {Path(r['video_path']).name}")
    print()


# ── Index command ─────────────────────────────────────────────────────────────

def cmd_index(args, cfg: dict):
    from indexing.build_index import build_index
    build_index(args.video, args.output, cfg)
    print(f"[pipeline] Index saved to {args.output}")


# ── Query command ─────────────────────────────────────────────────────────────

def cmd_query(args, cfg: dict):
    from retrieval.query_encoder import QueryEncoder
    from retrieval.ann_search import ANNSearch
    from retrieval.reranker import rerank, RerankerWeights
    from localization.boundary_expansion import localize_candidates

    enc_cfg = cfg.get("encoding", {})
    ret_cfg = cfg.get("retrieval", {})
    rer_cfg = cfg.get("reranking", {})
    loc_cfg = cfg.get("localization", {})

    # Load encoders and index
    print("[query] Loading encoders...")
    clip_enc, dino_enc, vjepa_enc = _load_encoders(cfg)

    print("[query] Loading index...")
    faiss_idx, meta_store = _load_index(args.index)

    # Build query embedding
    qenc = QueryEncoder(
        clip_enc=clip_enc,
        dino_enc=dino_enc,
        vjepa_enc=vjepa_enc,
        num_frames=enc_cfg.get("num_frames_per_clip", 8),
        batch_size=enc_cfg.get("batch_size", 8),
    )

    query_frames = None
    if args.image:
        print(f"[query] Encoding image query: {args.image}")
        from PIL import Image
        query_frames_img = np.array(Image.open(args.image).convert("RGB"))
        query_embedding = qenc.encode_image(query_frames_img)
        # For reranking, replicate to frames
        query_frames = np.stack([query_frames_img] * enc_cfg.get("num_frames_per_clip", 8))

    elif args.clip:
        print(f"[query] Encoding video query: {args.clip}")
        from segmentation.video_utils import extract_frames_uniform
        query_frames = extract_frames_uniform(
            args.clip,
            n_frames=enc_cfg.get("num_frames_per_clip", 8),
            size=(224, 224),
        )
        query_embedding = qenc.encode_frames(query_frames)

    elif args.text:
        print(f"[query] Encoding text query: '{args.text}'")
        if clip_enc is None:
            print("[query] ERROR: Text queries require CLIP encoder.")
            sys.exit(1)
        clip_emb = clip_enc.encode_text(args.text)
        from encoders.fusion import fuse_embeddings
        # Text has no visual signal for V-JEPA or DINO — use zero vectors so
        # the fused embedding stays at the correct 2816-dim expected by the index.
        vjepa_zeros = (
            np.zeros(vjepa_enc.embed_dim, dtype=np.float32)
            if (vjepa_enc and vjepa_enc.available()) else None
        )
        dino_zeros = (
            np.zeros(dino_enc.embed_dim, dtype=np.float32)
            if dino_enc else None
        )
        query_embedding = fuse_embeddings(
            vjepa_emb=vjepa_zeros,
            clip_emb=clip_emb,
            dino_emb=dino_zeros,
        )
    else:
        print("[query] ERROR: Provide --image, --clip, or --text.")
        sys.exit(1)

    # ANN search
    k_ann = ret_cfg.get("top_k_ann", 50)
    k_final = ret_cfg.get("top_k_final", 5)
    ann = ANNSearch(faiss_idx, meta_store)
    print(f"[query] ANN search (top-{k_ann})...")
    candidates = ann.search(query_embedding, k=k_ann)
    print(f"[query] {len(candidates)} candidates retrieved.")

    # Reranking
    w_cfg = rer_cfg.get("weights", {})
    weights = RerankerWeights(
        semantic=w_cfg.get("semantic", 0.40),
        object=w_cfg.get("object", 0.25),
        motion=w_cfg.get("motion", 0.15),
        temporal_coherence=w_cfg.get("temporal_coherence", 0.10),
        jepa_predictive=w_cfg.get("jepa_predictive", 0.10),
    )

    sam2_seg = None
    if rer_cfg.get("use_sam2", False):
        from sam2_utils.segmenter import SAM2Segmenter
        sam2_seg = SAM2Segmenter(device=enc_cfg.get("device", "cuda"))

    print(f"[query] Reranking → top-{k_final}...")
    ranked = rerank(
        candidates=candidates,
        query_frames=query_frames,
        weights=weights,
        top_k=k_final,
        temporal_gap_threshold=rer_cfg.get("temporal_gap_threshold", 5.0),
        dino_enc=dino_enc,
        sam2_seg=sam2_seg,
        vjepa_enc=vjepa_enc,
        use_motion=rer_cfg.get("use_motion", False),
        use_sam2=rer_cfg.get("use_sam2", False),
    )

    # Boundary refinement
    if loc_cfg.get("method", "bidirectional") == "bidirectional" and ranked:
        video_path = ranked[0]["video_path"]
        print("[query] Refining temporal boundaries...")
        ranked = localize_candidates(
            video_path=video_path,
            candidates=ranked,
            query_embedding=query_embedding,
            clip_enc=clip_enc,
            similarity_threshold=loc_cfg.get("similarity_threshold", 0.60),
            step_size_sec=loc_cfg.get("step_size", 0.5),
            max_expansion_sec=loc_cfg.get("max_expansion", 30.0),
        )

    _print_results(ranked, json_output=getattr(args, "json", False))
    return ranked


# ── Entrypoint ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Semantic Temporal Video Retrieval",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml.")

    sub = parser.add_subparsers(dest="command")

    # index
    p_index = sub.add_parser("index", help="Index a video.")
    p_index.add_argument("--video", required=True, help="Input video path.")
    p_index.add_argument("--output", required=True, help="Output index directory.")

    # query
    p_query = sub.add_parser("query", help="Query an indexed video.")
    p_query.add_argument("--index", required=True, help="Index directory.")
    p_query.add_argument("--image", default=None, help="Query image path.")
    p_query.add_argument("--clip", default=None, help="Query video clip path.")
    p_query.add_argument("--text", default=None, help="Query text string.")
    p_query.add_argument("--top_k", type=int, default=None,
                         help="Override top_k_final from config.")
    p_query.add_argument("--json", action="store_true", help="Output results as JSON.")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    cfg = _load_config(args.config)

    # Apply CLI overrides
    if args.command == "query" and args.top_k is not None:
        cfg.setdefault("retrieval", {})["top_k_final"] = args.top_k

    if args.command == "index":
        cmd_index(args, cfg)
    elif args.command == "query":
        cmd_query(args, cfg)


if __name__ == "__main__":
    main()
