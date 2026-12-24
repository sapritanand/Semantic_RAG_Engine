"""Diagnostic script for investigating RAG retrieval, chunking, and generation.

Covers Phases 1-3 without modifying any existing source files:
  - Phase 1: Dense top-10, BM25 top-10, RRF fused top-10, final top-k_final
             chunks passed to the LLM, and LLM answer (if API key configured).
             Saves raw JSON per question to results/diagnose_<n>.json.
  - Phase 2: Full-corpus keyword search for Q2 ("Hallucination", "Limitations of LLMs")
             and Q3 ("IndexFlatIP"), reporting ranks in top-50 dense, BM25, and fused.
  - Phase 3: Chunk inspection around "Limitations of LLMs" in 01_transformers_and_llms.md
             and token-length distribution across all indexed chunks vs max_seq_length.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
from pathlib import Path

# Ensure offline HF cache works when no network is available
os.environ.setdefault("HF_HUB_OFFLINE", "1")

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import get_settings
from app.models import QueryRequest
from app.pipeline import RAGPipeline
from app.rag.embeddings import EmbeddingIndex
from app.rag.retrieval import HybridRetriever


QUESTIONS = [
    (1, "good", "What are the three phases of a RAG pipeline?"),
    (2, "weak", "What are common limitations of large language models?"),
    (3, "weak", "What is FAISS and what index type is best for small corpora?"),
    (4, "good", "How does the self-attention mechanism work?"),
    (5, "good", "What is cosine similarity and why is it used for embeddings?"),
]


def _token_count(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=True, truncation=False))


def _format_hit(rank: int, chunk, score: float, tokenizer) -> dict:
    return {
        "rank": rank,
        "chunk_id": chunk.chunk_id,
        "source": chunk.source,
        "score": round(float(score), 6),
        "word_count": len(chunk.content.split()),
        "token_count": _token_count(tokenizer, chunk.content),
        "preview_200": chunk.content[:200],
    }


def _find_rank(target_chunk, ranked_list) -> int | None:
    for idx, (c, _) in enumerate(ranked_list, start=1):
        if c.source == target_chunk.source and c.chunk_id == target_chunk.chunk_id and c.content == target_chunk.content:
            return idx
    return None


async def run_phase1(
    emb_index: EmbeddingIndex,
    retriever: HybridRetriever,
    pipeline: RAGPipeline,
    settings,
    results_dir: Path,
    only_nums: set[int] | None = None,
) -> dict[int, dict]:
    tokenizer = emb_index.model.tokenizer
    has_key = bool(
        settings.openrouter_api_key
        and settings.openrouter_api_key != "your_openrouter_api_key_here"
    )

    per_q_data: dict[int, dict] = {}
    print("=" * 80)
    print("PHASE 1: REPRODUCING QUESTIONS")
    print("=" * 80)

    selected = [q for q in QUESTIONS if only_nums is None or q[0] in only_nums]
    for q_num, label, question in selected:
        dense_10 = emb_index.search(question, top_k=10)
        bm25_10 = retriever._bm25_search(question, top_k=10)

        # Production RRF uses top_k_dense=5, top_k_sparse=5
        dense_prod = emb_index.search(question, top_k=settings.top_k_dense)
        bm25_prod = retriever._bm25_search(question, top_k=settings.top_k_sparse)
        fused_prod_raw = retriever._rrf_fuse(dense_prod, bm25_prod)
        if fused_prod_raw and fused_prod_raw[0][1] > 0:
            max_s = fused_prod_raw[0][1]
            fused_prod_norm = [(c, s / max_s) for c, s in fused_prod_raw]
        else:
            fused_prod_norm = fused_prod_raw

        # Also compute fused top-10 from dense_10 + bm25_10 for comparison
        fused_10_raw = retriever._rrf_fuse(dense_10, bm25_10)
        if fused_10_raw and fused_10_raw[0][1] > 0:
            max_s10 = fused_10_raw[0][1]
            fused_10_norm = [(c, s / max_s10) for c, s in fused_10_raw]
        else:
            fused_10_norm = fused_10_raw

        final_chunks = retriever.retrieve(
            question,
            top_k_dense=settings.top_k_dense,
            top_k_sparse=settings.top_k_sparse,
            top_k_final=settings.top_k_final,
        )

        top_raw_dense = dense_10[0][1] if dense_10 else 0.0
        if has_key:
            try:
                resp = await pipeline.query(QueryRequest(question=question, top_k=settings.top_k_final))
                if hasattr(resp, "answer"):
                    answer = resp.answer
                    model_used = resp.model_used
                    routing_tier = resp.routing_tier
                    rejected = False
                else:
                    answer = f"[REJECTED: {resp.reason}] {resp.message}"
                    model_used = None
                    routing_tier = None
                    rejected = True
            except Exception as exc:
                answer = f"[ERROR calling OpenRouter: {exc}]"
                model_used = None
                routing_tier = None
                rejected = False
        else:
            answer = "[SKIPPED: OPENROUTER_API_KEY not configured in .env or environment]"
            model_used = None
            routing_tier = None
            rejected = False

        record = {
            "question_num": q_num,
            "label": label,
            "question": question,
            "top_raw_dense_score": round(float(top_raw_dense), 6),
            "domain_threshold": settings.domain_similarity_threshold,
            "dense_top10": [_format_hit(i, c, s, tokenizer) for i, (c, s) in enumerate(dense_10, 1)],
            "bm25_top10": [_format_hit(i, c, s, tokenizer) for i, (c, s) in enumerate(bm25_10, 1)],
            "fused_production_top10": [
                _format_hit(i, c, s, tokenizer) for i, (c, s) in enumerate(fused_prod_norm[:10], 1)
            ],
            "fused_from_top10_inputs_top10": [
                _format_hit(i, c, s, tokenizer) for i, (c, s) in enumerate(fused_10_norm[:10], 1)
            ],
            "final_chunks_passed_to_llm": [
                {
                    "rank": i,
                    "chunk_id": c.chunk_id,
                    "source": c.source,
                    "norm_rrf_score": round(float(s), 6),
                    "word_count": len(c.content.split()),
                    "token_count": _token_count(tokenizer, c.content),
                    "full_text": c.content,
                }
                for i, (c, s) in enumerate(final_chunks, 1)
            ],
            "answer": answer,
            "model_used": model_used,
            "routing_tier": routing_tier,
            "rejected": rejected,
        }
        per_q_data[q_num] = record

        out_file = results_dir / f"diagnose_{q_num}.json"
        out_file.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

        print(f"\n--- Q{q_num} ({label}): {question} ---")
        print(f"Top raw dense score: {top_raw_dense:.4f} (threshold: {settings.domain_similarity_threshold})")

        print("\n[a] Dense Top-10:")
        for h in record["dense_top10"]:
            print(f"  #{h['rank']:02d} chunk_id={h['chunk_id']:02d} src={h['source']} score={h['score']:.4f} | {h['preview_200']!r}")

        print("\n[b] BM25 Top-10:")
        for h in record["bm25_top10"]:
            print(f"  #{h['rank']:02d} chunk_id={h['chunk_id']:02d} src={h['source']} score={h['score']:.4f} | {h['preview_200']!r}")

        print("\n[c] Fused Top-10 (from production k_dense=5, k_sparse=5):")
        for h in record["fused_production_top10"]:
            print(f"  #{h['rank']:02d} chunk_id={h['chunk_id']:02d} src={h['source']} score={h['score']:.4f} | {h['preview_200']!r}")

        print(f"\n[d] Exact final chunks passed to LLM (top_k_final={settings.top_k_final}):")
        for fc in record["final_chunks_passed_to_llm"]:
            print(f"  --- Final #{fc['rank']} (chunk_id={fc['chunk_id']}, src={fc['source']}, score={fc['norm_rrf_score']:.4f}, words={fc['word_count']}, tokens={fc['token_count']}) ---")
            print(fc["full_text"])

        print(f"\n[e] Exact answer returned (model={model_used}, tier={routing_tier}):")
        print(answer)
        print(f"Saved -> {out_file}")

    return per_q_data


def run_phase2(
    emb_index: EmbeddingIndex,
    retriever: HybridRetriever,
    settings,
    results_dir: Path,
) -> dict:
    tokenizer = emb_index.model.tokenizer
    all_chunks = emb_index._chunks

    print("\n" + "=" * 80)
    print("PHASE 2: IS THE ANSWER IN THE KNOWLEDGE BASE?")
    print("=" * 80)

    searches = [
        (2, "What are common limitations of large language models?", ["Hallucination", "Limitations of LLMs"]),
        (3, "What is FAISS and what index type is best for small corpora?", ["IndexFlatIP"]),
    ]

    phase2_out = {}
    for q_num, question, terms in searches:
        dense_50 = emb_index.search(question, top_k=50)
        bm25_50 = retriever._bm25_search(question, top_k=50)
        fused_50 = retriever._rrf_fuse(dense_50, bm25_50)[:50]

        dense_prod = emb_index.search(question, top_k=settings.top_k_dense)
        bm25_prod = retriever._bm25_search(question, top_k=settings.top_k_sparse)
        fused_prod = retriever._rrf_fuse(dense_prod, bm25_prod)

        print(f"\n--- Q{q_num}: {question} ---")
        q_hits = {}
        for term in terms:
            hits = []
            for global_idx, c in enumerate(all_chunks):
                if term.lower() in c.content.lower():
                    r_dense = _find_rank(c, dense_50)
                    r_bm25 = _find_rank(c, bm25_50)
                    r_fused50 = _find_rank(c, fused_50)
                    r_fused_prod = _find_rank(c, fused_prod)
                    hit_info = {
                        "global_index": global_idx,
                        "chunk_id": c.chunk_id,
                        "source": c.source,
                        "word_count": len(c.content.split()),
                        "token_count": _token_count(tokenizer, c.content),
                        "dense_rank_top50": r_dense if r_dense is not None else "ABSENT_FROM_TOP_50",
                        "bm25_rank_top50": r_bm25 if r_bm25 is not None else "ABSENT_FROM_TOP_50",
                        "fused_rank_top50": r_fused50 if r_fused50 is not None else "ABSENT_FROM_TOP_50",
                        "fused_rank_production": r_fused_prod if r_fused_prod is not None else "ABSENT_FROM_PROD_FUSED",
                        "full_text": c.content,
                    }
                    hits.append(hit_info)
                    print(
                        f"\n  Term={term!r} | global_idx={global_idx} chunk_id={c.chunk_id} "
                        f"src={c.source} words={hit_info['word_count']} tokens={hit_info['token_count']}"
                    )
                    print(
                        f"  Ranks -> dense(top50)={hit_info['dense_rank_top50']}, "
                        f"bm25(top50)={hit_info['bm25_rank_top50']}, "
                        f"fused(top50)={hit_info['fused_rank_top50']}, "
                        f"fused(prod k=5)={hit_info['fused_rank_production']}"
                    )
                    print(f"  Full text:\n{c.content}")
            q_hits[term] = hits
        phase2_out[f"Q{q_num}"] = q_hits

    out_file = results_dir / "phase2_kb_search.json"
    out_file.write_text(json.dumps(phase2_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {out_file}")
    return phase2_out


def run_phase3(emb_index: EmbeddingIndex, results_dir: Path) -> dict:
    tokenizer = emb_index.model.tokenizer
    all_chunks = emb_index._chunks
    max_seq = emb_index.model.max_seq_length

    print("\n" + "=" * 80)
    print("PHASE 3: CHUNK INSPECTION & TOKEN LENGTH DISTRIBUTION")
    print("=" * 80)

    doc1_chunks = [c for c in all_chunks if c.source == "01_transformers_and_llms.md"]
    target_indices = [
        i for i, c in enumerate(doc1_chunks)
        if "limitations of llms" in c.content.lower() or "hallucination" in c.content.lower()
    ]
    if target_indices:
        lo = max(0, min(target_indices) - 1)
        hi = min(len(doc1_chunks) - 1, max(target_indices) + 1)
    else:
        lo, hi = 0, len(doc1_chunks) - 1

    print(f"\nChunks around 'Limitations of LLMs' in 01_transformers_and_llms.md (chunk_id {lo}..{hi}):")
    inspected_chunks = []
    for i in range(lo, hi + 1):
        c = doc1_chunks[i]
        wc = len(c.content.split())
        tc = _token_count(tokenizer, c.content)
        info = {
            "chunk_id": c.chunk_id,
            "source": c.source,
            "word_count": wc,
            "token_count": tc,
            "char_count": len(c.content),
            "exceeds_max_seq_length": tc > max_seq,
            "full_text": c.content,
        }
        inspected_chunks.append(info)
        print(f"\n  --- chunk_id={c.chunk_id} | words={wc} | tokens={tc} | chars={len(c.content)} ---")
        print(c.content)

    # Token length distribution across the whole index
    token_counts = []
    word_counts = []
    exceeding = []
    for global_idx, c in enumerate(all_chunks):
        tc = _token_count(tokenizer, c.content)
        wc = len(c.content.split())
        token_counts.append(tc)
        word_counts.append(wc)
        if tc > max_seq:
            exceeding.append({
                "global_index": global_idx,
                "chunk_id": c.chunk_id,
                "source": c.source,
                "word_count": wc,
                "token_count": tc,
                "preview_120": c.content[:120],
            })

    sorted_tc = sorted(token_counts)
    n = len(sorted_tc)
    dist = {
        "total_chunks": n,
        "model_max_seq_length": max_seq,
        "token_min": sorted_tc[0] if n else 0,
        "token_max": sorted_tc[-1] if n else 0,
        "token_mean": round(statistics.mean(sorted_tc), 2) if n else 0,
        "token_median_p50": statistics.median(sorted_tc) if n else 0,
        "token_p90": sorted_tc[int(0.90 * (n - 1))] if n else 0,
        "token_p95": sorted_tc[int(0.95 * (n - 1))] if n else 0,
        "word_min": min(word_counts) if n else 0,
        "word_max": max(word_counts) if n else 0,
        "word_mean": round(statistics.mean(word_counts), 2) if n else 0,
        "exceeding_max_seq_length_count": len(exceeding),
        "exceeding_max_seq_length_pct": round(100.0 * len(exceeding) / n, 2) if n else 0.0,
        "buckets": {
            "<=64": sum(1 for t in sorted_tc if t <= 64),
            "65-128": sum(1 for t in sorted_tc if 65 <= t <= 128),
            "129-192": sum(1 for t in sorted_tc if 129 <= t <= 192),
            "193-256": sum(1 for t in sorted_tc if 193 <= t <= 256),
            ">256": sum(1 for t in sorted_tc if t > 256),
        },
        "exceeding_chunks": exceeding,
    }

    print("\nToken length distribution across whole index:")
    for k, v in dist.items():
        if k != "exceeding_chunks":
            print(f"  {k}: {v}")

    phase3_out = {
        "inspected_chunks_01_transformers": inspected_chunks,
        "distribution": dist,
    }
    out_file = results_dir / "phase3_chunk_inspection.json"
    out_file.write_text(json.dumps(phase3_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {out_file}")
    return phase3_out


async def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose RAG retrieval and generation.")
    parser.add_argument(
        "--only",
        type=int,
        nargs="+",
        default=[1, 2, 3],
        help="Question numbers to run in Phase 1 (default: 1 2 3)",
    )
    parser.add_argument(
        "--skip-phase23",
        action="store_true",
        help="Skip Phase 2 and Phase 3 (useful when diagnosing Q4/Q5)",
    )
    args = parser.parse_args()

    settings = get_settings()
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    pipeline = RAGPipeline(settings)
    pipeline.load()
    if not pipeline.is_ready:
        print("ERROR: Index is not ready. Run scripts/ingest.py first.")
        sys.exit(1)

    await run_phase1(
        pipeline._emb_index,
        pipeline._retriever,
        pipeline,
        settings,
        results_dir,
        only_nums=set(args.only),
    )
    if not args.skip_phase23:
        run_phase2(pipeline._emb_index, pipeline._retriever, settings, results_dir)
        run_phase3(pipeline._emb_index, results_dir)


if __name__ == "__main__":
    asyncio.run(main())
