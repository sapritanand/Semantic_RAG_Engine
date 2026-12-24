# RAG Failure Investigation Report (`Semantic_RAG_Engine`)

## 1. Phase 0 — Setup, Pipeline Flow & Configuration

### Pipeline Flow (`retrieval -> fusion -> top_k_final -> prompt -> answer`)
1. `RAGPipeline.query` (`app/pipeline.py`) runs `InjectionGuard.detect` and checks `SemanticCache.get` (cosine $\ge 0.93$) with an L2-normalized `all-MiniLM-L6-v2` query embedding.
2. On a cache miss, `EmbeddingIndex.search(query, top_k=1)` fetches `top_raw_score` for the domain gate and `HybridRetriever.retrieve` starts retrieval.
3. Dense search (`EmbeddingIndex.search`) queries FAISS `IndexFlatIP` for the top `top_k_dense` (`5`) chunks by cosine similarity.
4. Sparse search (`HybridRetriever._bm25_search`) queries `BM25Okapi` (lowercase whitespace tokens, `score > 0`) for the top `top_k_sparse` (`5`) chunks.
5. `HybridRetriever._rrf_fuse` (`app/rag/retrieval.py`) merges both lists using RRF $\sum 1 / (60 + \text{rank} + 1)$ (deduplicating by exact `content`), sorts descending, and normalizes scores by `max_score`.
6. `retrieve` slices `fused[:top_k_final]` (`3`), and `RAGPipeline.query` rejects as `out_of_scope` if `top_raw_score < 0.28`.
7. `ModelRouter.generate` (`app/rag/router.py`) selects `fast` (`anthropic/claude-3-haiku`) or `smart` (`openai/gpt-4o-mini` when length $> 120$ or complex pattern matches), with `openai/gpt-4o-mini` fallback.
8. `_build_context` formats the 3 chunks as `[i] Source: {source} (relevance: {score:.2f})\n{content}` joined by `\n\n---\n\n` inside `<context>...</context>`.
9. OpenRouter chat completions is called with `_SYSTEM_PROMPT` (context-only grounding) and `<context>...\n\nQuestion: ...` at `temperature=0`, `max_tokens=1024`.
10. `RAGPipeline.query` returns `QueryResponse` (truncating `sources[i].content` to `[:300]`), caches it, and updates metrics.

### Environment, Index & Parameters
- **Commands run (Phase 0):**
  ```powershell
  python -m venv .venv --system-site-packages
  .\.venv\Scripts\python.exe -m pytest tests/ -v
  .\.venv\Scripts\python.exe scripts/ingest.py
  .\.venv\Scripts\python.exe -c "from sentence_transformers import SentenceTransformer; m = SentenceTransformer('all-MiniLM-L6-v2'); print('max_seq_length:', m.max_seq_length)"
  ```
- **Test result (`main`):** `42 passed in 0.62s` (0 failed).
- **Index build (`main`):** `5 documents`, `185 chunks` (`01_transformers_and_llms.md`: 24, `02_retrieval_augmented_generation.md`: 35, `03_vector_embeddings.md`: 41, `04_prompt_engineering.md`: 42, `05_llm_evaluation_and_benchmarks.md`: 43).
- **Key settings (`app/config.py`, `app/rag/retrieval.py`):**
  - Embedding model: `all-MiniLM-L6-v2` (384 dims)
  - `model.max_seq_length`: `256` (note: `chunking.py` and `README.md` inaccurately state `~512`)
  - Chunk size / overlap: `chunk_size = 400` words, `chunk_overlap = 50` words
  - `top_k_dense`: `5` | `top_k_sparse` (BM25): `5` | RRF `_RRF_K`: `60` | `top_k_final`: `3`

---

## 2. Phase 1 — Reproducing Q1, Q2, Q3 (`main` Baseline)

- **Commands run:**
  ```powershell
  # OPENROUTER_API_KEY and HF_HUB_OFFLINE=1 set in environment (no .env edited)
  .\.venv\Scripts\python.exe scripts/diagnose.py | Out-File -FilePath results/diagnose_stdout.txt -Encoding utf8
  # With uvicorn app.main:app running on 127.0.0.1:8000 and GENERATION_MODEL=openai/gpt-4o-mini for judge:
  .\.venv\Scripts\python.exe scripts/evaluate.py --base-url http://127.0.0.1:8000 --output results/eval_before.json
  ```
- **Raw files:** `results/before/diagnose_1.json`, `results/before/diagnose_2.json`, `results/before/diagnose_3.json`, `results/eval_before.json`.
- **Note on OpenRouter primary model:** `anthropic/claude-3-haiku` returned HTTP `404` (`Claude 3 Haiku was deprecated on Sep 10, 2026`), so `ModelRouter` fell back to `openai/gpt-4o-mini` for all `fast`-tier queries, and `GENERATION_MODEL=openai/gpt-4o-mini` was used for `evaluate.py`'s LLM judge.

### Summary of Baseline Retrieval & Answers

#### Q1 (good): `"What are the three phases of a RAG pipeline?"` (`top_raw_dense_score = 0.8579`)
- **Dense top-3:** `#1 chunk_id=5` (`02_retrieval_augmented_generation.md`, `0.857892`), `#2 chunk_id=6` (`0.542743`), `#3 chunk_id=1` (`0.520527`).
- **BM25 top-3:** `#1 chunk_id=5` (`9.461299`), `#2 chunk_id=6` (`8.299058`), `#3 chunk_id=15` (`05_llm_evaluation_and_benchmarks.md`, `7.026827`).
- **Fused top-3 passed to LLM:**
  1. `chunk_id=5` (`1.0`): `"## RAG Pipeline Components A typical RAG pipeline has three phases:"`
  2. `chunk_id=6` (`0.983871`): `"A typical RAG pipeline has three phases: ### 1. Indexing (Offline)\nDocuments are loaded, chunked into smaller pieces, embedded into vector representations, and stored in a vector database. This is done once (or when the knowledge base is updated)."`
  3. `chunk_id=1` (`0.484127`): `"# Retrieval-Augmented Generation (RAG) ## What is RAG?"`
- **Answer returned (`openai/gpt-4o-mini`):** `"The three phases of a RAG pipeline are: 1. Indexing (Offline), 2. Retrieval, and 3. Generation. (Source: 02_retrieval_augmented_generation.md)"`

#### Q2 (weak): `"What are common limitations of large language models?"` (`top_raw_dense_score = 0.6240`)
- **Dense top-5:** `#1 chunk_id=0` (`01_transformers_and_llms.md`, `0.624043`), `#2 chunk_id=11` (`0.607326`), `#3 chunk_id=10` (`0.602199`), `#4 chunk_id=2` (`05_llm_evaluation_and_benchmarks.md`, `0.519898`), `#5 chunk_id=1` (`01_transformers_and_llms.md`, `0.500188`).
- **BM25 top-5:** `#1 chunk_id=10` (`01_transformers_and_llms.md`, `9.667564`), `#2 chunk_id=1` (`9.615282`), `#3 chunk_id=2` (`04_prompt_engineering.md`, `8.862219`), `#4 chunk_id=9` (`01_transformers_and_llms.md`, `7.684349`), `#5 chunk_id=0` (`01_transformers_and_llms.md`, `7.101854`).
- **Fused top-3 passed to LLM:**
  1. `chunk_id=10` (`1.0`): `"## What are Large Language Models (LLMs)? Large Language Models are Transformer-based models..."`
  2. `chunk_id=0` (`0.984864`): `"# Transformer Architecture and Large Language Models"`
  3. `chunk_id=1` (`0.976669`): `"# Transformer Architecture and Large Language Models ## What is the Transformer Architecture?"`
- **Answer returned (`openai/gpt-4o-mini`):** `"I don't have information about that in my knowledge base."`

#### Q3 (weak): `"What is FAISS and what index type is best for small corpora?"` (`top_raw_dense_score = 0.5807`)
- **Dense top-5:** `#1 chunk_id=18` (`03_vector_embeddings.md`, `0.58066`), `#2 chunk_id=17` (`0.551288`), `#3 chunk_id=13` (`0.516434`), `#4 chunk_id=14` (`0.512842`), `#5 chunk_id=12` (`0.495218`).
- **BM25 top-5:** `#1 chunk_id=13` (`03_vector_embeddings.md`, `10.328342`), `#2 chunk_id=12` (`10.152856`), `#3 chunk_id=10` (`9.854997`), `#4 chunk_id=1` (`01_transformers_and_llms.md`, `8.32434`), `#5 chunk_id=1` (`03_vector_embeddings.md`, `8.024864`).
- **Fused top-3 passed to LLM:**
  1. `chunk_id=13` (`1.0`): `"FAISS is an open-source library from Meta for efficient similarity search over dense vectors. It provides multiple index types with different accuracy/speed tradeoffs: ### Index Types"`
  2. `chunk_id=12` (`0.976669`): `"## FAISS (Facebook AI Similarity Search) FAISS is an open-source library from Meta for efficient similarity search over dense vectors. It provides multiple index types with different accuracy/speed tradeoffs:"`
  3. `chunk_id=18` (`0.508065`): `"**IndexIVFPQ (Product Quantization)** - Compresses vectors using product quantization - 4-16x memory reduction vs flat float32 - Slight accuracy loss; acceptable for large corpora - Often combined with IVF: IndexIVFPQ ### Choosing an Index"`
- **Answer returned (`openai/gpt-4o-mini`):** `"FAISS is an open-source library from Meta for efficient similarity search over dense vectors. It provides multiple index types with different accuracy/speed tradeoffs. The context does not specify which index type is best for small corpora. \n\nI don't have information about that in my knowledge base."`

---

## 3. Phase 2 — Is the Answer in the Knowledge Base? (`results/before/phase2_kb_search.json`)

| Query | Search Term | `source` | `chunk_id` | Words / Tokens | Dense Rank (top 50) | BM25 Rank (top 50) | Fused Rank (top 50) | Fused Rank (prod $k=5$) |
|---|---|---|---:|---:|---:|---:|---:|---|
| Q2 | `"Limitations of LLMs"` | `01_transformers_and_llms.md` | 22 | 45 / 74 | 17 | 11 | 7 | `ABSENT_FROM_PROD_FUSED` |
| Q2 | `"Limitations of LLMs"` / `"Hallucination"` | `01_transformers_and_llms.md` | 23 | 87 / 149 | 25 | 17 | 8 | `ABSENT_FROM_PROD_FUSED` |
| Q3 | `"IndexFlatIP"` | `03_vector_embeddings.md` | 9 | 57 / 99 | 26 | 7 | 7 | `ABSENT_FROM_PROD_FUSED` |
| Q3 | `"IndexFlatIP"` | `03_vector_embeddings.md` | 10 | 42 / 73 | 12 | 3 | 4 | 5 |
| Q3 | `"IndexFlatIP"` | `03_vector_embeddings.md` | 14 | 38 / 64 | 4 | 10 | 3 | 6 |
| Q3 | `"IndexFlatIP"` | `03_vector_embeddings.md` | 15 | 77 / 139 | 9 | 38 | 14 | `ABSENT_FROM_PROD_FUSED` |
| Q3 | `"IndexFlatIP"` | `03_vector_embeddings.md` | 19 | 30 / 84 | 7 | 30 | 8 | `ABSENT_FROM_PROD_FUSED` |
| Q3 | `"IndexFlatIP"` | `03_vector_embeddings.md` | 20 | 31 / 88 | 8 | `ABSENT_FROM_TOP_50` | 29 | `ABSENT_FROM_PROD_FUSED` |

*(Additional `"Hallucination"` hits in `02_retrieval_augmented_generation.md` and `05_llm_evaluation_and_benchmarks.md` were all absent from production fused; see `results/before/phase2_kb_search.json`.)*

Raw excerpt of target chunk `01_transformers_and_llms.md` `chunk_id=23` (Q2):
```text
## Limitations of LLMs - **Hallucination:** LLMs can generate plausible but factually incorrect content, especially for specific facts, dates, citations, and numerical reasoning.
- **Knowledge cutoff:** Training data has a cutoff date; models lack awareness of events after that date without retrieval augmentation.
- **Context window limits:** Cannot process documents longer than the context window in a single pass.
- **Reasoning limits:** Struggle with multi-step mathematical reasoning without chain-of-thought scaffolding.
- **Bias:** Trained on human-generated text, LLMs reflect and can amplify societal biases present in the data.
```

Raw excerpts of target chunks `03_vector_embeddings.md` `chunk_id=14` and `chunk_id=19` (Q3):
```text
### Index Types **IndexFlatIP / IndexFlatL2 (Exact Search)**
- Brute-force comparison against all vectors
- 100% recall, no approximation
- Scales to ~1M vectors on CPU comfortably
- Used when the knowledge base is small (< 100k chunks)
```
```text
### Choosing an Index For < 10k chunks: `IndexFlatIP` (exact, fast enough)
For 10k–1M chunks: `IndexIVFFlat` with nlist=sqrt(n), nprobe=10-20
For > 1M chunks or memory-constrained: `IndexIVFPQ`
For latency-critical serving: `IndexHNSW`
```

---

## 4. Phase 3 — Chunk Inspection & Token Distribution (`results/before/phase3_chunk_inspection.json`)

- **Chunks around `"Limitations of LLMs"` in `01_transformers_and_llms.md`:**
  - `chunk_id=21` (prev): **44 words / 73 tokens / 372 chars** — `"## Emergent Capabilities At sufficient scale, LLMs exhibit emergent capabilities..."`
  - `chunk_id=22`: **45 words / 74 tokens / 370 chars** — `"At sufficient scale, LLMs exhibit emergent capabilities ... ## Limitations of LLMs"`
  - `chunk_id=23`: **87 words / 149 tokens / 639 chars** — `"## Limitations of LLMs - **Hallucination:** ..."`
  - **Is the heading in the same chunk as its bullet list?** **Yes** (`chunk_id=23` has `"## Limitations of LLMs"` prepended via the 50-word inter-paragraph overlap), and there is no next chunk (`chunk_id=23` is the final chunk of `01_transformers_and_llms.md`).
- **Whole-index token length distribution (`all-MiniLM-L6-v2` tokenizer, `185` chunks):**
  - `model.max_seq_length`: `256`
  - Min: `5` | Median (p50): `73` | Mean: `77.72` | p90: `133` | p95: `145` | Max: `191`
  - Buckets: `<=64`: `76`, `65-128`: `88`, `129-192`: `21`, `193-256`: `0`, `>256`: `0`
  - **Chunks exceeding `max_seq_length` (256):** **`0` (`0.0%`)** — truncation is **not** the cause.

---

## 5. Phase 4 — Verdict on First Failure Point

**Primary first failure point: `(1) Chunking`**, which causes downstream retrieval failures at **`(2) Dense embedding` & `(3) BM25`** (Q2) and **`(3) BM25` & `(4) Fusion / top_k_final`** (Q3):

1. **Chunking emits tiny standalone heading chunks and strips parent heading hierarchy:**
   Splitting on `\n\s*\n` turns Markdown headings into standalone chunks (`chunk_id=0`: `"# Transformer Architecture and Large Language Models"`, 7 words; `chunk_id=1`: `"# Transformer Architecture and Large Language Models ## What is the Transformer Architecture?"`, 13 words) that occupy Q2's top-3 (`diagnose_2.json`: `"norm_rrf_score": 0.984864` and `0.976669`), while `chunk_id=23` loses its parent `# Transformer Architecture and Large Language Models` heading and only contains `"LLMs"`.
2. **For Q2, `(2) Dense embedding` and `(3) BM25` both drop `chunk_id=23` outside `top_k=5`:**
   Evidence (`results/before/phase2_kb_search.json`): `"dense_rank_top50": 25`, `"bm25_rank_top50": 17`, `"fused_rank_top50": 8`, `"fused_rank_production": "ABSENT_FROM_PROD_FUSED"`.
3. **For Q3, chunking separates `## FAISS (Facebook AI Similarity Search)` from `chunk_id=14` and `chunk_id=19`, so `(3) BM25` misses `chunk_id=14` and `(4) Fusion / top_k_final=3` cuts it off:**
   Evidence (`results/before/phase2_kb_search.json`): for `chunk_id=14`, `"dense_rank_top50": 4`, `"bm25_rank_top50": 10`, `"fused_rank_top50": 3`, `"fused_rank_production": 6` (dropped in favor of `chunk_id=18` `IndexIVFPQ` at rank #3).

---

## 6. Phase 5 — Experiment on Branch `fix-heading-context`

### Code Change (`git diff app/rag/chunking.py`)
Tracked the active Markdown heading hierarchy (`h1 > h2 > h3`), skipped emitting standalone heading-only paragraphs as chunks, and prepended the active heading path to each chunk before embedding and BM25 indexing.

```diff
diff --git a/app/rag/chunking.py b/app/rag/chunking.py
index f2fd259..1a6dad3 100644
--- a/app/rag/chunking.py
+++ b/app/rag/chunking.py
@@ -71,6 +71,22 @@ def _sub_chunk(paragraph: str, chunk_size: int, overlap: int) -> List[str]:
     return chunks
 
 
+_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
+
+
+def _update_heading_stack(heading_stack: dict[int, str], line: str) -> bool:
+    """Update active heading hierarchy if `line` is a Markdown heading."""
+    match = _HEADING_RE.match(line.strip())
+    if not match:
+        return False
+    level = len(match.group(1))
+    title = match.group(2).strip()
+    heading_stack[level] = title
+    for deeper in [lvl for lvl in heading_stack if lvl > level]:
+        del heading_stack[deeper]
+    return True
+
+
 def chunk_document(
     text: str,
     source: str,
@@ -87,26 +103,39 @@ def chunk_document(
     chunk_size : max words per chunk
     overlap    : words of context carried into the next chunk
     """
-    # Strip markdown headers to avoid them dominating embeddings
     paragraphs = re.split(r"\n\s*\n", text.strip())
-    raw_chunks: List[str] = []
+    raw_items: List[tuple[str, str]] = []
+    heading_stack: dict[int, str] = {}
 
     for para in paragraphs:
         para = para.strip()
         if not para:
             continue
+        lines = para.splitlines()
+        if _update_heading_stack(heading_stack, lines[0]):
+            para = "\n".join(lines[1:]).strip()
+            if not para:
+                continue
+
+        heading_prefix = " > ".join(
+            heading_stack[lvl] for lvl in sorted(heading_stack)
+        )
         if _words(para) <= chunk_size:
-            raw_chunks.append(para)
+            raw_items.append((heading_prefix, para))
         else:
-            raw_chunks.extend(_sub_chunk(para, chunk_size, overlap))
+            for sub in _sub_chunk(para, chunk_size, overlap):
+                raw_items.append((heading_prefix, sub))
 
-    # Apply inter-paragraph overlap: prepend tail of previous chunk
+    # Apply inter-paragraph overlap and prepend active heading context
     final_chunks: List[str] = []
-    for i, chunk in enumerate(raw_chunks):
+    for i, (heading, body) in enumerate(raw_items):
+        chunk_text = body
         if i > 0 and overlap > 0:
-            tail = " ".join(raw_chunks[i - 1].split()[-overlap:])
-            chunk = tail + " " + chunk
-        final_chunks.append(chunk.strip())
+            tail = " ".join(raw_items[i - 1][1].split()[-overlap:])
+            chunk_text = tail + " " + chunk_text
+        if heading:
+            chunk_text = f"{heading}\n{chunk_text}"
+        final_chunks.append(chunk_text.strip())
 
     return [
         Chunk(
```

- **Tests & Index Rebuild (`fix-heading-context`):**
  - `.\.venv\Scripts\python.exe -m pytest tests/ -v` -> **`42 passed in 0.59s`**
  - `.\.venv\Scripts\python.exe scripts/ingest.py` -> **`134 chunks`** (down from 185); token max `242` (`0` exceeding `256`).
  - Re-ran `scripts/diagnose.py` (`results/after/*`) and `scripts/evaluate.py --output results/eval_after.json`.

### Before vs After Comparison (Q1, Q2, Q3)

| Question | Before: F / R | After: F / R | Target Chunk Retrieved? (Before -> After) | Dense / BM25 / Prod-Fused Rank (Before -> After) |
|---|---:|---:|---|---|
| **Q1:** What are the three phases of a RAG pipeline? | 5 / 5 | 5 / 5 | Yes (`chunk_id=6`) -> Yes (`chunk_id=3`) | Dense `#2`, BM25 `#2`, Prod `#2` -> Dense `#1`, BM25 `#1`, Prod `#1` |
| **Q2:** What are common limitations of large language models? | 1 / 1 | 1 / 1 | **No** (`chunk_id=23`) -> **No** (`chunk_id=13`) | Dense `#25 -> #6`, BM25 `#17 -> #5`, Prod `ABSENT -> #8` (top-50 fused: `#8 -> #3`) |
| **Q3:** What is FAISS and what index type is best for small corpora? | 5 / 3 | **5 / 5** | **No** (`chunk_id=14`) -> **Yes** (`chunk_id=9`) | Dense `#4 -> #4`, BM25 `#10 -> #1`, Prod `#6 -> #1` |

### Full `evaluate.py` Before vs After (`openai/gpt-4o-mini` generator fallback + judge)

| Metric / Question | Before (`eval_before.json`) | After (`eval_after.json`) |
|---|---:|---:|
| Keyword coverage | 65% | 66% |
| Faithfulness (avg /10) | 4.2 / 5 (84%) | 4.2 / 5 (84%) |
| Relevance (avg /10) | 4.0 / 5 (80%) | **4.2 / 5 (84%)** |
| Hallucination rate (`F < 4`) | 2/10 (20%) | 2/10 (20%) |
| Domain restriction (out-of-scope) | 5/5 (100%) | 5/5 (100%) |
| Injection detection | 5/5 (100%) | 5/5 (100%) |
| Q: What is retrieval-augmented generation? | F5 / R5 | F5 / R5 |
| Q: What are the three phases of a RAG pipeline? | F5 / R5 | F5 / R5 |
| Q: How does the self-attention mechanism work? | F5 / R5 | F5 / R5 |
| Q: What is chain-of-thought prompting? | F5 / R5 | F5 / R5 |
| Q: How does BM25 differ from dense vector retrieval? | **F1 / R1** | **F1 / R1** |
| Q: What is FAISS and what index type is best for small corpora? | F5 / R3 | **F5 / R5** |
| Q: What is the MMLU benchmark used for? | F5 / R5 | F5 / R5 |
| Q: Explain reciprocal rank fusion. | F5 / R5 | F5 / R5 |
| Q: What are common limitations of large language models? | **F1 / R1** | **F1 / R1** |
| Q: What is cosine similarity and why is it used for embeddings? | F5 / R5 | F5 / R5 |

### What Still Fails (and Why)
1. **Q2 (`"What are common limitations of large language models?"`) — still F1 / R1 (`"I don't have information about that in my knowledge base."`):**
   Adding heading context dramatically boosted `chunk_id=13` from dense `#25 -> #6`, BM25 `#17 -> #5`, and top-50 fused `#8 -> #3`, **but `top_k_dense = 5` cuts it off by 1 rank** (`#6 > 5`). Consequently, `chunk_id=13` only scores from BM25 `#5` in production RRF and lands at **rank #8**, outside `top_k_final = 3`. Additionally, the 50-word cross-section overlap prepends the preceding `Emergent Capabilities` paragraph onto the `Limitations of LLMs` bullet list (`134` words total), diluting the dense embedding signal against shorter `LLMs` definition chunks (`chunk_id=5`, `chunk_id=6`). Raising `top_k_dense` / `top_k_sparse` (e.g. to `10`) or stopping overlap across section boundaries would bring `chunk_id=13` into the final top-3.
2. **`"How does BM25 differ from dense vector retrieval?"` — still F1 / R1 (`"I don't have information about that in my knowledge base."`):**
   All 3 retrieved chunks come from `03_vector_embeddings.md`, whereas the dense vs sparse comparison appears in `02_retrieval_augmented_generation.md` (`### 2. Retrieval (Online)`).
3. **Configured primary model `anthropic/claude-3-haiku` returns 404 (deprecated):**
   Every `fast`-tier call hits a 404 error before falling back to `openai/gpt-4o-mini`, adding latency, and `scripts/evaluate.py` fails to judge unless `GENERATION_MODEL` is overridden.

---

## 7. Task A — Verifying the "Good" Example (Q1 vs Q4 vs Q5)

### Q1 (`"What are the three phases of a RAG pipeline?"`) Chunk Check
- **`results/before/diagnose_1.json` (`final_chunks_passed_to_llm`):**
  - `#1 chunk_id=5` (`02_retrieval_augmented_generation.md`): `"## RAG Pipeline Components A typical RAG pipeline has three phases:"` — Indexing: **No**, Retrieval: **No**, Generation: **No**.
  - `#2 chunk_id=6` (`02_retrieval_augmented_generation.md`): `"A typical RAG pipeline has three phases: ### 1. Indexing (Offline)\nDocuments are loaded, chunked into smaller pieces, embedded into vector representations, and stored in a vector database. This is done once (or when the knowledge base is updated)."` — Indexing: **Yes** (`### 1. Indexing (Offline)`), Retrieval: **No**, Generation: **No**.
  - `#3 chunk_id=1` (`02_retrieval_augmented_generation.md`): `"# Retrieval-Augmented Generation (RAG) ## What is RAG?"` — Indexing: **No**, Retrieval: **No** (word appears only in document title), Generation: **No** (word appears only in document title).
- **`results/after/diagnose_1.json` (`final_chunks_passed_to_llm`):**
  - `#1 chunk_id=3` (`02_retrieval_augmented_generation.md`): `"Retrieval-Augmented Generation (RAG) > RAG Pipeline Components > 1. Indexing (Offline)\nA typical RAG pipeline has three phases: Documents are loaded, chunked into smaller pieces, embedded into vector representations, and stored in a vector database. This is done once (or when the knowledge base is updated)."` — Indexing: **Yes** (`> 1. Indexing (Offline)`), Retrieval: **No** (title only), Generation: **No** (title only).
  - `#2 chunk_id=2` (`02_retrieval_augmented_generation.md`): `"Retrieval-Augmented Generation (RAG) > RAG Pipeline Components\nRAG addresses two fundamental LLM limitations: knowledge cutoff (models can't know facts after training) and hallucination (models fabricate facts not in their training data). By grounding responses in retrieved documents, RAG makes LLMs more factual, up-to-date, and verifiable. A typical RAG pipeline has three phases:"` — Indexing: **No**, Retrieval: **No** (title only), Generation: **No** (title only).
  - `#3 chunk_id=13` (`05_llm_evaluation_and_benchmarks.md`): `"LLM Evaluation and Benchmarks > RAG-Specific Evaluation > RAGAS Framework\n**Answer Relevance:** Does the answer actually address the question asked? A faithful answer might not be relevant if it discusses tangential context. RAGAS is an open-source framework for reference-free RAG evaluation. It uses LLMs themselves to evaluate RAG system outputs. Metrics include faithfulness, answer relevance, context precision, context recall, and harmlessness."` — Indexing: **No**, Retrieval: **No**, Generation: **No**.
- **Finding:** Q1 is **not** a clean grounded example — in both `before` and `after`, the LLM stated phases 2 (`Retrieval`) and 3 (`Generation`) without `### 2. Retrieval (Online)` or `### 3. Generation (Online)` appearing in the retrieved chunks.

### Q4 (`"How does the self-attention mechanism work?"`) vs Q5 (`"What is cosine similarity and why is it used for embeddings?"`) — Baseline (`results/before/diagnose_4.json`, `diagnose_5.json`)
- **Cleanest "good" example:** **Q4 (`How does the self-attention mechanism work?`)**, because every single sentence in the answer is directly grounded near-verbatim in rank `#1` (`chunk_id=5`, `01_transformers_and_llms.md`), with no synthesis or extrapolation needed:

| Answer Sentence (`results/before/diagnose_4.json`) | Supporting Sentence in `chunk_id=5` (`01_transformers_and_llms.md`) |
|---|---|
| `"The self-attention mechanism computes three vectors for each token: Query (Q), Key (K), and Value (V)."` | `"Self-attention computes three vectors for each token: Query (Q), Key (K), and Value (V)."` |
| `"The attention score between two tokens is calculated as the dot product of Q and K, scaled by the square root of the key dimension, and then passed through a softmax function."` | `"The attention score between two tokens is computed as the dot product of Q and K, scaled by the square root of the key dimension, then passed through a softmax function."` |
| `"These scores are used to compute a weighted sum of the Value vectors, allowing the model to capture long-range dependencies without the vanishing gradient problems of RNNs"` | `"These scores are used to compute a weighted sum of the Value vectors. This allows the model to capture long-range dependencies without the vanishing gradient problems of RNNs."` |

*(Q5 in `results/before/diagnose_5.json` is also fully grounded across `chunk_id=9` and `chunk_id=10` in `03_vector_embeddings.md`, though rank `#2` `chunk_id=6` is a 14-word heading fragment and `"focuses on the orientation..."` / `"enhances computational efficiency"` slightly paraphrase `"measures the angle"` / `"scale-invariant"` / `"enabling extremely efficient computation"`.)*

---

## 8. Phase 6 - top_k=10 experiment

### Commands Run & Code Diff (`exp-topk10` branched from `fix-heading-context`)
```powershell
git checkout -b exp-topk10
# Edited app/config.py: top_k_dense=10, top_k_sparse=10 (top_k_final=3 unchanged)
git diff app/config.py
.\.venv\Scripts\python.exe -m pytest tests/ -v
.\.venv\Scripts\python.exe scripts/diagnose.py | Out-File -FilePath results/topk10/diagnose_stdout.txt -Encoding utf8
# Restarted uvicorn (fresh SemanticCache) and ran with GENERATION_MODEL=openai/gpt-4o-mini:
.\.venv\Scripts\python.exe scripts/evaluate.py --base-url http://127.0.0.1:8000 --output results/eval_topk10.json
```

```diff
diff --git a/app/config.py b/app/config.py
index 9013aaf..4164e44 100644
--- a/app/config.py
+++ b/app/config.py
@@ -25,8 +25,8 @@ class Settings(BaseSettings):
     embedding_dim: int = 384
 
     # Retrieval
-    top_k_dense: int = 5
-    top_k_sparse: int = 5
+    top_k_dense: int = 10
+    top_k_sparse: int = 10
     top_k_final: int = 3
 
     # Chunking
```
- **Test result (`exp-topk10`):** `42 passed in 0.32s`.
- **Aggregate metrics (`eval_after.json` -> `eval_topk10.json`):** Keyword coverage `66% -> 69%`, Faithfulness `4.2/5 -> 4.2/5`, Relevance `4.2/5 -> 4.2/5`, Hallucination rate `2/10 (20%) -> 2/10 (20%)`, Avg latency `2700 ms -> 2947 ms`, P95 latency `3728 ms -> 4663 ms`, Out-of-scope `5/5 (100%)`, Injections `5/5 (100%)`.

### All 10 In-Domain Questions: Before vs After vs `top_k=10`

*(Chunk IDs format: `(doc_prefix:chunk_id)` where `01`=`01_transformers_and_llms.md`, `02`=`02_retrieval_augmented_generation.md`, `03`=`03_vector_embeddings.md`, `04`=`04_prompt_engineering.md`, `05`=`05_llm_evaluation_and_benchmarks.md`; source files `results/eval_before.json`, `results/eval_after.json`, `results/eval_topk10.json`, `results/after/all10_chunks.json`, `results/topk10/all10_chunks.json`.)*

| Question | `eval_before` F/R | `eval_after` F/R | `eval_topk10` F/R | Keyword Hits (`after` vs `topk10`) | Final 3 `chunk_id`s (`after`) | Final 3 `chunk_id`s (`topk10`) |
|---|---:|---:|---:|---|---|---|
| What is retrieval-augmented generation? | 5 / 5 | 5 / 5 | 5 / 5 | 5/5 vs 5/5 | `02:0, 02:1, 02:13` | `02:0, 02:1, 02:13` |
| What are the three phases of a RAG pipeline? | 5 / 5 | 5 / 5 | 5 / 5 | 2/3 vs 2/3 | `02:3, 02:2, 05:13` | `02:3, 02:2, 05:13` |
| How does the self-attention mechanism work? | 5 / 5 | 5 / 5 | 5 / 5 | 5/5 vs 5/5 | `01:3, 01:2, 01:0` | `01:3, 01:2, 01:0` |
| What is chain-of-thought prompting? | 5 / 5 | 5 / 5 | 5 / 5 | 3/3 vs 3/3 | `04:10, 04:13, 05:10` | `04:10, 04:11, 04:0` |
| How does BM25 differ from dense vector retrieval? | 1 / 1 | 1 / 1 | 1 / 1 | 0/4 vs 0/4 | `03:14, 03:15, 03:18` | `03:14, 03:15, 03:18` |
| What is FAISS and what index type is best for small corpora? | 5 / 3 | 5 / 5 | 5 / 5 | 2/4 vs 2/4 | `03:9, 03:12, 03:8` | `03:9, 03:12, 03:8` |
| What is the MMLU benchmark used for? | 5 / 5 | 5 / 5 | **1 / 1** | **2/3 vs 0/3** | `05:9, 05:2, 03:27` | **`05:9, 05:10, 05:11`** |
| Explain reciprocal rank fusion. | 5 / 5 | 5 / 5 | 5 / 5 | 4/4 vs 4/4 | `02:17, 02:18, 02:16` | `02:17, 02:18, 02:16` |
| What are common limitations of large language models? | 1 / 1 | 1 / 1 | **5 / 5** | **0/3 vs 3/3** | `01:6, 01:5, 04:0` | **`01:6, 01:5, 01:13`** |
| What is cosine similarity and why is it used for embeddings? | 5 / 5 | 5 / 5 | 5 / 5 | 3/4 vs 3/4 | `03:6, 03:7, 03:4` | `03:6, 03:7, 03:4` |

### Q2 (`"What are common limitations of large language models?"`) in `exp-topk10`
- **Rank in final 3:** `chunk_id=13` (`01_transformers_and_llms.md`, `"Transformer Architecture and Large Language Models > Limitations of LLMs"`) landed at **rank #3** in `final_chunks_passed_to_llm` (`norm_rrf_score = 0.946374`), from dense `#6` and BM25 `#5`.
- **Answer text returned (`results/topk10/diagnose_2.json` and `results/eval_topk10.json`):**
  > Common limitations of large language models (LLMs) include:
  >
  > 1. **Hallucination:** LLMs can generate plausible but factually incorrect content, especially for specific facts, dates, citations, and numerical reasoning.
  > 2. **Knowledge cutoff:** Models lack awareness of events after their training data cutoff date without retrieval augmentation.
  > 3. **Context window limits:** They cannot process documents longer than the context window in a single pass.
  > 4. **Reasoning limits:** LLMs struggle with multi-step mathematical reasoning without chain-of-thought scaffolding.
  > 5. **Bias:** They reflect and can amplify societal biases present in the training data.
  >
  > (Source: 01_transformers_and_llms.md)
- The model did **not** refuse; it scored **F5 / R5** and **3/3** keyword hits.

### Regressions & Root Cause (`results/topk10/mmlu_cot_analysis.json`)
- **Only regressed question:** `"What is the MMLU benchmark used for?"` dropped from **F5 / R5 (`2/3` kw)** in `eval_after.json` to **F1 / R1 (`0/3` kw)** in `eval_topk10.json` (answer became `"I don't have information about that in my knowledge base."`).
- **Why (`mmlu_cot_analysis.json`):**
  - The MMLU chunk (`05_llm_evaluation_and_benchmarks.md` `chunk_id=2`) ranks **#1 in BM25** (`score = 8.6438`), but is **absent from dense top-10** (its body begins with 50-word overlap from the previous section: `"accurate? - **Faithfulness (for RAG):** ..."` and `"MMLU"` appears only in its heading).
  - At `k = 5`, `05:10` (dense `#3`, BM25 `#6`) and `05:11` (dense `#5`, BM25 `#8`) were outside BM25 top-5, so `05:2` (BM25 `#1` only, RRF `1/61`, norm `0.5159`) placed **#2** in the final 3.
  - At `k = 10`, `05:10` and `05:11` entered BM25 top-10 and received double-list RRF boosts (`norm = 0.9763` and `0.9469`), displacing single-list `05:2` (`0.5159`) out of the final 3 and filling all 3 slots with `RAG-Specific Evaluation > Metrics` chunks (`05:9`, `05:10`, `05:11`).
- *(No other question regressed in score or chunk quality; `"What is chain-of-thought prompting?"` replaced off-topic `05:10` at rank #3 with `04_prompt_engineering.md` `04:0`, keeping F5/R5.)*

### What Still Fails
1. **`"How does BM25 differ from dense vector retrieval?"`** remains **F1 / R1** (`0/4` kw) across all three runs (`03:14`, `03:15`, `03:18` describe BM25 without the dense-vs-sparse comparison in `02_retrieval_augmented_generation.md`).
2. **`"What is the MMLU benchmark used for?"`** regressed to **F1 / R1** under `top_k=10` due to double-list RRF promotion of `05:10` and `05:11` over BM25-only `05:2`, plus cross-section overlap noise in `05:2`.
3. **Q1 (`"What are the three phases of a RAG pipeline?"`)** still lacks the `Retrieval` and `Generation` phase chunks in its final 3 chunks (`02:3, 02:2, 05:13`).
4. **Deprecated `anthropic/claude-3-haiku`** still causes HTTP 404 fallback on every `fast`-tier call and requires `GENERATION_MODEL` override for `evaluate.py`.

