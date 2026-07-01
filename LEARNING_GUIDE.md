# Learning Guide: Advanced RAG Techniques

This guide explains *why* each technique in this project exists, what
problem it solves, and its trade-offs. Pair it with the code in
`backend/app/core/` — every file referenced below is heavily commented.

## 1. The baseline problem

A plain RAG pipeline is:

```
question -> embed -> vector search (top-k) -> stuff into prompt -> LLM answer
```

This is a great starting point but has known failure modes:

- **Vocabulary mismatch** — the user's words don't match the document's words.
- **Vague/ambiguous questions** — a single embedding can't capture multiple sub-intents.
- **Noisy chunks** — a chunk with one relevant sentence surrounded by irrelevant text dilutes both the search score and the LLM's context.
- **Chunk-size trade-off** — small chunks retrieve precisely but lack context; large chunks have context but retrieve imprecisely.
- **Recall gaps** — dense embeddings sometimes miss exact keyword/code matches (part numbers, acronyms, error codes).

Every technique below targets one of these failure modes.

---

## 2. Hybrid Search (dense + sparse) — `hybrid_retriever.py`, `bm25_store.py`

**Problem it solves:** vocabulary mismatch AND exact-match recall gaps.

Dense embeddings are great at *semantic* similarity ("car" ~ "automobile")
but can miss exact strings a keyword search would nail instantly
(product SKUs, error codes, acronyms). BM25 is the opposite: great at exact
term overlap, blind to synonyms.

**How it's combined:** Reciprocal Rank Fusion (RRF). Instead of trying to
average two incompatible score scales, RRF only looks at each result's
*rank position* in each list:

```
RRF_score(doc) = Σ 1 / (k + rank_in_list)
```

This is simple, scale-free, and used in production systems like
Elasticsearch's hybrid retriever.

**Trade-off:** two retrieval passes instead of one (still cheap — both are
sub-100ms operations).

---

## 3. Query Expansion — `query_transform.py::expand_query`

**Problem it solves:** short, ambiguous, or typo-laden questions.

An LLM call rewrites the raw question into a clearer, more complete search
query before it ever reaches the retriever — expanding acronyms, resolving
pronouns, adding implicit context.

**Trade-off:** adds one LLM round-trip of latency before retrieval even
starts.

---

## 4. HyDE (Hypothetical Document Embeddings) — `query_transform.py::generate_hyde_document`

**Problem it solves:** the question/answer asymmetry — questions and their
answers are often phrased very differently, so a question's embedding isn't
always close to its answer's embedding.

**How it works:** ask the LLM to *hallucinate* a plausible-sounding answer
passage (it doesn't need to be factually correct!), then embed *that*
passage instead of the raw question. An answer-shaped embedding tends to
land closer to real answer passages than a question-shaped one does.
(Gao et al., 2022 — "Precise Zero-Shot Dense Retrieval without Relevance
Labels")

**Trade-off:** one extra LLM call; quality depends on the LLM's ability to
write a plausible-sounding passage for the domain.

---

## 5. Multi-Query Retrieval — `query_transform.py::generate_multi_queries`

**Problem it solves:** multi-part or ambiguous questions where a single
embedding can't capture every sub-intent (e.g. "What's our refund policy
and how does it differ for enterprise customers?").

**How it works:** the LLM generates several rephrasings/sub-questions,
each one is used to retrieve independently, and the result sets are merged
(via the same RRF-style fusion). This increases recall at the cost of more
retrieval passes.

**Trade-off:** N× the retrieval calls, though each one is still fast.

---

## 6. Small-to-Big (Parent/Child) Retrieval — `chunking.py`, `vector_store.py`

**Problem it solves:** the chunk-size trade-off.

Small chunks are retrieved more precisely (less noise diluting the
embedding) but don't give the LLM enough surrounding context to write a
good answer. Large chunks have the opposite problem.

**How it works:** at ingestion time, documents are split into large
"parent" chunks, and each parent is further split into small "child"
chunks. Only the *children* are embedded and searched. When a child chunk
matches, its *parent's* full text is swapped in before generation — search
precision from the small chunk, context richness from the big one.

**Trade-off:** roughly 2x the storage (parents + children), and some
duplication if multiple children from the same parent all match.

---

## 7. Cross-Encoder Reranking — `reranker.py`

**Problem it solves:** bi-encoder (embedding-based) retrieval scores
query and document independently and compares vectors afterward — fast,
but it never lets the query and document "see" each other during scoring.

**How it works:** after the fast first-pass retrieval narrows the corpus
down to ~10-20 candidates, a cross-encoder model reads the (query,
document) pair *jointly* through a transformer and outputs one relevance
score. Much more accurate, but far too slow to run over an entire corpus —
which is why it only runs on the small candidate set from stage 1.

**Trade-off:** adds a model inference pass over the candidate set (still
usually <200ms for 10-20 candidates on CPU).

---

## 8. Contextual Compression — `compression.py`

**Problem it solves:** noisy chunks — a matched chunk might be 80% filler
text around one relevant sentence.

**How it works:** an LLM call reads each retrieved chunk against the
question and extracts only the sentences that are actually relevant,
before those chunks are stuffed into the final generation prompt. Smaller,
denser context → better answers, lower generation cost.

**Trade-off:** one LLM call *per retrieved chunk* — the most expensive
technique in this project, used sparingly.

---

## 9. Putting it together — `rag_pipeline.py`

The orchestrator applies whichever techniques are toggled on, in this
order, and records a `PipelineTrace` entry at each stage (this is exactly
what powers the "Pipeline Inspector" panel in the UI):

```
question
  │
  ├─ (optional) Query Expansion
  ├─ (optional) HyDE            → hypothetical doc used for embedding
  ├─ (optional) Multi-Query     → fan out to N queries
  │
  ├─ Retrieval (Hybrid or Dense-only)
  ├─ (optional) Small-to-Big expansion (child → parent swap)
  ├─ (optional) Cross-Encoder Reranking
  ├─ (optional) Contextual Compression
  │
  └─ Generation (LLM call with cited context)
```

Try toggling one technique at a time in the UI on the same question and
compare the "Sources" panel scores (`dense`, `sparse`, `fused`, `rerank`) —
that's the fastest way to build real intuition for what each one is
actually doing.

## Suggested experiments

1. Ask a question containing an exact product code or acronym with
   hybrid search **off**, then **on** — watch BM25 rescue an exact match
   dense search alone would miss.
2. Ask a deliberately vague question ("what's the policy on that") with
   query expansion off vs on.
3. Upload a long document, ask a question, and compare answers with
   small-to-big off vs on — look at how much more context the LLM gets.
4. Turn on reranking and inspect the `rerank_score` vs `fused_score` in
   the Sources panel — you'll often see the ranking order change.
