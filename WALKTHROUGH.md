# Understand it in 15 minutes

## The idea in one line
Don't ask the LLM what it knows. **Find** the relevant paragraphs, then ask it to answer
**only from those**.

## Read in this order

**1. `rag/config.py` (1 min)**: the settings. Know `MAX_WORDS`, `CANDIDATES`, `RERANK_POOL`, `TOP_K`.

**2. `rag/ingest.py` (5 min)**: runs once.
- `read_pages`: get text, drop page headers and footers.
- `parse_blocks`: start a new block at each paragraph number like `6.11.4`.
- `chunk_document`: merge small blocks, split big ones.
- `ingest`: turn each chunk into two vectors and store them in Qdrant.

**3. `rag/retrieve.py` (4 min)**: `search` is the heart.
- Expand acronyms.
- Search by meaning (dense) and by words (BM25), 30 results each.
- Merge the two lists (RRF), keep 24.
- Reranker re-scores those 24, keep 8.

**4. `rag/generate.py` (3 min)**
- `SYSTEM`: the rules given to the LLM.
- `answer`: number the 8 chunks, call Gemini, refuse or check citations.

**5. `eval/run_eval.py` (2 min)**: compares the four search modes, then scores answers.

## Terms

| Term | Plain meaning |
|---|---|
| Chunk | a small piece of the document |
| Dense embedding | numbers capturing meaning, so "offers" is close to "bids" |
| BM25 | keyword scoring; rare words count more |
| Hybrid | use both |
| RRF | each chunk scores 1/(constant + rank) in each list; add them |
| Cross-encoder (reranker) | reads question and chunk together; more accurate, slower, so only used on 24 |
| hit@6 | share of questions where a right chunk is in the top 6 |
| MRR | average of 1/rank of the first right chunk |

## Questions you may be asked

**Why not send the whole PDF to the LLM?** The task asks for retrieved chunks only; it is also
cheaper, and citations point to a precise paragraph.

**Why chunk by paragraph, not fixed size?** Fixed size cuts rules in half and gives vague citations.

**Why hybrid?** Dense handles rewording, BM25 handles exact terms. On my test set hit@6 was
0.87 dense, 0.73 BM25, 1.00 hybrid.

**Then why rerank, if hit@6 drops to 0.93?** The right chunk comes first far more often
(0.47 to 0.67). It cost one question.

**How do you stop hallucination?** Sources-only prompt, temperature 0, `answerable` flag,
citations required, and each citation checked against the source wording. This reduces it; it
does not guarantee it.

**Why Qdrant?** Dense and sparse in one store, fusion built in, runs locally for free.

**Biggest weakness?** Small self-written test set, flattened tables, and citations are not
verified claim by claim.

**Show me a failure.** "How long should bidders get to submit offers?" The right chunk ranks
only 8th. In testing the answer was correct but cited the wrong source ([4] instead of [8]).
`rag/citations.py` now catches it by comparing shared word pairs; it can't judge reworded claims.

## Try these live

In the web app (`.\.venv\Scripts\python -m streamlit run app.py`) or on the command line:

```powershell
.\.venv\Scripts\python -m rag ask "How long should suppliers be given to send in their offers after a tender is advertised?" -v
```
```powershell
.\.venv\Scripts\python -m rag ask "What is the capital of France?" -v
```
