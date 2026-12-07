# Evaluation notes

## Metrics and why

| Area | Metric | Why |
|---|---|---|
| Retrieval | **hit@k** (k = 1, 3, 6) | If the right paragraph isn't retrieved, the answer can't be right. The LLM now sees the top 8; no test question changes between top 6 and top 8. |
| Retrieval | **MRR** | Rewards ranking the right chunk higher. |
| Answer quality | **Fact match**: expected figures or terms appear | Cheap and repeatable; procurement answers hinge on exact numbers. |
| Grounding | **Citation correctness**: a cited chunk contains the gold paragraph | A right answer citing the wrong place can't be trusted or audited. |
| Unanswerable | **Correct refusal** and **wrong refusal** | Both are needed: refusing everything would score perfectly on the first. |
| Not implemented | LLM-judged **faithfulness** per claim | Would catch unsupported extra claims; skipped to save time and free-tier requests. |

All of the above except faithfulness are implemented in `eval/run_eval.py`.

## Test set

No questions were supplied, so 20 were written from the manual: 15 answerable (factual,
paraphrase, acronym, definition, list, paragraph reference) and 5 unanswerable, including
near misses that sound like they belong.

## Results

Retrieval, 15 answerable questions:

| Mode | hit@1 | hit@3 | hit@6 | MRR |
|---|---|---|---|---|
| dense only | 0.47 | 0.80 | 0.87 | 0.65 |
| BM25 only | 0.33 | 0.60 | 0.73 | 0.49 |
| hybrid (RRF) | 0.47 | 0.80 | **1.00** | 0.65 |
| hybrid + rerank (used) | **0.67** | **0.93** | 0.93 | **0.77** |

Answers (`gemini-3.5-flash-lite`, 13 questions, k = 8, with the citation check):

| Metric | First full run | After re-running q14 |
|---|---|---|
| Correct facts | 8/9 | 9/9 |
| Correct citation | 8/9 | 9/9 |
| Correct refusal | 4/4 | 4/4 |
| Wrong refusal | 1/9 | 0/9 |

The first full run refused q14 (Rate Contract period) although the right chunk was ranked first.
Only q14 was re-run, and it passed with the correct citation, as it also did on two earlier
retries. The refusal is intermittent, so the right-hand column is not a clean single run.

## Reading the results

- Hybrid beats either method alone on hit@6.
- Reranking puts the right chunk first more often, but loses one question (q08, advance
  payment limit) from the top 6 that plain hybrid found. This is a real trade-off.
- The `hybrid_rerank` mode also uses the paragraph-number lookup, so part of its gain comes
  from that, not from the reranker alone.

## Found outside the test set

"How long should bidders get to submit offers?" was refused at k = 6. At k = 8 the answer was
correct, but **the citation was wrong**: it cited paragraph 12.5.5 for text found in
paragraph 5.4.4.

Fixed with `rag/citations.py` (word-overlap check). Verified on that question, where all four
citations moved to the right source, and by replaying the 9 answers saved from the k = 6 run, where none moved.
The check has only been seen correcting this one real error.

## How far to trust this

- The set is small and was written by the system's builder with the text in view, so it is
  likely easier than real user questions. High answer scores do not mean the system is
  always right.
- Fact match checks that expected strings are present, not that everything else is correct.
- Each reported score comes from one run, and answers can differ between runs.
