# Benchmark results

25 questions · generator = MODEL_STRONG (`gpt-4o-mini`) · judge = same model, judge cost excluded

prices (USD per 1M tokens in / out, as recorded per row): strong 0.15 / 0.6 · fast 0.15 / 0.6

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 24% | 0% | 2.06 | 1.0 | 52 / 74 | 0.0001 | 0 |
| flat | 94% | 93% | 1.83 | 1.0 | 1000 / 64 | 0.0002 | 0 |
| agentic | 90% | 92% | 3.40 | 2.2 | 1929 / 99 | 0.0003 | 0 |
| wiki | 84% | 90% | 1.30 | 1.0 | 966 / 33 | 0.0002 | 0 |
| graph | 92% | 90% | 1.77 | 1.0 | 2548 / 63 | 0.0004 | 0 |
| hybrid | 92% | 98% | 1.91 | 1.0 | 2667 / 64 | 0.0004 | 0 |

## Accuracy by question type

| type | closed_book | flat | agentic | wiki | graph | hybrid |
|---|---|---|---|---|---|---|
| aggregation (n=2) | 0% | 100% | 75% | 50% | 75% | 50% |
| conflict (n=1) | 0% | 50% | 50% | 50% | 50% | 50% |
| cross_component (n=3) | 17% | 100% | 100% | 83% | 100% | 100% |
| multi_hop (n=4) | 38% | 100% | 88% | 75% | 100% | 100% |
| single_hop (n=13) | 27% | 92% | 92% | 92% | 92% | 96% |
| unanswerable (n=2) | 25% | 100% | 100% | 100% | 100% | 100% |

## One-off indexing cost

| index | LLM calls | tokens in / out | LLM time (s) | cost (USD) |
|---|---|---|---|---|
| wiki | 124 | 177872 / 29579 | 539.3 | 0.0444 |
| graph | 105 | 120226 / 58048 | 785.5 | 0.0529 |

## Per-question scores

| id | type | closed_book | flat | agentic | wiki | graph | hybrid |
|---|---|---|---|---|---|---|---|
| q01 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q02 | single_hop | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q03 | single_hop | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q04 | single_hop | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q05 | single_hop | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q06 | multi_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q07 | aggregation | 0.0 | 1.0 | 1.0 | 0.0 | 0.5 | 0.0 |
| q08 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q09 | cross_component | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q10 | cross_component | 0.0 | 1.0 | 1.0 | 0.5 | 1.0 | 1.0 |
| q11 | conflict | 0.0 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| q12 | single_hop | 0.5 | 1.0 | 1.0 | 0.5 | 0.5 | 1.0 |
| q13 | single_hop | 0.0 | 0.5 | 0.5 | 0.5 | 1.0 | 1.0 |
| q14 | cross_component | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q15 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q16 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q17 | multi_hop | 0.5 | 1.0 | 1.0 | 0.5 | 1.0 | 1.0 |
| q18 | multi_hop | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q19 | single_hop | 0.5 | 0.5 | 0.5 | 1.0 | 0.5 | 0.5 |
| q20 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q21 | aggregation | 0.0 | 1.0 | 0.5 | 1.0 | 1.0 | 1.0 |
| q22 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q23 | multi_hop | 0.5 | 1.0 | 0.5 | 0.5 | 1.0 | 1.0 |
| q24 | unanswerable | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q25 | unanswerable | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

Prices come from PRICE_* in .env at run time (placeholders unless you set them); indexing cost is priced when the index is built. Latency = max(wall time, recorded LLM time): cache hits replay the original call latency.
