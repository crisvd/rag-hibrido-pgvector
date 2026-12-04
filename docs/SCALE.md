# Scale experiment: Row-Level Security meets an HNSW index

`python tools/scale_experiment.py [N]` builds a throw-away database (`ragh_scale`) inside the compose Postgres with the production schema, loads **N random unit vectors** (default 10,000, 200 documents), and gives the role `hr` only **3%** of the rows. It then compares HNSW search settings against exact search as ground truth (40 random queries, top-10).

## Result (10,000 rows, `hr` sees 300 = 3.0%; HNSW build 2.7 s)

| Configuration | Rows returned (of 10 asked) | recall@10 | p50 |
|---------------|----------------------------:|----------:|----:|
| Planner's own choice (default) | 10.0 | 100% | 1.5 ms |
| **HNSW forced, `iterative_scan = off`** | **0.8** | **8%** | 1.5 ms |
| HNSW forced, `relaxed_order` | 10.0 | 83% | 6.7 ms |
| HNSW forced, `relaxed_order`, `ef_search = 200` | 10.0 | 87% | 7.4 ms |
| Exact scan (index disabled) | 10.0 | 100% | 6.2 ms |

## What it means

1. **How pgvector applies RLS to an HNSW search:** the index returns the nearest neighbours of the *whole* table, then the policy filters them. If the role sees a small slice, almost nothing survives: **8% recall, fewer rows than requested**. This fails *quietly*: no error, just a thin answer.
2. **`hnsw.iterative_scan` fixes the row count** (10 of 10) by continuing the scan until enough visible rows are found, at the cost of latency and with approximate recall (83-87%). The code sets it in every authorised transaction.
3. **On this data the planner avoided the problem by itself:** with a selective policy and an `ANALYZE`d table it chose an exact plan over the visible rows (100% recall), because that was cheaper than the index. The failure appears only when the index is chosen (moderate selectivity, much larger tables, or stale statistics).
4. **Exact search was as fast as the index at 10,000 rows** (6 ms). HNSW pays off at much larger sizes; I did not test those.
5. **Silent degradation risk:** `set_config('hnsw.iterative_scan', ...)` succeeds on any pgvector version, even when the setting does not exist. The application therefore checks the extension version at startup (`check_pgvector`, minimum 0.8) instead of trusting that the setting works.

## Caveats

- **Random vectors, not real text:** real embeddings cluster, which changes recall for both exact and approximate search.
- One slice size (3%) and one corpus size; 40 queries.
- Latencies come from a laptop with a busy Docker VM and about 11 GB of RAM; they are indicative, not benchmarks.
- I did not measure memory or index size at scale.
