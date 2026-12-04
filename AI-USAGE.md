# How AI was used in this repository

This project was built in a pair-programming session with an AI assistant (Claude, Anthropic), working from the repository owner's goals, and the commit history declares it with `Co-Authored-By` trailers.

**What the AI did:** proposed the design, wrote the code, tests, datasets and documentation, ran the experiments (calibration, benchmark, scale), and diagnosed the failures that the experiments exposed.

**What the owner did:** chose the project and its scope (hybrid retrieval over Postgres/pgvector on top of an earlier repo), the constraints (zero cost, local embeddings with fastembed, public repository), how the work was split, and reviewed the results.

**How correctness is checked, independently of who wrote the code:** the tests (including tests against a real Postgres in CI), the evaluation sets with their documented roles, the quality ratchet, and the written limitations. When a result looked suspicious or disappointing it was investigated and reported rather than tuned away (see [docs/DECISIONS.md](docs/DECISIONS.md)).

If you are evaluating this repository, I would encourage you to read the tests and the decision log, and to ask the owner to walk through any module live.
