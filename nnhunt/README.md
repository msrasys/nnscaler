# nnhunt assertions on nnScaler 11894632

This branch is upstream `main` at 11894632 (#171) plus comments. It adds no code changes: every changed Python file has the same AST as before.

On 2026-12-28 we ran a 12-hour automated test of this commit with LLM testing agents (Claude Opus 5.5). Each agent took one area of nnScaler, built models and parallelization plans, and compared the parallelized training (loss, parameters, buffers, optimizer state after each step) with plain single-device PyTorch. While doing so an agent could record an **assertion**: a property it believed the code should satisfy, the function it is about, how it checked it, and whether it held.

- [`ASSERTIONS.md`](ASSERTIONS.md): all 615 assertions with their notes, grouped by file.
- [`assertions.jsonl`](assertions.jsonl): the same, one JSON object per line.
- In the code: 562 assertions are also a comment block (`# nnhunt assertions ...`) above the function or class they target, in 63 files. The other 53 target a whole file or a behaviour rather than one function, and are only in `ASSERTIONS.md`. Find the comments with `git grep -n 'nnhunt assertions'`.

## Fields

- `outcome`: `violated` (336) — the agent saw the property fail; `held` (263); `inconclusive` (16).
- `probe_mode`: how it was checked. `direct_e2e` (362) — by running a parallelized model end to end; `disposable_script` (138) — by a throwaway script, often against internal APIs; `code_reading` (115) — by reading the code only.
- `target`: the function or file, as the agent wrote it.
- `notes`: the agent's evidence. Words used there: `main` is this commit; `scw` is the branch `yomia/scw_fix`; `fixall` is this commit plus local fixes for 24 bugs we found earlier (not published); `known NN` is bug NN of that earlier list; `oracle` is the harness that compares with single-device PyTorch.

## Caveats

- The assertions are written by LLM agents and have not been reviewed one by one by a person. A separate LLM review grouped the violations into root causes and checked each against the code; a few spot checks by us agreed.
- `violated` does not always mean a wrong result: some violations are crashes, compile failures or internal invariants with no visible effect. A few outcomes are worded the opposite way (for example a statement that describes the defect, marked `held`).
- On 2026-12-30 we re-ran all failing cases on `main` b692d059 (#184). The 7 commits in between fixed none of the underlying problems.
