# Contributing

Use the Python version and locked dependencies documented in the README. Work on a
feature branch, submit a pull request, and request the component owner's review.
Use feature names in branches, issues, and pull requests. Merge by squash after an
approval and both required CI checks pass. Avoid direct changes to `main`.

All policy inputs must remain immutable and omit true runtimes. Preserve explicit
state for snapshots, stable identifier tie-breaks, integer physical units, and
shared FIFO dispatch across policies. Runtime contracts that are not implemented
must fail explicitly.

Golden expected values need an independently checked derivation before being added
as test fixtures. Do not generate expected values from the implementation under test.
Run tests appropriate to a change and the CI commands in the README before review.

Keep analysis notebook outputs stripped. Do not commit raw traces, local results,
credentials, virtual environments, or caches. Keep third-party code and data license
attribution with their adapters; do not copy reference implementation code without
checking its license.
