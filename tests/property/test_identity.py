from hypothesis import given
from hypothesis import strategies as st

from fairdr.config import RunConfig
from fairdr.experiments.identity import canonical_config, make_run_identity

INPUTS = "0" * 64


@given(st.integers(min_value=0, max_value=2**63 - 2))
def test_config_order_is_irrelevant_and_changed_seed_changes_identity(seed: int) -> None:
    raw = {
        "root_seed": seed,
        "topology": {"tenants": [{"tenant": "A", "quota_gpus": 8, "node_ids": [0]}]},
    }
    first = RunConfig.model_validate(raw)
    reordered = RunConfig.model_validate(dict(reversed(list(raw.items()))))
    assert canonical_config(first) == canonical_config(reordered)
    changed = RunConfig.model_validate({**raw, "root_seed": seed + 1})
    assert make_run_identity(
        first, git_commit="a" * 40, lockfile=b"lock", inputs_sha256=INPUTS
    ).run_id != (
        make_run_identity(
            changed, git_commit="a" * 40, lockfile=b"lock", inputs_sha256=INPUTS
        ).run_id
    )
