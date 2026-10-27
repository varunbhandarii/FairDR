"""Job and tenant attributes follow the registered streams and their pinned vectors."""

from decimal import Decimal

import pytest

from fairdr.workload.attributes import (
    job_power_permille,
    predicted_service_ms,
    tenant_priority,
    tenant_tiers,
)


def test_active_power_uses_the_registered_stream() -> None:
    assert job_power_permille(1, 0) == 842
    assert job_power_permille(1, 7) == 793


def test_tenant_tiers_use_the_registered_stream_in_byte_order() -> None:
    assert (tenant_priority("A", 0), tenant_priority("B", 0)) == (2, 0)
    assert (tenant_priority("A", 1), tenant_priority("B", 1)) == (1, 0)
    tiers = tenant_tiers(0, ["B", "A", "B"])
    assert [(tier.tenant, tier.tier) for tier in tiers] == [("A", 2), ("B", 0)]


@pytest.mark.parametrize(
    ("error", "predicted"),
    [("0", 3_600_000), ("0.10", 4_038_997), ("0.25", 4_696_963), ("0.50", 5_684_886)],
)
def test_predictions_share_one_normal_across_error_levels(error: str, predicted: int) -> None:
    assert predicted_service_ms(1, 3_600_000, 0, Decimal(error)) == predicted


def test_negative_prediction_error_is_rejected() -> None:
    with pytest.raises(ValueError):
        predicted_service_ms(1, 3_600_000, 0, Decimal("-0.1"))
