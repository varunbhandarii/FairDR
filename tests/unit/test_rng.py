import hashlib
import math
import os
import subprocess
import sys

import numpy as np
import pytest

from fairdr.rng import (
    DrawKey,
    derive_seed,
    generator,
    job_entity_id,
    key_bytes,
    key_digest,
    uniform_int,
)

INTEGER_VECTORS = [
    ((0, "attr.active_power_permille", "venus:1", 0), "2908f2c894ddc26c", (700, 870), 842),
    ((7, "attr.active_power_permille", "venus:1", 0), "6cad97a1cf922807", (700, 870), 793),
    ((0, "baseline.tenant_tier", "A", 0), "b47231a094d43891", (0, 2), 2),
    ((0, "baseline.tenant_tier", "B", 0), "8a537c044b2e4876", (0, 2), 0),
    ((1, "baseline.tenant_tier", "A", 0), "7ab182d0156260f7", (0, 2), 1),
    ((1, "baseline.tenant_tier", "B", 0), "2701f4bd9659de23", (0, 2), 0),
    ((0, "pred.mix", "venus:1", 0), "a30c6c1827979ca0", (0, 9999), 3808),
    ((0, "pred.mix", "venus:61", 0), "c96d0429c7ac628e", (0, 9999), 286),
    ((0, "placebo.pick", "e3:vcKeu:k0", 0), "c713a24f235af4ca", (0, 4), 0),
    (
        (0, "baseline.event_tenant_order", "A", 1),
        "02184ccedee27930",
        (0, 2**64 - 1),
        150955038903269680,
    ),
    (
        (0, "baseline.event_tenant_order", "B", 1),
        "0a9851bbde67943f",
        (0, 2**64 - 1),
        763450004171363391,
    ),
    (
        (0, "baseline.event_tenant_order", "A", 2),
        "7e67680f359a4bcb",
        (0, 2**64 - 1),
        9108363185913220043,
    ),
    (
        (0, "baseline.event_tenant_order", "B", 2),
        "5753b0ef7ed4e6bd",
        (0, 2**64 - 1),
        6292567647038269117,
    ),
]

NORMAL_VECTORS = [
    ((0, "pred.z", "venus:1", 0), 1.203370455690328),
    ((0, "pred.z", "venus:2", 0), 0.13317197234603445),
    ((1, "pred.z", "venus:1", 0), 0.5795859815757933),
]


def test_key_encoding_matches_the_published_vector() -> None:
    key = DrawKey(0, "attr.active_power_permille", "venus:1", 0)
    assert key_bytes(key) == b"fairdr-rng-v1|0|attr.active_power_permille|venus:1|0"
    assert key_digest(key).hex() == (
        "2908f2c894ddc26ced7bd5c47c7b63550a51adc2e070c504790f66b62dcf44e4"
    )
    assert derive_seed(key) == int.from_bytes(key_digest(key), "big")


@pytest.mark.parametrize(("fields", "prefix", "bounds", "expected"), INTEGER_VECTORS)
def test_integer_vectors(
    fields: tuple[int, str, str, int], prefix: str, bounds: tuple[int, int], expected: int
) -> None:
    key = DrawKey(*fields)
    assert key_digest(key)[:8].hex() == prefix
    assert uniform_int(key, *bounds) == expected


@pytest.mark.parametrize(("fields", "expected"), NORMAL_VECTORS)
def test_normal_vectors(fields: tuple[int, str, str, int], expected: float) -> None:
    assert generator(DrawKey(*fields)).standard_normal() == expected


def test_bootstrap_resample_stream_is_pinned() -> None:
    """Generator.integers is not guaranteed stable across NumPy releases; a change fails here."""
    resamples = generator(DrawKey(0, "boot.resample", "feasibility.S", 0)).integers(
        0, 30, size=(10_000, 30)
    )
    assert resamples.dtype == np.int64
    assert resamples[0].tolist() == [
        12, 5, 19, 6, 21, 5, 29, 15, 8, 23, 11, 25, 0, 14, 6,
        2, 24, 17, 12, 25, 0, 29, 22, 15, 13, 22, 7, 28, 7, 3,
    ]  # fmt: skip
    digest = hashlib.sha256(np.ascontiguousarray(resamples, dtype="<i8").tobytes()).hexdigest()
    assert digest == "0709c6bb2d92e393b351fc1d440bb80c7ffb3aa702564fb7dc14853369b068cf"


def test_prediction_error_vector_uses_one_shared_normal() -> None:
    z = generator(DrawKey(0, "pred.z", "venus:1", 0)).standard_normal()
    service_ms = 3_600_000
    expected = {0.10: 4_038_997, 0.25: 4_696_963, 0.50: 5_684_886}
    for error, predicted in expected.items():
        sigma = math.sqrt(math.log(1 + error**2))
        assert max(1, round(service_ms * math.exp(-(sigma**2) / 2 + sigma * z))) == predicted


@pytest.mark.parametrize(
    "fields",
    [
        (-1, "pred.z", "venus:1", 0),
        (True, "pred.z", "venus:1", 0),
        (0, "Pred.z", "venus:1", 0),
        (0, "pred|z", "venus:1", 0),
        (0, "pred.z", "venus 1", 0),
        (0, "pred.z", "venus|1", 0),
        (0, "pred.z", "", 0),
        (0, "pred.z", "venus:1", -1),
    ],
)
def test_malformed_keys_are_rejected(fields: tuple[object, object, object, object]) -> None:
    with pytest.raises(ValueError):
        DrawKey(*fields)  # type: ignore[arg-type]


def test_job_entity_ids_are_lowercase_cluster_and_integer_job() -> None:
    assert job_entity_id("Venus", 12345) == "venus:12345"
    with pytest.raises(ValueError):
        job_entity_id("venus", -1)


def test_uniform_int_rejects_empty_ranges() -> None:
    with pytest.raises(ValueError):
        uniform_int(DrawKey(0, "pred.mix", "venus:1"), 5, 4)


def test_values_do_not_depend_on_the_python_hash_seed() -> None:
    program = (
        "from fairdr.rng import DrawKey, derive_seed, generator\n"
        "key = DrawKey(3, 'pred.z', 'venus:42', 0)\n"
        "print(derive_seed(key), repr(generator(key).standard_normal()))\n"
    )
    outputs = set()
    for hash_seed in ("1", "2"):
        environment = {**os.environ, "PYTHONHASHSEED": hash_seed}
        completed = subprocess.run(
            [sys.executable, "-c", program],
            capture_output=True,
            check=True,
            env=environment,
            text=True,
        )
        outputs.add(completed.stdout)
    assert len(outputs) == 1


def test_early_termination_vector() -> None:
    key = DrawKey(0, "pred.early", "venus:1", 0)
    assert key_digest(key)[:8].hex() == "8ae9aea1107c7140"
    assert generator(key).uniform(0.05, 1.0) == 0.728046223243014
