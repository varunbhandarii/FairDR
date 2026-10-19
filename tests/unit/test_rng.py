import math
import os
import subprocess
import sys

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
    ((0, "attr.priority_tier", "venus:1", 0), "6cee83ef289dfe46", (0, 2), 1),
    ((0, "pred.mix", "venus:1", 0), "a30c6c1827979ca0", (0, 9999), 3808),
    ((0, "placebo.pick", "e3:vcKeu:k0", 0), "c713a24f235af4ca", (0, 4), 0),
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
