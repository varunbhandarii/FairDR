"""Identity-keyed randomness interface; stream encoding awaits its owner."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class DrawKey:
    root_seed: int
    stream_name: str
    entity_id: str
    draw_index: int = 0


def derive_seed(key: DrawKey) -> int:
    raise NotImplementedError("Named RNG encoding must be agreed before implementation")
