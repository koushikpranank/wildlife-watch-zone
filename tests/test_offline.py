"""Check watch-zone geometry, review decisions, and temporal confirmation."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.classes import HUMAN, LIVESTOCK, WILD  # noqa: E402
from src.confirm import TemporalConfirmer  # noqa: E402
from src.decision import CLEAR, LIVESTOCK_PRESENT, PERSON_PRESENT, WILDLIFE, WILDLIFE_WITH_PERSON, decide  # noqa: E402
from src.zone import WatchZone  # noqa: E402


def test_rules():
    cases = [
        ({HUMAN}, PERSON_PRESENT),
        ({LIVESTOCK}, LIVESTOCK_PRESENT),
        ({WILD}, WILDLIFE),
        ({HUMAN, WILD}, WILDLIFE_WITH_PERSON),
        ({LIVESTOCK, WILD}, WILDLIFE),
        (set(), CLEAR),
    ]
    for confirmed, expected in cases:
        status, reason = decide(confirmed)
        assert status == expected, f"{confirmed} -> {status}, expected {expected}"
        assert reason


def test_confirmation():
    confirmer = TemporalConfirmer(confirm_frames=3, buffer_frames=5, accept_confidence=0.6)
    strong = {"cls": WILD, "confidence": 0.9}
    for _ in range(2):
        assert confirmer.update([strong]) == set()
    assert confirmer.update([strong]) == {WILD}
    confirmer.reset()
    for _ in range(5):
        assert confirmer.update([{"cls": WILD, "confidence": 0.45}]) == set()


def test_zone():
    zone = WatchZone(left=0.5, top=0.4, right=1, bottom=1)
    frame_shape = (100, 200, 3)
    assert zone.contains((80, 10, 120, 40), frame_shape)
    assert not zone.contains((0, 55, 150, 90), frame_shape)
    assert not zone.contains((125, 5, 160, 39), frame_shape)
    assert WatchZone().contains((180, 80, 200, 100), frame_shape)
    for invalid in ({"left": 0.5, "right": 0.5}, {"top": 0.7, "bottom": 0.4}):
        try:
            WatchZone(**invalid)
        except ValueError:
            continue
        raise AssertionError(f"Accepted invalid zone: {invalid}")


if __name__ == "__main__":
    test_rules()
    test_confirmation()
    test_zone()
    print("Review decisions, temporal confirmation, and watch-zone geometry passed.")
