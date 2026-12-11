# Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
"""Golden-vector tests for trainer.features (docs/SPEC.md, "Net architecture").

Square numbering: a1=0..h8=63 (rank*8+file). Piece types P=0,N=1,B=2,R=3,
Q=4,K=5; absolute code = colour*6+type (White=0, Black=1).

Hand-computed golden vector (2315): White king e1 (sq 4) seeing its own
pawn e2 (sq 12). King file 4 >= 4, so squares are mirrored horizontally
(sq ^ 7) after orientation: pawn 12 ^ 7 = 11, bucket = rank(king')*4 +
file(king') = 0*4 + 3 = 3, relCode(own pawn) = 0.
index = 3*768 + 0*64 + 11 = 2315.

Black-perspective twin (also 2315): Black king e8 (sq 60) seeing its own
pawn e7 (sq 52). Orientation for Black is sq ^ 56: king 60^56 = 4 (the
e1-equivalent square), pawn 52^56 = 12; king file 4 >= 4 mirrors the pawn
12^7 = 11; relCode(own black pawn) = 0; bucket 3. Same formula -> 2315.
This is the expected colour-swap/vertical-mirror symmetry, so the test
asserts equality, not inequality.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make `trainer.features` importable both under pytest (repo root added via
# the package layout) and as a plain script (`python trainer/tests/...`).
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from trainer.features import (  # noqa: E402
    FT_INPUT,
    feature_index,
    features_for_perspective,
    king_bucket,
    orient_square,
    rel_code,
)


def _startpos_pieces() -> list[tuple[int, int]]:
    """Startpos pieces as (square a1=0, absolute colour*6+type), sorted by sq."""
    pieces: list[tuple[int, int]] = []
    pieces += [(sq, code) for sq, code in zip(range(0, 8), [3, 1, 2, 4, 5, 2, 1, 3])]
    pieces += [(sq, 0) for sq in range(8, 16)]  # white pawns a2..h2
    pieces += [(sq, 6) for sq in range(48, 56)]  # black pawns a7..h7
    pieces += [
        (sq, code) for sq, code in zip(range(56, 64), [9, 7, 8, 10, 11, 8, 7, 9])
    ]
    assert len(pieces) == 32
    return pieces


def _expect_value_error(fn, label: str) -> None:
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"expected ValueError: {label}")


def test_golden_white_king_e1_own_pawn_e2_is_2315() -> None:
    # Orientation primitives behind the hand computation.
    assert orient_square(True, 4) == 4  # White: identity
    assert king_bucket(True, 4) == 3  # e1: file 4 -> mirrored file 3, rank 0
    assert rel_code(0, True) == 0  # own white pawn

    assert feature_index(True, 4, 12, rel_code(0, True)) == 2315  # 3*768 + 0*64 + 11
    # Via the public per-perspective API, king first then pawn:
    # king e1 itself: 3*768 + 5*64 + (4^7=3) = 2627; pawn e2: 2315.
    assert features_for_perspective([(4, 5), (12, 0)], True) == [2627, 2315]


def test_golden_black_perspective_symmetry_is_also_2315() -> None:
    # Black king e8 (60), black pawn e7 (52): 60^56=4, 52^56=12, 12^7=11,
    # bucket 3, own-pawn relCode 0 -> 3*768 + 0*64 + 11 = 2315.
    assert orient_square(False, 60) == 4
    assert orient_square(False, 52) == 12
    assert king_bucket(False, 60) == 3
    assert rel_code(6, False) == 0  # own black pawn (abs code 6+0)

    assert feature_index(False, 60, 52, rel_code(6, False)) == 2315
    assert features_for_perspective([(60, 11), (52, 6)], False)[1] == 2315
    # Symmetry: the White golden vector above must agree exactly.
    assert feature_index(False, 60, 52, rel_code(6, False)) == feature_index(
        True, 4, 12, rel_code(0, True)
    )


def test_startpos_both_perspectives_32_each_and_equal_sets() -> None:
    pieces = _startpos_pieces()
    white_feats = features_for_perspective(pieces, True)
    black_feats = features_for_perspective(pieces, False)

    assert len(white_feats) == 32
    assert len(black_feats) == 32
    assert all(0 <= f < FT_INPUT for f in white_feats)
    assert all(0 <= f < FT_INPUT for f in black_feats)

    # Startpos is invariant under the Black vertical mirror (sq ^ 56)
    # composed with a colour swap: every White piece has a same-type
    # Black counterpart at sq ^ 56, and Black's perspective orients that
    # counterpart back to sq with the same relative code (own <-> own).
    # Hence the two perspective feature *sets* are identical. This is a
    # property of the symmetric startpos only -- do NOT assert inequality
    # here (the next test shows asymmetry breaks it).
    assert set(white_feats) == set(black_feats)
    assert len(set(white_feats)) == 32


def test_asymmetric_after_e4_feature_sets_differ() -> None:
    # 1.e4: white pawn e2 (12) -> e4 (28) breaks the mirror/colour symmetry.
    pieces = [(28, 0) if piece == (12, 0) else piece for piece in _startpos_pieces()]
    assert (28, 0) in pieces and (12, 0) not in pieces

    white_feats = features_for_perspective(pieces, True)
    black_feats = features_for_perspective(pieces, False)
    assert len(white_feats) == 32 and len(black_feats) == 32
    assert set(white_feats) != set(black_feats)


def test_features_for_perspective_preserves_input_order() -> None:
    # Deliberately unsorted input: pawn, king, rook. Expected values are
    # hand-computed for White king e1 (bucket 3, horizontal mirror sq^7):
    #   pawn e2 (12, own rel 0): 3*768 + 0*64 + (12^7=11) = 2315
    #   king e1 (4, own rel 5):  3*768 + 5*64 + (4^7=3)  = 2627
    #   rook a1 (0, own rel 3):  3*768 + 3*64 + (0^7=7)  = 2503
    given = [(12, 0), (4, 5), (0, 3)]
    assert features_for_perspective(given, True) == [2315, 2627, 2503]
    # Reversing the input reverses the output: no sorting/dedup is imposed.
    assert features_for_perspective(list(reversed(given)), True) == [2503, 2627, 2315]
    # Any iterable (e.g. a generator) is accepted and materialised once.
    assert features_for_perspective(iter(given), True) == [2315, 2627, 2503]


def test_missing_king_raises_value_error() -> None:
    # White perspective without a white king (abs code 5).
    _expect_value_error(
        lambda: features_for_perspective([(60, 11), (48, 6)], True),
        "white perspective, no white king",
    )
    # Black perspective without a black king (abs code 11).
    _expect_value_error(
        lambda: features_for_perspective([(4, 5), (12, 0)], False),
        "black perspective, no black king",
    )
    # Empty piece list has no king for either perspective.
    _expect_value_error(
        lambda: features_for_perspective([], True), "empty pieces, white perspective"
    )


if __name__ == "__main__":
    _tests = [
        (name, obj)
        for name, obj in globals().items()
        if name.startswith("test_") and callable(obj)
    ]
    for _name, _fn in _tests:
        _fn()
        print(f"PASS {_name}")
    print(f"test_features: {len(_tests)} passed")
