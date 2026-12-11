# Copyright (C) 2026 Vaibhav - nekofish. GPL-3.0-only. See LICENSE.
"""Pure-Python HalfKA-style feature encoding for nekofish (no torch).

Implements the feature contract in docs/SPEC.md, section
"Net architecture":

* Orientation for perspective ``P``: ``square' = square`` if ``P`` is
  White, else ``square ^ 56`` (vertical mirror).  The king square is
  oriented likewise.
* King buckets: if ``file(kingSq') >= 4`` mirror horizontally
  (``square' ^= 7`` for every piece and for ``kingSq'``);
  ``bucket = rank(king') * 4 + file(king')`` in ``0..31``.
* Relative piece code: ``(pieceColour == P ? 0 : 6) + type`` with
  ``type`` P=0, N=1, B=2, R=3, Q=4, K=5.  Data files store the absolute
  code ``colour * 6 + type``.
* Feature index: ``bucket * 768 + relCode * 64 + squareOriented`` where
  ``squareOriented`` is the orientation (vertical, then horizontal when
  applicable) of the piece square.  ``32 * 768 = 24576``.

Squares use ``a1 = 0 .. h8 = 63`` (``rank * 8 + file``), as in the SPEC
section "NKBIN001 training data": ``pieceSq`` holds square ``0..63``
with ``0xFF`` padding, and ``pieceCode`` holds the aligned absolute
``colour * 6 + type`` code.

This module is deliberately pure Python (no torch, no numpy) so the
encoding is portable and exactly reproducible; ``data.py`` owns any
record reading / ordering concerns (see :func:`record_pieces` and
:func:`features_for_perspective`).
"""

from __future__ import annotations

from typing import Iterable

__all__ = [
    "FT_INPUT",
    "L1",
    "KING_BUCKETS",
    "PIECE_TYPES",
    "orient_square",
    "king_bucket",
    "feature_index",
    "rel_code",
    "features_for_perspective",
    "stm_features",
    "both_perspectives",
    "record_pieces",
]

# SPEC "Net architecture" / "NKNN1 net file".
FT_INPUT = 24576  # 32 king buckets * 768 (12 relative codes * 64 squares)
L1 = 1024  # FT accumulator width; FT weight shape is [24576][1024].
KING_BUCKETS = 32
PIECE_TYPES = 6  # P=0, N=1, B=2, R=3, Q=4, K=5

_KING_TYPE = 5
_PADDING_SQUARE = 0xFF  # SPEC "NKBIN001 training data": u8 pieceSq padding.


def _checked_square(sq: int, name: str = "sq") -> int:
    """Return ``sq`` as a plain ``int``, requiring ``0 <= sq <= 63``."""
    sq_int = int(sq)
    if not 0 <= sq_int <= 63:
        raise ValueError(f"{name} must be in 0..63 (a1=0..h8=63), got {sq_int!r}")
    return sq_int


def orient_square(perspective_white: bool, sq: int) -> int:
    """Orient ``sq`` for a perspective (SPEC "Net architecture").

    Returns ``sq`` unchanged for the White perspective, else
    ``sq ^ 56`` (vertical mirror) for the Black perspective.
    """
    sq_int = _checked_square(sq)
    return sq_int if perspective_white else sq_int ^ 56


def king_bucket(perspective_white: bool, king_sq_abs: int) -> int:
    """Return the king bucket ``0..31`` (SPEC "Net architecture").

    The king square is first oriented for the perspective; if its file
    is ``>= 4`` it is mirrored horizontally (``file' = 7 - file``,
    equivalently ``kingSq' ^= 7``, rank unchanged).  The bucket is
    ``rank(king') * 4 + file(king')``.  After mirroring the file is
    always in ``0..3``, so the result is in ``0..31``.
    """
    king_oriented = orient_square(perspective_white, king_sq_abs)
    file_ = king_oriented & 7
    rank = king_oriented >> 3
    if file_ >= 4:
        file_ = 7 - file_
    return rank * 4 + file_


def rel_code(piece_abs_code: int, perspective_white: bool) -> int:
    """Return the perspective-relative piece code (SPEC "Net architecture").

    The absolute code is ``colour * 6 + type``.  Pieces of the
    perspective's own colour map to ``0 + type`` and the opponent's
    pieces to ``6 + type``, where ``type`` is P=0, N=1, B=2, R=3,
    Q=4, K=5.
    """
    code = int(piece_abs_code)
    if not 0 <= code < 2 * PIECE_TYPES:
        raise ValueError(
            f"piece_abs_code must be in 0..{2 * PIECE_TYPES - 1} "
            f"(colour*6+type), got {code!r}"
        )
    colour = code // PIECE_TYPES
    piece_type = code % PIECE_TYPES
    perspective_colour = 0 if perspective_white else 1
    if colour == perspective_colour:
        return piece_type
    return PIECE_TYPES + piece_type


def feature_index(
    perspective_white: bool,
    king_sq_abs: int,
    square_abs: int,
    rel_code: int,
) -> int:
    """Return one HalfKA feature index (SPEC "Net architecture").

    ``square_abs`` is oriented for the perspective; if the oriented
    king file is ``>= 4`` the oriented square is additionally mirrored
    horizontally (``square' ^= 7``).  The index is
    ``bucket * 768 + rel_code * 64 + square'`` and lies in
    ``[0, FT_INPUT)`` for valid inputs.
    """
    rel = int(rel_code)
    if not 0 <= rel < 2 * PIECE_TYPES:
        raise ValueError(
            f"rel_code must be in 0..{2 * PIECE_TYPES - 1}, got {rel!r}"
        )
    oriented_king = orient_square(perspective_white, king_sq_abs)
    oriented_square = orient_square(perspective_white, square_abs)
    if (oriented_king & 7) >= 4:
        oriented_square ^= 7
    bucket = king_bucket(perspective_white, king_sq_abs)
    return bucket * 768 + rel * 64 + oriented_square


def features_for_perspective(
    pieces: Iterable[tuple[int, int]],
    perspective_white: bool,
) -> list[int]:
    """Return feature indices for one perspective (SPEC "Net architecture").

    Args:
        pieces: Iterable of ``(sq_abs, abs_code)`` pairs, with
            ``sq_abs`` in ``0..63`` (``a1 = 0``) and ``abs_code`` the
            absolute ``colour * 6 + type`` code.  It may be any
            iterable (including a generator); it is materialised once.
        perspective_white: ``True`` for White's accumulator, ``False``
            for Black's.

    Returns:
        Feature indices in the exact order the pieces were given.
        This function deliberately does **not** sort or deduplicate:
        ordering of the returned list follows the caller's piece
        order, and ``data.py`` owns any ordering guarantee (SPEC
        "NKBIN001 training data" records store pieces sorted by
        square, but that is a record property, not re-imposed here).

    Raises:
        ValueError: If the perspective colour's king
            (``abs_code == (0 if White else 6) + 5``) is not present,
            or a square / code is out of range.
    """
    materialised = [(int(sq_abs), int(abs_code)) for sq_abs, abs_code in pieces]
    king_code = (0 if perspective_white else PIECE_TYPES) + _KING_TYPE
    king_sq_abs = next(
        (sq_abs for sq_abs, abs_code in materialised if abs_code == king_code),
        None,
    )
    if king_sq_abs is None:
        colour_name = "white" if perspective_white else "black"
        raise ValueError(
            f"missing {colour_name} king (abs_code {king_code}) in pieces"
        )
    if not 0 <= king_sq_abs <= 63:
        raise ValueError(f"king square out of range 0..63: {king_sq_abs}")
    # Audit H5 hot loop: orient the king ONCE (mirror decision + bucket),
    # then per piece only orient/mirror its own square. Identical results
    # to calling feature_index(rel_code(...)) per piece (test_features
    # golden vectors + exhaustive cross-checks guard the refactor).
    oriented_king = king_sq_abs if perspective_white else king_sq_abs ^ 56
    mirror = (oriented_king & 7) >= 4
    king_file = (oriented_king & 7) ^ 7 if mirror else (oriented_king & 7)
    bucket = (oriented_king >> 3) * 4 + king_file
    persp_colour = 0 if perspective_white else 1
    out: list[int] = []
    for sq_abs, abs_code in materialised:
        if not 0 <= sq_abs <= 63:
            raise ValueError(f"piece square out of range 0..63: {sq_abs}")
        if not 0 <= abs_code < 2 * PIECE_TYPES:
            raise ValueError(
                f"piece_abs_code must be in 0..{2 * PIECE_TYPES - 1}, got {abs_code!r}"
            )
        oriented_sq = sq_abs if perspective_white else sq_abs ^ 56
        if mirror:
            oriented_sq ^= 7
        rel = abs_code % PIECE_TYPES
        if abs_code // PIECE_TYPES != persp_colour:
            rel += PIECE_TYPES
        out.append(bucket * 768 + rel * 64 + oriented_sq)
    return out


def stm_features(
    pieces: Iterable[tuple[int, int]],
    stm_white: bool,
) -> list[int]:
    """Return feature indices for the side to move (SPEC "Net architecture").

    This is exactly :func:`features_for_perspective` with
    ``perspective_white = stm_white``: training uses the STM
    perspective only (SPEC "Python trainer contract").
    """
    return features_for_perspective(pieces, stm_white)


def both_perspectives(
    pieces: Iterable[tuple[int, int]],
) -> tuple[list[int], list[int]]:
    """Return ``(white_features, black_features)`` (SPEC "Net architecture").

    ``pieces`` is materialised once before use, so passing a one-shot
    iterable (e.g. a generator) is safe.
    """
    materialised = [(int(sq_abs), int(abs_code)) for sq_abs, abs_code in pieces]
    return (
        features_for_perspective(materialised, True),
        features_for_perspective(materialised, False),
    )


def record_pieces(
    piece_sq: Iterable[int],
    piece_code: Iterable[int],
    count_hint: int | None = None,
) -> list[tuple[int, int]]:
    """Zip NKBIN001 ``pieceSq``/``pieceCode`` arrays into piece pairs.

    Implements the record layout in SPEC "NKBIN001 training data":
    ``pieceSq`` holds squares ``0..63`` with ``0xFF`` padding, and
    ``pieceCode`` holds the aligned absolute ``colour * 6 + type``
    codes.  Pairs whose square is ``0xFF`` (padding) are skipped.
    Pairs are returned in the order given by the arrays (SPEC records
    are sorted by square; this function does not re-sort).

    Args:
        piece_sq: Squares (a ``bytes`` object of length 32 from a
            record, or any sequence/iterable of ints, works).
        piece_code: Aligned absolute piece codes.  ``zip`` stops at
            the shorter of the two iterables.
        count_hint: Optional expected number of real (non-padding)
            pieces.  When given, at most that many non-padding pairs
            are returned and scanning stops once that many have been
            collected.  ``None`` (default) collects all non-padding
            pairs.  The SPEC does not name this parameter; it is a
            caller convenience only and never changes which pairs
            qualify, only how many are taken.

    Raises:
        ValueError: If ``count_hint`` is negative, or a collected
            square is outside ``0..63`` (other than the ``0xFF``
            padding marker, which is skipped).
    """
    limit: int | None = None
    if count_hint is not None:
        limit = int(count_hint)
        if limit < 0:
            raise ValueError(f"count_hint must be >= 0, got {limit!r}")
        if limit == 0:
            return []
    result: list[tuple[int, int]] = []
    for sq_raw, code_raw in zip(piece_sq, piece_code):
        sq_abs = int(sq_raw)
        if sq_abs == _PADDING_SQUARE:
            continue
        result.append((_checked_square(sq_abs, "piece_sq"), int(code_raw)))
        if limit is not None and len(result) >= limit:
            break
    return result


if __name__ == "__main__":
    # Hand-verifiable self-checks against SPEC "Net architecture"
    # (a1=0 .. h8=63, square = rank*8 + file; type P=0 N=1 B=2 R=3 Q=4 K=5;
    # absolute code = colour*6 + type).

    # --- orient_square: White identity, Black vertical mirror sq ^ 56.
    assert orient_square(True, 0) == 0  # a1
    assert orient_square(True, 63) == 63  # h8
    assert orient_square(False, 0) == 56  # a1 -> a8
    assert orient_square(False, 63) == 7  # h8 -> h1

    # --- king_bucket: orient, mirror file if >= 4, bucket = rank*4 + file.
    # e1 = 4: file 4 -> mirrored file 3, rank 0 -> bucket 3.
    assert king_bucket(True, 4) == 3
    # a1 = 0: file 0, rank 0 -> bucket 0.
    assert king_bucket(True, 0) == 0
    # h1 = 7: file 7 -> mirrored file 0, rank 0 -> bucket 0.
    assert king_bucket(True, 7) == 0
    # e8 = 60 for Black: orient 60 ^ 56 = 4 (e1-like), file 4 -> 3 -> bucket 3.
    assert king_bucket(False, 60) == 3
    # a8 = 56 for Black: orient 56 ^ 56 = 0 -> bucket 0.
    assert king_bucket(False, 56) == 0

    # --- rel_code: own colour -> 0+type, opponent colour -> 6+type.
    assert rel_code(5, True) == 5  # own white king (type 5)
    assert rel_code(11, True) == 11  # enemy black king (6 + 5)
    assert rel_code(11, False) == 5  # own black king
    assert rel_code(0, False) == 6  # enemy white pawn (6 + 0)
    assert rel_code(6, False) == 0  # own black pawn

    # --- feature_index, hand-computed from the SPEC formula.
    # White king e1 (=4) seeing own pawn e2 (=12):
    #   orient: king 4 (file 4 >= 4 -> mirror), pawn 12;
    #   pawn mirrored: 12 ^ 7 = 11 (file 3, rank 1);
    #   bucket = 0*4 + 3 = 3;  rel_code(own pawn) = 0.
    #   index = 3*768 + 0*64 + 11 = 2315.
    assert feature_index(True, 4, 12, rel_code(0, True)) == 2315
    # White king e1 seeing own queen d1 (=3):
    #   queen mirrored: 3 ^ 7 = 4; bucket 3; rel_code(own queen) = 4.
    #   index = 3*768 + 4*64 + 4 = 2564.
    assert feature_index(True, 4, 3, rel_code(4, True)) == 2564
    # Same position seen by the white king itself:
    #   king mirrored: 4 ^ 7 = 3; bucket 3; rel_code(own king) = 5.
    #   index = 3*768 + 5*64 + 3 = 2627.
    assert feature_index(True, 4, 4, rel_code(5, True)) == 2627

    # Order is preserved exactly as given (no sorting/dedup): king
    # first in the input stays first even though its index is larger.
    assert features_for_perspective([(4, 5), (12, 0)], True) == [2627, 2315]

    # Missing perspective king is an error, not a silent empty result.
    try:
        features_for_perspective([(12, 0)], True)
    except ValueError:
        pass
    else:  # pragma: no cover - only reached if the check above is broken
        raise AssertionError("expected ValueError for missing white king")

    # --- Full startpos: 32 pieces (SPEC "NKBIN001 training data" squares).
    # White back rank a1..h1: R,N,B,Q,K,B,N,R -> codes 3,1,2,4,5,2,1,3.
    # White pawns a2..h2: code 0 on squares 8..15.
    # Black pawns a7..h7: code 6 on squares 48..55.
    # Black back rank a8..h8 colour 1: codes 9,7,8,10,11,8,7,9 on 56..63.
    startpos: list[tuple[int, int]] = []
    startpos += [(sq, code) for sq, code in zip(range(0, 8), [3, 1, 2, 4, 5, 2, 1, 3])]
    startpos += [(sq, 0) for sq in range(8, 16)]
    startpos += [(sq, 6) for sq in range(48, 56)]
    startpos += [(sq, code) for sq, code in zip(range(56, 64), [9, 7, 8, 10, 11, 8, 7, 9])]
    assert len(startpos) == 32

    white_feats = features_for_perspective(startpos, True)
    black_feats = features_for_perspective(startpos, False)
    assert len(stm_features(startpos, True)) == 32
    assert len(stm_features(startpos, False)) == 32
    assert len(white_feats) == 32 and len(black_feats) == 32
    assert all(0 <= f < FT_INPUT for f in white_feats)
    assert all(0 <= f < FT_INPUT for f in black_feats)
    assert len(set(white_feats)) == 32  # mirrored squares stay distinct
    assert both_perspectives(iter(startpos)) == (white_feats, black_feats)

    # Startpos is invariant under the Black vertical mirror composed
    # with a colour swap, so its two perspective feature *sets* are
    # identical (verified by hand: each White piece at sq maps to the
    # same-type Black piece at sq ^ 56, which Black's perspective
    # orients back to sq with the same relative code).  They differ
    # as soon as the position breaks that symmetry, e.g. after e2-e4.
    assert set(white_feats) == set(black_feats)
    asymmetric = [(28, 0) if piece == (12, 0) else piece for piece in startpos]
    asym_white = features_for_perspective(asymmetric, True)
    asym_black = features_for_perspective(asymmetric, False)
    assert set(asym_white) != set(asym_black)

    # --- record_pieces: zip aligned arrays, skip 0xFF padding squares.
    assert record_pieces([0, 8, 0xFF, 0xFF], [5, 0, 0, 0]) == [(0, 5), (8, 0)]
    assert record_pieces(bytes([4, 12, 0xFF]), bytes([5, 0, 0])) == [(4, 5), (12, 0)]
    assert record_pieces([0, 8, 0xFF], [5, 0, 99], count_hint=2) == [(0, 5), (8, 0)]
    assert record_pieces([0, 8], [5, 0], count_hint=1) == [(0, 5)]
    assert record_pieces([0, 8], [5, 0], count_hint=0) == []

    print(
        "features.py self-check OK: "
        f"startpos features=32, e1->e2 feature=2315, "
        f"FT_INPUT={FT_INPUT}, L1={L1}, KING_BUCKETS={KING_BUCKETS}, "
        f"PIECE_TYPES={PIECE_TYPES}"
    )
