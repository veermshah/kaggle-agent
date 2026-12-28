"""Exact score of a "Squares in Squares" submission, independent of the Rust packer.

`verify(path)` applies the rules of Kaggle's metric (metric/squares-in-squares): n rows per puzzle with square_id
0..n-1, plain decimal coordinates, and a pair of squares passes only if some face normal provably separates their
interiors. The metric charges a refused puzzle the plain grid; here it raises, because a file we made should never
contain one. Puzzles left out are legal and cost the grid side.

The metric proves separation with mpmath intervals at 50 to 500 digits. This file uses only the standard library:
fixed-point integers with a rigorous error bound, at 60, 200 and 500 digits. Two touching squares therefore pass
only if the contact is exact in the metric's sense too: both upright, coordinates that are finite binary fractions.
"""
from __future__ import annotations

import csv
import math
import re
import sys
from collections import defaultdict
from fractions import Fraction

MAX_N = 1000
DECIMAL = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")
FLOAT_MARGIN = 1e-8         # beyond this, f64 arithmetic settles a pair (the metric uses the same margin)
DIGITS = (60, 200, 500)


class InvalidSubmission(ValueError):
    pass


def parse(text: str, limit: float, where: str) -> Fraction:
    text = text.strip()
    if len(text) > 100 or not DECIMAL.fullmatch(text):
        raise InvalidSubmission(f"{where}: not a plain decimal: {text[:40]!r}")
    as_float = float(text)
    if not math.isfinite(as_float) or abs(as_float) > limit:
        raise InvalidSubmission(f"{where}: {text[:40]} is out of range")
    if as_float == 0.0 and Fraction(text) != 0:
        raise InvalidSubmission(f"{where}: {text[:40]} is too small to handle")
    return Fraction(text)


def binary(value: Fraction) -> bool:
    """True if an interval at the metric's precision can hold this value with zero width."""
    d = value.denominator
    return d & (d - 1) == 0 and abs(value.numerator).bit_length() <= 160


def sin_cos(angle: Fraction, one: int) -> tuple[int, int]:
    """sin and cos times `one`, each within 1000 units in the last place."""
    guard = 1 << 64
    scale = one * guard
    x = angle.numerator * scale // angle.denominator
    halvings = 12
    x >>= halvings
    x2 = x * x // scale
    s = term = x
    k = 1
    while term:
        term = -term * x2 // scale // ((k + 1) * (k + 2))
        if term == -1:      # floor division never reaches zero from below
            break
        s += term
        k += 2
    v = term = x2 // 2      # v = 1 - cos x keeps its digits while the angle is doubled back
    k = 2
    while term:
        term = -term * x2 // scale // ((k + 1) * (k + 2))
        if term == -1:
            break
        v += term
        k += 2
    for _ in range(halvings):
        s, v = 2 * (s - s * v // scale), 2 * (s * s // scale)
    return s // guard, (scale - v) // guard


class Square:
    __slots__ = ("x", "y", "a", "fx", "fy", "c", "s", "_exact")

    def __init__(self, x: Fraction, y: Fraction, a: Fraction, origin: tuple[Fraction, Fraction]):
        self.x, self.y, self.a = x, y, a
        self.fx, self.fy = float(x - origin[0]), float(y - origin[1])
        self.c, self.s = math.cos(float(a)), math.sin(float(a))
        self._exact: dict[int, tuple[int, int, int, int]] = {}

    def exact(self, digits: int) -> tuple[int, int, int, int]:
        """x, y, cos, sin as integers in units of 10**-digits."""
        if digits not in self._exact:
            one = 10 ** digits
            s, c = sin_cos(self.a, one)
            self._exact[digits] = (self.x.numerator * one // self.x.denominator,
                                   self.y.numerator * one // self.y.denominator, c, s)
        return self._exact[digits]


def separation(dx, dy, c1, s1, c2, s2, one=1.0, div=lambda v, d: v / d):
    """Largest gap over the four face normals, for floats or scaled integers."""
    dot, cross = div(c1 * c2 + s1 * s2, one), div(s1 * c2 - c1 * s2, one)
    twice = max(abs(dx * c1 + dy * s1), abs(dy * c1 - dx * s1), abs(dx * c2 + dy * s2), abs(dy * c2 - dx * s2))
    return div(2 * twice, one) - (one + abs(dot) + abs(cross))      # twice the gap


def separated(p: Square, q: Square) -> bool:
    gap = separation(q.fx - p.fx, q.fy - p.fy, p.c, p.s, q.c, q.s)
    if abs(gap) > 2 * FLOAT_MARGIN:
        return gap > 0
    if p.a == 0 and q.a == 0:
        exact = max(abs(q.x - p.x), abs(q.y - p.y)) - 1
        # An exact contact is provable only when no coordinate had to be rounded.
        return exact > Fraction(1, 10 ** 495) or (exact == 0 and all(map(binary, (p.x, p.y, q.x, q.y))))
    for digits in DIGITS:
        one = 10 ** digits
        (x1, y1, c1, s1), (x2, y2, c2, s2) = p.exact(digits), q.exact(digits)
        gap = separation(x2 - x1, y2 - y1, c1, s1, c2, s2, one, lambda v, d: v // d)
        error = 10 ** 6         # units in the last place; far above what the roundings can add up to
        if abs(gap) > error:
            return gap > 0
    return False


def side(squares: list[Square], digits: int = 60) -> float:
    one = 10 ** digits
    spans = []
    values = [s.exact(digits) for s in squares]
    for axis in (0, 1):
        half = [(abs(v[2]) + abs(v[3])) // 2 for v in values]
        spans.append(max(v[axis] + h for v, h in zip(values, half)) - min(v[axis] - h for v, h in zip(values, half)))
    return float(Fraction(max(spans), one))


def close_pairs(squares: list[Square]):
    """Pairs whose centres are at most sqrt(2) apart; no others can overlap."""
    cells = defaultdict(list)
    for i, s in enumerate(squares):
        cx, cy = math.floor(s.fx / 1.5), math.floor(s.fy / 1.5)
        for kx in (cx - 1, cx, cx + 1):
            for ky in (cy - 1, cy, cy + 1):
                for j in cells.get((kx, ky), ()):
                    if math.hypot(s.fx - squares[j].fx, s.fy - squares[j].fy) < 1.41422:
                        yield j, i
        cells[cx, cy].append(i)


def check_puzzle(n: int, rows: list[tuple[str, str, str, str]]) -> float:
    """Bounding side of puzzle n, or InvalidSubmission. Rows are (square_id, x, y, angle)."""
    by_id = {}
    for square_id, *pose in rows:
        try:
            by_id[int(square_id)] = pose
        except (TypeError, ValueError):
            raise InvalidSubmission(f"n={n}: bad square_id {square_id!r}") from None
    if len(rows) != n or set(by_id) != set(range(n)):
        raise InvalidSubmission(f"n={n}: needs exactly the square_ids 0..{n - 1}, got {len(rows)} rows")
    squares: list[Square] = []
    for i in range(n):
        x, y, a = by_id[i]
        where = f"n={n}, square {i}"
        x, y, a = parse(x, 1e4, where), parse(y, 1e4, where), parse(a, 100.0, where)
        squares.append(Square(x, y, a, (squares[0].x, squares[0].y) if squares else (x, y)))
    for i, j in close_pairs(squares):
        if not separated(squares[i], squares[j]):
            raise InvalidSubmission(f"n={n}: squares {i} and {j} overlap, or touch without proof")
    length = side(squares)
    if length < math.sqrt(n) - 1e-7:
        raise InvalidSubmission(f"n={n}: side {length} is below the area bound")
    return length


def sides(path: str) -> dict[int, float]:
    puzzles: dict[int, list] = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = {"id", "n", "square_id", "x", "y", "angle"} - set(reader.fieldnames or [])
        if missing:
            raise InvalidSubmission(f"Missing columns: {sorted(missing)}")
        ids = set()
        for number, row in enumerate(reader, start=2):
            try:
                n = int(row["n"])
            except (TypeError, ValueError):
                raise InvalidSubmission(f"Row {number}: invalid n {row['n']!r}") from None
            if not 1 <= n <= MAX_N:
                raise InvalidSubmission(f"Row {number}: n={n} is out of range")
            if row["id"] in ids:
                raise InvalidSubmission(f"Row {number}: id {row['id']!r} appears twice")
            ids.add(row["id"])
            puzzles[n].append((row["square_id"], row["x"] or "", row["y"] or "", row["angle"] or ""))
    if not puzzles:
        raise InvalidSubmission("The file has no rows")
    return {n: check_puzzle(n, rows) for n, rows in sorted(puzzles.items())}


def verify(path: str) -> float:
    """The competition score: the sum over n = 1..1000 of side / sqrt(n) - 1 (lower is better)."""
    found = sides(path)
    return sum(max(0.0, found.get(n, math.ceil(math.sqrt(n))) / math.sqrt(n) - 1.0) for n in range(1, MAX_N + 1))


if __name__ == "__main__":
    import json
    print(json.dumps({"score": verify(sys.argv[1])}))
