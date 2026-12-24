"""The independent verifier for "Squares in Squares": it must accept what the metric proves and nothing else."""
import math

import pytest

from solvers.squares.verify import InvalidSubmission, check_puzzle, verify


def write(path, puzzles):
    lines = ["id,n,square_id,x,y,angle"]
    for n, rows in puzzles.items():
        lines += [f"{len(lines) - 1 + i},{n},{i},{x},{y},{a}" for i, (x, y, a) in enumerate(rows)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def rows(poses):
    return [(str(i), *p) for i, p in enumerate(poses)]


def grid_score(skip=()):
    return sum(math.ceil(math.sqrt(n)) / math.sqrt(n) - 1 for n in range(1, 1001) if n not in skip)


FAR = "2.20710678119"          # Goebel's packing with about 3e-12 of air
MIDDLE = "1.353553390595"
FIVE = [("0.5", "0.5", "0"), (FAR, "0.5", "0"), ("0.5", FAR, "0"), (FAR, FAR, "0"), (MIDDLE, MIDDLE, "0.7853981633974483")]


def test_missing_puzzles_cost_the_grid(tmp_path):
    path = write(tmp_path / "s.csv", {1: [("0.5", "0.5", "0")]})
    assert verify(path) == pytest.approx(grid_score(), abs=1e-12)


def test_five_squares(tmp_path):
    path = write(tmp_path / "s.csv", {5: FIVE})
    assert verify(path) == pytest.approx(grid_score({5}) + (2 + math.sqrt(0.5)) / math.sqrt(5) - 1, abs=1e-11)


def test_position_and_quarter_turns_do_not_matter():
    moved = [(str(float(x) + 64), str(float(y) - 32), repr(float(a) + math.pi / 2 if float(a) else 0.0)) for x, y, a in FIVE]
    assert check_puzzle(5, rows(moved)) == pytest.approx(2 + math.sqrt(0.5), abs=1e-11)


@pytest.mark.parametrize("second, ok", [
    ("1.5", True),                                  # exact contact of binary fractions
    ("1.4999999999999999999999999", False),         # overlap far below double precision
    ("1.50000000000000000000000000000000000001", True),
])
def test_contacts_are_decided_exactly(second, ok):
    poses = rows([("0.5", "0.5", "0"), (second, "0.5", "0")])
    if ok:
        assert check_puzzle(2, poses) == pytest.approx(2)
    else:
        with pytest.raises(InvalidSubmission):
            check_puzzle(2, poses)


def test_contact_that_intervals_cannot_prove_is_refused():
    with pytest.raises(InvalidSubmission):
        check_puzzle(2, rows([("0.1", "0.5", "0"), ("1.1", "0.5", "0")]))


@pytest.mark.parametrize("eps, ok", [("1e-40", True), ("-1e-40", False)])
def test_tilted_contacts_near_the_limit(eps, ok):
    # A square standing on its corner next to an upright one: the gap is x - 1/2 - sqrt(2)/2.
    from decimal import Decimal, getcontext
    getcontext().prec = 80
    x = Decimal("0.5") + Decimal("0.5") + Decimal(2).sqrt() / 2 + Decimal(eps)
    quarter = "0.78539816339744830961566084581987572104929234984377645524373614807695410157"
    poses = rows([("0.5", "0.5", "0"), (str(x), "0.5", quarter)])
    if ok:
        check_puzzle(2, poses)
    else:
        with pytest.raises(InvalidSubmission):
            check_puzzle(2, poses)


@pytest.mark.parametrize("bad", [
    [("0", "0.5", "0.5", "0")],                                     # a row is missing
    [("0", "0.5", "0.5", "0"), ("0", "1.5", "0.5", "0")],           # square_id twice
    [("0", "0.5", "0.5", "0"), ("1", "nan", "0.5", "0")],
    [("0", "0.5", "0.5", "0"), ("1", "3/2", "0.5", "0")],
    [("0", "0.5", "0.5", "0"), ("1", "20000", "0.5", "0")],
    [("0", "0.5", "0.5", "0"), ("1", "1.5", "0.5", "101")],
])
def test_malformed_puzzles_are_refused(bad):
    with pytest.raises(InvalidSubmission):
        check_puzzle(2, bad)


def test_file_level_errors(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("id,n,x,y,angle\n0,1,0.5,0.5,0\n", encoding="utf-8")
    with pytest.raises(InvalidSubmission):
        verify(str(path))
    path.write_text("id,n,square_id,x,y,angle\n0,1001,0,0.5,0.5,0\n", encoding="utf-8")
    with pytest.raises(InvalidSubmission):
        verify(str(path))
