import json

import pytest

from solvers.santa.verify import InvalidSubmission, run_program, verify


def run(program, starts=(3, 5), targets=(8, 40), limit=100, registers=4):
    return run_program(list(starts), list(targets), limit, registers, program)


def test_valid_programs():
    assert run([["+", 0, 1, 2], ["*", 2, 1, 3]]) == 2
    assert run([["+", 0, 1, 0], ["*", 0, 1, 0]]) == 2          # a target counts even if overwritten later
    assert run([], targets=(3,)) == 0                          # a starting value is already there
    assert run([["/", 0, 0, 2]], targets=(1,)) == 1
    assert run([["*", 0, 1, 2]], targets=(15,), limit=15) == 1


@pytest.mark.parametrize("program", [
    [["+", 0, 1, 2]],                                          # 40 is missing
    [["+", 0, 2, 2]],                                          # empty register
    [["-", 0, 1, 2]], [["-", 0, 0, 2]],                        # negative, zero
    [["/", 1, 0, 2]],                                          # not exact
    [["*", 0, 1, 2], ["*", 2, 2, 2]],                          # over the limit
    [["+", 0, 1, 4]], [["+", -1, 1, 2]], [["+", 0, True, 2]], [["+", 0, 1.0, 2]],
    [["%", 1, 0, 2]], [["+", 0, 1]], {"a": 1}, "x",
    [["+", 0, 0, 2]] * 4097,
])
def test_broken_rules(program):
    with pytest.raises(InvalidSubmission):
        run(program)


def write(path, header, rows):
    quoted = [",".join('"' + str(c).replace('"', '""') + '"' for c in row) for row in rows]
    path.write_text("\n".join([header, *quoted]) + "\n", encoding="utf-8")
    return str(path)


def test_whole_file(tmp_path, monkeypatch):
    write(tmp_path / "puzzles.csv", "id,starting_values,targets,value_limit,registers",
          [["a", "[3, 5]", "[8]", 100, 48], ["b", "[2]", "[4, 16]", 100, 48]])
    monkeypatch.setenv("KAGGLE_AGENT_DATA_DIR", str(tmp_path))
    a, b = json.dumps([["+", 0, 1, 2]]), json.dumps([["*", 0, 0, 1], ["*", 1, 1, 1]])
    out = tmp_path / "submission.csv"
    assert verify(write(out, "id,program", [["b", b], ["a", a]])) == 3.0
    for rows in ([["a", a]], [["a", a], ["b", b], ["b", b]], [["a", a], ["b", b], ["c", a]], [["a", a], ["b", a]],
                 [["a", a], ["b", "[["]], [["a", a], ["b", b + " " * 131_072]]):
        with pytest.raises(InvalidSubmission):
            verify(write(out, "id,program", rows))
    with pytest.raises(InvalidSubmission):
        verify(write(out, "id,programs", [["a", a], ["b", b]]))
