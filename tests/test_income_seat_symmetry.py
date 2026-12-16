"""End-of-turn income keeps the two seats economically symmetric.

Income is paid to the player ending its turn, so each seat acts on its starting
cash on its first turn and both seats have received the same number of income
ticks before their n-th turn. Checked on every available engine backend, plus a
Python-vs-Rust parity check of the cash / stockpile sequence.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

from tests.golden.backend import EngineBackend, available_backends
from tests.golden.conftest import backend, write_map_json  # noqa: F401  (backend fixture)


def _map(tmp_path: Path) -> Path:
    # P0 home (1, 1) + satellite (3, 1); P1 home (9, 1) + satellite (7, 1).
    return write_map_json(tmp_path / "income.json", 12, 4, [[1, 1], [3, 1]], [[9, 1], [7, 1]], extra_land=[[5, 1]])


def _snapshot(e: Any) -> Tuple[int, Tuple[int, int], Tuple[int, int]]:
    st = e.canonical_state()
    cash = (st["players"][0]["cash"], st["players"][1]["cash"])
    stock = []
    for pos in ((3, 1), (7, 1)):
        port = next(p for p in st["ports"] if tuple(p["position"]) == pos)
        stock.append(port["stockpile"])
    return st["current_player"], cash, (stock[0], stock[1])


def _trace(backend: EngineBackend, tmp_path: Path, turns: int = 8) -> List[Tuple[int, Tuple[int, int], Tuple[int, int]]]:
    e = backend.create(_map(tmp_path))
    e.reset(seed=0)
    out = [_snapshot(e)]
    for _ in range(turns):
        e.step(backend.end_turn_action())
        out.append(_snapshot(e))
    return out


def test_each_seat_starts_its_first_turn_on_starting_cash(backend: EngineBackend, tmp_path: Path) -> None:
    tr = _trace(backend, tmp_path)
    assert tr[0] == (0, (250, 250), (0, 0))  # seat 0's first turn
    assert tr[1][0] == 1 and tr[1][1][1] == 250  # seat 1's first turn


def test_cash_and_stockpile_sequences_are_symmetric_across_seats(backend: EngineBackend, tmp_path: Path) -> None:
    tr = _trace(backend, tmp_path, turns=10)
    # At the start of seat s's n-th turn both seats have had n-1 income ticks.
    for n in range(1, 5):
        seat0 = tr[2 * (n - 1)]
        seat1 = tr[2 * (n - 1) + 1]
        assert seat0[0] == 0 and seat1[0] == 1
        assert seat0[1][0] == seat1[1][1], (n, seat0, seat1)
        assert seat0[2][0] == seat1[2][1], (n, seat0, seat1)
        # (The opponent's cash is not compared here: with end-of-turn income the
        # opponent has already been paid for the turn it just finished.)


def test_python_and_rust_income_sequences_match(tmp_path: Path) -> None:
    backends = {b.name: b for b in available_backends()}
    if "rust" not in backends or "python" not in backends:
        import pytest

        pytest.skip("needs both python and rust backends")
    py = _trace(backends["python"], tmp_path, turns=10)
    rs = _trace(backends["rust"], tmp_path, turns=10)
    assert py == rs
