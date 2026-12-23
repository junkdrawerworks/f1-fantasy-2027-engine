"""A thin sparse model builder over ``scipy.optimize.milp`` (the HiGHS solver)."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array


class Infeasible(RuntimeError):
    pass


def solve_all(jobs: Iterable[Callable[[], object]]) -> list:
    """Run independent solves side by side; ``None`` for any that is infeasible.
    HiGHS works outside the GIL, so threads give a near-linear speed-up."""

    def attempt(job):
        try:
            return job()
        except Infeasible:
            return None

    with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        return list(pool.map(attempt, jobs))


class Model:
    """Maximise a linear objective. Variables are numpy arrays of column indices."""

    def __init__(self) -> None:
        self.n = 0
        self._gain: list[tuple[np.ndarray, np.ndarray]] = []
        self._lo: list[np.ndarray] = []
        self._hi: list[np.ndarray] = []
        self._int: list[np.ndarray] = []
        self._rows: list[np.ndarray] = []
        self._cols: list[np.ndarray] = []
        self._vals: list[np.ndarray] = []
        self._rhs_lo: list[float] = []
        self._rhs_hi: list[float] = []

    def var(self, shape, *, lo=0.0, hi=1.0, integer=True, gain=0.0) -> np.ndarray:
        size = int(np.prod(shape))
        index = np.arange(self.n, self.n + size).reshape(shape)
        self.n += size
        for store, value in ((self._lo, lo), (self._hi, hi)):
            store.append(np.broadcast_to(np.asarray(value, float), shape).ravel())
        self._int.append(np.full(size, int(integer)))
        self.gain(index, gain)
        return index

    def gain(self, index: np.ndarray, value) -> None:
        """Add ``value`` per unit of each variable to the objective (cumulative)."""
        index = np.atleast_1d(index)
        value = np.broadcast_to(np.asarray(value, float), index.shape)
        self._gain.append((index.ravel(), value.ravel()))

    def add(self, terms, lo=-np.inf, hi=np.inf) -> None:
        """One row: ``lo <= sum(coef * var) <= hi``. ``terms`` is ``[(coef, var), ...]`` where
        either side may be an array."""
        row = len(self._rhs_lo)
        for coef, index in terms:
            index = np.atleast_1d(index).ravel()
            self._cols.append(index)
            self._vals.append(np.broadcast_to(np.asarray(coef, float), index.shape).ravel())
            self._rows.append(np.full(index.size, row))
        self._rhs_lo.append(lo)
        self._rhs_hi.append(hi)

    def add_each(self, terms, lo=-np.inf, hi=np.inf) -> None:
        """One row per element: every variable array is matched up element by element."""
        size = max(np.size(index) for _, index in terms)
        start = len(self._rhs_lo)
        for coef, index in terms:
            index = np.broadcast_to(np.ravel(index), size) if np.size(index) == 1 else np.ravel(index)
            self._cols.append(index)
            self._vals.append(np.broadcast_to(np.asarray(coef, float).ravel(), size))
            self._rows.append(np.arange(start, start + size))
        self._rhs_lo.extend(np.broadcast_to(np.asarray(lo, float), size))
        self._rhs_hi.extend(np.broadcast_to(np.asarray(hi, float), size))

    def solve(self, *, time_limit: float = 30.0, gap: float = 1e-4) -> tuple[np.ndarray, float]:
        """Values and objective. Raises :class:`Infeasible` if there is no solution."""
        rows = coo_array(
            (np.concatenate(self._vals), (np.concatenate(self._rows), np.concatenate(self._cols))),
            shape=(len(self._rhs_lo), self.n),
        ).tocsr()
        cost = np.zeros(self.n)
        for index, value in self._gain:
            np.add.at(cost, index, -value)
        result = milp(
            cost,
            integrality=np.concatenate(self._int),
            bounds=Bounds(np.concatenate(self._lo), np.concatenate(self._hi)),
            constraints=LinearConstraint(rows, self._rhs_lo, self._rhs_hi),
            options={"time_limit": time_limit, "mip_rel_gap": gap},
        )
        if result.x is None:
            raise Infeasible(result.message)
        return result.x, -result.fun
