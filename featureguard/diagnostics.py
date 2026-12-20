"""Aggregate path observations by call site and explain one representative path."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Literal

from .domain import Location, Matrix
from .result import CheckResult, Diagnostic
from .state import Fit

Kind = Literal["match", "order", "contents", "unknown"]


@dataclass(frozen=True)
class Observation:
    fit: Fit | None
    actual: Matrix | None
    trace: tuple[tuple[str, Location], ...]

    @property
    def kind(self) -> Kind:
        if not self.fit or not self.fit.matrix or not self.actual:
            return "unknown"
        expected, actual = self.fit.matrix.names, self.actual.names
        if expected == actual:
            return "match"
        return "order" if Counter(expected) == Counter(actual) else "contents"

    def explain(self, at: Location, code: str, message: str) -> Diagnostic:
        related = list(self.trace)
        fitted = self.fit.matrix if self.fit else None
        if fitted and self.actual:
            message += " " + _difference(fitted.names, self.actual.names)
        elif not self.fit:
            message += " No known fit for this estimator on at least one path."
        elif not fitted:
            message += " The training columns are unknown."
        else:
            message += " The prediction columns are unknown."
        if self.fit:
            related.append(("fit", self.fit.at))
        if fitted:
            related.append(("fit features", fitted.origin))
        if self.actual:
            related.append(("prediction features", self.actual.origin))
        return Diagnostic(code, at, message, fitted.names if fitted else None,
                          self.actual.names if self.actual else None, tuple(related))


def _difference(expected: tuple[str, ...], actual: tuple[str, ...]) -> str:
    left, right = Counter(expected), Counter(actual)
    if left == right:
        for i, (want, got) in enumerate(zip(expected, actual), 1):
            if want != got:
                return f"First difference at position {i}: expected {want!r}, got {got!r}."
    parts = []
    for label, counts in (("Missing", left - right), ("Extra", right - left)):
        if counts:
            names = ", ".join(f"{name!r} x{n}" if n > 1 else repr(name) for name, n in counts.items())
            parts.append(f"{label}: {names}.")
    return " ".join(parts)


class Observations:
    """Keep at most one witness per kind, regardless of the number of paths."""

    def __init__(self) -> None:
        self.sites: set[Location] = set()
        self.witnesses: dict[Location, dict[Kind, Observation]] = defaultdict(dict)

    def predict(self, at: Location, obs: Observation) -> None:
        self.sites.add(at)
        self.witnesses[at].setdefault(obs.kind, obs)

    def unresolved(self, at: Location, trace: tuple[tuple[str, Location], ...]) -> None:
        # Count this path only if another path identifies a model at the same call.
        self.witnesses[at].setdefault("unknown", Observation(None, None, trace))

    def report(self, notes: set[tuple[Location, str]]) -> CheckResult:
        found = [Diagnostic("FG900", at, message) for at, message in notes]
        verified = 0
        for at in self.sites:
            outcomes = self.witnesses[at]
            kinds = outcomes.keys()
            if kinds == {"match"}:
                verified += 1
                continue
            # Prefer a name/count difference when it explains why this is FG002.
            if kinds == {"order"}:
                code, msg = "FG001", "Prediction uses the fitted feature names in a different order."
            elif kinds <= {"order", "contents"}:
                code, msg = "FG002", "Prediction feature schema differs from fit on all modeled paths."
            elif kinds & {"order", "contents"}:
                code, msg = "FG004", "Feature mismatch on some modeled paths. One example follows."
            else:
                code, msg = "FG003", "Cannot verify feature order."
            obs = next(outcomes[k] for k in ("contents", "order", "unknown") if k in outcomes)
            found.append(obs.explain(at, code, msg))
        found.sort(key=lambda d: (d.at, d.code, d.message))
        return CheckResult(tuple(found), len(self.sites), verified)
