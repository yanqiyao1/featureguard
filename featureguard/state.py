"""Per-path state. Aliases share an address, forks copy only the bindings and heaps."""

from __future__ import annotations

from dataclasses import dataclass, field

from .domain import (
    UNKNOWN, BoundMethod, Columns, Frame, Items, ListRef, Loc, Location, Matrix,
    Model, Symbol, Text, Unknown, Value, list_update,
)


@dataclass(frozen=True)
class Fit:
    at: Location
    matrix: Matrix | None


def contains(container: Value, value: Value) -> bool:
    """Check identity, including references captured by a receiver or argument pack."""
    if container is value:
        return True
    if isinstance(container, Items):
        return any(contains(v, value) for v in container.values)
    if isinstance(container, BoundMethod):
        return container.receiver is value
    return isinstance(container, Loc) and container.frame is value


@dataclass
class State:
    frames: list[dict[str, Value]]
    modules: dict[str, dict[str, Value]] = field(default_factory=dict)
    heap: dict[Model, Fit | None] = field(default_factory=dict)
    # Only writes need entries. An untouched list still holds its initial value.
    lists: dict[ListRef, Columns | Unknown] = field(default_factory=dict)
    guards: dict[tuple[int, str], bool] = field(default_factory=dict)
    trace: tuple[tuple[str, Location], ...] = ()
    returned: Value | None = None

    def fork(self) -> State:
        return State(
            frames=[f.copy() for f in self.frames],
            modules={k: v.copy() for k, v in self.modules.items()},
            heap=self.heap.copy(), lists=self.lists.copy(), guards=self.guards.copy(),
            trace=self.trace, returned=self.returned,
        )

    def bind(self, name: str, value: Value) -> None:
        level = len(self.frames) - 1
        self.frames[level][name] = value
        self.guards.pop((level, name), None)

    def record(self, label: str, at: Location) -> None:
        self.trace = (*self.trace[-5:], (label, at))

    def columns(self, ref: ListRef) -> Columns | Unknown:
        return self.lists.get(ref, ref.initial)

    def read(self, value: Value) -> Value:
        return self.columns(value) if isinstance(value, ListRef) else value

    def update_list(self, ref: ListRef, method: str, args: tuple[Value, ...], at: Location) -> bool:
        cols = self.columns(ref)
        if not isinstance(cols, Columns):
            return False
        updated = list_update(cols, method, tuple(self.read(v) for v in args))
        if updated is None:
            return False
        self.lists[ref] = updated
        self.record(f"list.{method}", at)
        return True

    def index_key(self, key: Value) -> Value:
        """Read a list at selection time, including the column axis of .loc[:, cols]."""
        if isinstance(key, Items):
            return Items(tuple(self.read(v) for v in key.values))
        return self.read(key)

    def havoc(self, value: Value) -> bool:
        """Forget facts reachable from an opaque write, including saved methods."""
        if isinstance(value, Items):
            for item in value.values:
                self.havoc(item)
        if isinstance(value, BoundMethod):
            return self.havoc(value.receiver)
        if isinstance(value, Loc):
            return self.havoc(value.frame)
        if isinstance(value, Model):
            self.heap[value] = None
            return True
        if isinstance(value, ListRef):
            self.lists[value] = UNKNOWN
            return True
        if not isinstance(value, (Matrix, Frame, Items)):
            return False
        for frame in (*self.frames, *self.modules.values()):
            for name, bound in frame.items():
                if contains(bound, value):
                    frame[name] = UNKNOWN
        return True


def join(paths: list[State], at: Location) -> State:
    """Merge a nonempty set of paths with the same return status after a cutoff."""
    base = paths[0].fork()
    base.guards.clear()
    base.trace = (("path budget join", at),)
    lost: list[Value] = []

    def common(values: list[Value]) -> Value:
        first = values[0]
        if all(v is first for v in values):
            return first
        if isinstance(first, (Text, Symbol, BoundMethod)) and all(v == first for v in values):
            return first
        lost.extend(values)
        if all(isinstance(v, Model) for v in values):
            return Model(at, summary=True)
        return UNKNOWN

    for i, frame in enumerate(base.frames):
        for name in set().union(*(s.frames[i] for s in paths)):
            frame[name] = common([s.frames[i].get(name, UNKNOWN) for s in paths])
    for module, frame in base.modules.items():
        for name in set().union(*(s.modules[module] for s in paths)):
            frame[name] = common([s.modules[module].get(name, UNKNOWN) for s in paths])
    for model in set().union(*(s.heap for s in paths)):
        fit = base.heap.get(model)
        base.heap[model] = fit if all(s.heap.get(model) == fit for s in paths) else None
    for ref in set().union(*(s.lists for s in paths)):
        cols = base.columns(ref)
        base.lists[ref] = cols if all(s.columns(ref) == cols for s in paths) else UNKNOWN
    if base.returned is not None:
        base.returned = common([s.returned for s in paths if s.returned is not None])
    # A later write through a discarded alias would be invisible. Invalidate
    # its possible targets now, after all heap entries have been joined.
    for value in lost:
        base.havoc(value)
    return base
