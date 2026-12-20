"""Abstract values and pure transfer functions for feature-matrix construction.

Library identities come from resolved imports, never from spelling alone. The
unknown value means "no usable schema evidence", not "zero columns".
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import TypeAlias


@dataclass(frozen=True, order=True)
class Location:
    path: str
    line: int
    column: int


@dataclass(frozen=True)
class Unknown:
    pass


UNKNOWN = Unknown()

# Repeated self-concatenation can double memory at every statement.
_MAX_COLUMNS = 16_384


@dataclass(frozen=True)
class Text:
    value: str


@dataclass(frozen=True)
class Columns:
    """Immutable snapshot of ordered labels, not necessarily unique."""

    names: tuple[str, ...]
    is_tuple: bool = False


@dataclass(frozen=True, eq=False)
class ListRef:
    """An allocation, compared by identity even for two identical literals."""

    initial: Columns


@dataclass(frozen=True)
class Items:
    values: tuple[Value, ...]


@dataclass(frozen=True)
class Frame:
    """A pandas DataFrame with unknown underlying column labels."""


@dataclass(frozen=True)
class Matrix:
    names: tuple[str, ...]
    origin: Location
    # DataFrames can be projected a second time by name; ndarrays cannot.
    labeled: bool = False


@dataclass(frozen=True)
class Loc:
    frame: Frame | Matrix
    positional: bool = False


@dataclass(frozen=True, eq=False)
class Model:
    """An estimator allocation. A join may stand for several distinct objects."""

    site: Location
    summary: bool = False


@dataclass(frozen=True)
class Symbol:
    name: str


@dataclass(frozen=True)
class BoundMethod:
    """Python captures the object at attribute access, before the eventual call."""

    receiver: ListRef | Model
    name: str


Value: TypeAlias = (Unknown | Text | Columns | ListRef | Items | Frame | Matrix
                    | Loc | Model | Symbol | BoundMethod)


def literal(node: ast.AST, values: tuple[Value, ...]) -> Value:
    """Interpret immediate children in evaluation order; do not evaluate code."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return Text(node.value)
    if isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) == len(values):
        if any(isinstance(item, ast.Starred) for item in node.elts):
            return UNKNOWN
        if all(isinstance(v, Text) for v in values):
            return Columns(tuple(v.value for v in values), is_tuple=isinstance(node, ast.Tuple))
        return Items(values)
    return UNKNOWN


def attribute(base: Value, name: str) -> Value:
    if isinstance(base, Symbol):
        return Symbol(f"{base.name}.{name}")
    if isinstance(base, (ListRef, Model)):
        return BoundMethod(base, name)
    if isinstance(base, Matrix) and base.labeled and name == "values":
        return Matrix(base.names, base.origin)
    if name in {"loc", "iloc"} and (isinstance(base, Frame) or isinstance(base, Matrix) and base.labeled):
        return Loc(base, positional=name == "iloc")
    return UNKNOWN


def concatenate_columns(left: Value, right: Value) -> Value:
    """Unlike extend, + requires matching sequence types and never mutates either."""
    if not isinstance(left, Columns) or not isinstance(right, Columns):
        return UNKNOWN
    if left.is_tuple != right.is_tuple or len(left.names) + len(right.names) > _MAX_COLUMNS:
        return UNKNOWN
    result = Columns(left.names + right.names, left.is_tuple)
    return result if result.is_tuple else ListRef(result)


def list_update(cols: Columns, method: str, args: tuple[Value, ...]) -> Columns | None:
    """Return a new snapshot for a known in-place update, or defer to havoc."""
    names = cols.names
    if method == "reverse" and not args:
        return Columns(names[::-1])
    if method == "sort" and not args:
        return Columns(tuple(sorted(names)))
    if len(args) == 1:
        arg = args[0]
        if method == "append" and isinstance(arg, Text) and len(names) < _MAX_COLUMNS:
            return Columns((*names, arg.value))
        if method == "extend" and isinstance(arg, Columns):
            if len(names) + len(arg.names) <= _MAX_COLUMNS:
                return Columns(names + arg.names)
    return None


def _full_slice(node: ast.expr) -> bool:
    return (isinstance(node, ast.Slice)
            and node.lower is None and node.upper is None and node.step is None)


def _project(frame: Frame | Matrix, names: tuple[str, ...], at: Location) -> Value:
    if isinstance(frame, Matrix):
        if not frame.labeled:
            return UNKNOWN
        # In pandas, selecting a duplicated label returns all matching columns.
        # An absent label raises; neither case justifies a one-column witness.
        known = set(frame.names)
        if len(known) != len(frame.names) or not known.issuperset(names):
            return UNKNOWN
    return Matrix(names, at, labeled=True)


def _integer(node: ast.expr | None) -> int | None:
    """Read a signed literal. A boolean in an index list may be a mask."""
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        node = node.operand
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return sign * node.value
    return None


def _slice_names(names: tuple[str, ...], selector: ast.Slice) -> tuple[str, ...] | None:
    bounds = []
    for part in (selector.lower, selector.upper, selector.step):
        value = _integer(part)
        if part is not None and value is None:
            return None  # A dynamic bound cannot stand for an omitted one.
        bounds.append(value)
    return None if bounds[2] == 0 else names[slice(*bounds)]


def _positions(matrix: Matrix, selector: ast.expr, at: Location) -> Value:
    """Project known feature names with the same indexing rules as a tuple."""
    if isinstance(selector, ast.List):
        names = []
        width = len(matrix.names)
        for item in selector.elts:
            index = _integer(item)
            if index is None or not -width <= index < width:
                return UNKNOWN
            names.append(matrix.names[index])
        selected = tuple(names)
    elif isinstance(selector, ast.Slice):
        section = _slice_names(matrix.names, selector)
        if section is None:
            return UNKNOWN
        selected = section
    else:
        return UNKNOWN  # A scalar column index drops the feature axis.
    return Matrix(selected, at, labeled=matrix.labeled)


def subscript(base: Value, key: Value, node: ast.Subscript, at: Location) -> Value:
    if isinstance(base, Columns):
        if isinstance(node.slice, ast.Slice):
            names = _slice_names(base.names, node.slice)
            if names is None:
                return UNKNOWN
            return Columns(names, True) if base.is_tuple else ListRef(Columns(names))
        index = _integer(node.slice)
        if index is not None and -len(base.names) <= index < len(base.names):
            return Text(base.names[index])
        return UNKNOWN
    if isinstance(base, Items):
        index = _integer(node.slice)
        if index is not None and -len(base.values) <= index < len(base.values):
            return base.values[index]
        return UNKNOWN
    if isinstance(base, (Frame, Matrix)) and isinstance(key, Columns):
        # df["a", "b"] is one tuple-valued label, not the list ["a", "b"].
        if not key.is_tuple:
            return _project(base, key.names, at)

    axes = node.slice
    if not (isinstance(axes, ast.Tuple) and len(axes.elts) == 2 and _full_slice(axes.elts[0])):
        return UNKNOWN
    if isinstance(base, Matrix) and not base.labeled:
        return _positions(base, axes.elts[1], at)
    if isinstance(base, Loc):
        if base.positional:
            if isinstance(base.frame, Matrix):
                return _positions(base.frame, axes.elts[1], at)
            return UNKNOWN
        if (isinstance(key, Items) and len(key.values) == 2
                and isinstance(key.values[1], Columns) and not key.values[1].is_tuple):
            return _project(base.frame, key.values[1].names, at)
    return UNKNOWN


_PANDAS_FRAMES = frozenset(f"pandas.{name}" for name in (
    "DataFrame", "read_csv", "read_table", "read_parquet", "read_feather",
    "read_json", "read_sql", "read_sql_query", "read_sql_table", "read_excel",
))
_ESTIMATOR_MODULES = {
    "linear_model": ("LinearRegression", "LogisticRegression", "Ridge", "Lasso", "ElasticNet"),
    "ensemble": ("RandomForestClassifier", "RandomForestRegressor",
                 "GradientBoostingClassifier", "GradientBoostingRegressor"),
    "svm": ("SVC", "SVR", "LinearSVC", "LinearSVR"),
    "tree": ("DecisionTreeClassifier", "DecisionTreeRegressor"),
    "neighbors": ("KNeighborsClassifier", "KNeighborsRegressor"),
}
_ESTIMATORS = frozenset(f"sklearn.{mod}.{name}"
                        for mod, names in _ESTIMATOR_MODULES.items() for name in names)


def _pandas_frame(name: str, args: tuple[Value, ...], kwargs: dict[str, Value]) -> Value:
    if any(key in kwargs for key in ("chunksize", "iterator", "squeeze")):
        return UNKNOWN  # May produce a reader/generator/Series instead of a DataFrame.
    if name == "pandas.read_excel" and (len(args) > 1 or "sheet_name" in kwargs):
        return UNKNOWN  # None or multiple sheet names yield a dict of DataFrames.
    if name == "pandas.read_json" and "typ" in kwargs:
        if kwargs["typ"] != Text("frame"):
            return UNKNOWN
    return Frame()


def _stack(name: str, args: tuple[Value, ...], kwargs: dict[str, Value],
           node: ast.Call, at: Location) -> Value:
    params = {kw.arg: kw.value for kw in node.keywords}
    sequence_arg = "tup" if name == "numpy.hstack" else "arrays"
    allowed = {sequence_arg, "dtype", "casting"}
    matrices = args[0] if args else kwargs.get(sequence_arg)
    if args and sequence_arg in kwargs:
        return UNKNOWN
    if name == "numpy.concatenate":
        allowed.add("axis")
        if len(args) > 2 or len(args) == 2 and "axis" in kwargs:
            return UNKNOWN
        axis = node.args[1] if len(args) == 2 else params.get("axis")
        if _integer(axis) != 1:
            return UNKNOWN  # Default axis=0 stacks rows, not features.
    elif len(args) > 1:
        return UNKNOWN
    if not allowed.issuperset(params) or not isinstance(matrices, Items) or not matrices.values:
        return UNKNOWN
    names: list[str] = []
    for matrix in matrices.values:
        if not isinstance(matrix, Matrix) or len(names) + len(matrix.names) > _MAX_COLUMNS:
            return UNKNOWN
        names.extend(matrix.names)
    return Matrix(tuple(names), at)


def library_call(func: Value, receiver: Value, method: str, args: tuple[Value, ...],
                 kwargs: dict[str, Value], node: ast.Call, at: Location) -> Value:
    """Trusted summaries. Return UNKNOWN for unresolved calls or argument packs."""
    if any(isinstance(a, ast.Starred) for a in node.args) or any(
        kw.arg is None for kw in node.keywords
    ):
        return UNKNOWN
    if isinstance(receiver, Matrix) and receiver.labeled and method == "to_numpy":
        if (len(args) <= 3 and kwargs.keys() <= {"dtype", "copy", "na_value"}
                and kwargs.keys().isdisjoint(("dtype", "copy", "na_value")[:len(args)])):
            return Matrix(receiver.names, receiver.origin)
    if isinstance(func, Symbol):
        if func.name in _ESTIMATORS:
            return Model(at)
        if func.name in _PANDAS_FRAMES:
            return _pandas_frame(func.name, args, kwargs)
        if func.name in {"numpy.hstack", "numpy.concatenate"}:
            return _stack(func.name, args, kwargs, node, at)
        if func.name == "numpy.asarray" and len(args) == 1 and not kwargs:
            if isinstance(args[0], Matrix):
                return Matrix(args[0].names, args[0].origin)
    return UNKNOWN
