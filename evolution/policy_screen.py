"""Static screen for self-written policies.

Separate from the feature-module screen (experiments/custom_code.py) and stricter, because nobody reads a policy
before it runs. It allows named things instead of forbidding known-bad ones: every name taken from a module is on a
list, a module may only be used as `module.listed_name`, and every other name must be a listed builtin or defined in
the file. Only methods of ordinary objects are matched against a deny list, because their type is not known here.

This is a filter, not a sandbox. Python cannot be made safe by reading its source, so the policy also runs in a child
process without secrets, with few builtins and an audit hook (evolution/policy_child.py), and the parent validates
everything it returns.
"""
from __future__ import annotations

import ast
import builtins
from pathlib import Path

from agents.heuristic import HeuristicAgent

MAX_POLICY_BYTES = 64 * 1024
MAX_PROBLEMS = 20


def _names(text: str) -> frozenset[str]:
    return frozenset(text.split())


# What a policy may take from each module. Nothing here is itself a module: `statistics.sys`, `re.enum.sys` or
# `collections._sys` would otherwise lead straight to the operating system. functools.wraps and update_wrapper are
# left out on purpose: they copy attributes chosen by string, `__globals__` included.
MODULES: dict[str, frozenset[str]] = {
    "math": _names("""acos asin atan atan2 cbrt ceil comb copysign cos cosh degrees dist e erf erfc exp exp2 expm1 fabs
        factorial floor fmod fsum gamma gcd hypot inf isclose isfinite isinf isnan isqrt lcm lgamma log log10 log1p
        log2 nan perm pi pow prod radians remainder sin sinh sqrt sumprod tan tanh tau trunc"""),
    "re": _names("""compile escape findall finditer fullmatch match search split sub subn IGNORECASE I MULTILINE M
        DOTALL S VERBOSE X ASCII A"""),
    "itertools": _names("""accumulate batched chain combinations combinations_with_replacement compress count cycle
        dropwhile filterfalse groupby islice pairwise permutations product repeat starmap takewhile zip_longest"""),
    "collections": _names("ChainMap Counter OrderedDict defaultdict deque namedtuple"),
    "string": _names("ascii_letters ascii_lowercase ascii_uppercase digits hexdigits punctuation whitespace"),
    "functools": _names("cache cached_property cmp_to_key lru_cache partial reduce"),
    "statistics": _names("""NormalDist StatisticsError correlation covariance fmean geometric_mean harmonic_mean
        linear_regression mean median median_high median_low mode multimode pstdev pvariance quantiles stdev
        variance"""),
    "numpy": _names("""abs absolute add all allclose any arange argmax argmin argsort argwhere around array array_equal
        asarray atleast_1d atleast_2d average bincount bool_ ceil clip column_stack concatenate corrcoef cos cov cumprod
        cumsum diff digitize divide dot e empty errstate exp expm1 eye flatnonzero float32 float64 floor full
        full_like geomspace hstack inf int32 int64 interp isclose isfinite isin isinf isnan lexsort linspace log log10
        log1p log2 logical_and logical_not logical_or logspace max maximum mean median min minimum multiply nan
        nan_to_num nanargmax nanargmin nanmax nanmean nanmedian nanmin nanpercentile nanquantile nanstd nansum newaxis
        nonzero ones ones_like outer percentile pi polyfit polyval power prod ptp quantile ravel repeat reshape round
        searchsorted sign sin sort sqrt square stack std subtract sum tanh tile trapezoid unique unravel_index var
        vstack where zeros zeros_like"""),
    "numpy.random": _names("default_rng"),
    "numpy.linalg": _names("cholesky det eigh inv lstsq norm pinv qr solve svd"),
    "pandas": _names("DataFrame Series concat cut isna merge notna qcut to_numeric unique"),
}
# Modules a policy may only write `from X import name` for. The names of the repo are what a strategy needs.
FROM_ONLY: dict[str, frozenset[str]] = {
    "__future__": _names("annotations"),
    "typing": _names("Any Callable Dict Final Iterable Iterator List Mapping Optional Sequence Set Tuple Union"),
    "collections.abc": _names("Callable Iterable Iterator Mapping Sequence"),
    "agents.base": _names("Proposal ResearchContext"),
    "agents.heuristic": _names("""HeuristicAgent CARRY_EXCLUDE EXPLORATORY GENTF_MAX_SECONDS GENTF_MIN_ROWS
        GENTF_SECONDS_PER_CELL MAX_BINS MIN_ROWS_PER_VALUE NEURAL_ES_METRIC NEURAL_SECONDS NEVER_PARKED PRIORS
        SMALL_DATA_ROWS _arm_type _park_key"""),
    "experiments.features": _names("ORIGINAL_RECIPES RECIPES"),
    "experiments.spec": _names("SpecError fingerprint normalize_spec"),
    "experiments.tuning": _names("fit_to_space"),
    "models.neural": _names("GENERATIVE_FAMILIES NEURAL_FAMILIES TORCH_FAMILIES cpu_too_slow neural_available"),
    "models.tabular": _names("baseline_families get_family"),
}
IMPORTABLE = {**{m: names for m, names in MODULES.items() if "." not in m}, **FROM_ONLY}

SAFE_BUILTINS = _names("""ArithmeticError AssertionError AttributeError Exception False IndexError KeyError LookupError
    None NotImplemented NotImplementedError OverflowError RuntimeError StopIteration True TypeError ValueError
    ZeroDivisionError abs all any bool bytes callable chr classmethod dict divmod enumerate filter float format
    frozenset hash id int isinstance issubclass iter len list map max min next object ord pow print property range repr reversed
    round set slice sorted staticmethod str sum super tuple zip""")
FORBIDDEN_BUILTINS = frozenset(dir(builtins)) - SAFE_BUILTINS
METHODS = _names("__init__ __call__ __contains__ __eq__ __getitem__ __hash__ __iter__ __len__ __lt__ __next__ __repr__")

# Attributes refused on any object. Lists and dicts share names with files and paths, so `remove` is not here.
DENIED_ATTRS = _names("""
    format format_map mro obj with_traceback
    gi_frame gi_code gi_yieldfrom cr_frame cr_code cr_await cr_origin ag_frame ag_code ag_await
    tb_frame tb_next f_back f_builtins f_code f_globals f_locals f_trace func_globals func_code func_closure
    ctypes _ctypes cffi bit_generator tofile fromfile dump dumps load loads save savez savetxt loadtxt genfromtxt memmap
    fromregex ctypeslib DataSource f2py distutils resize setflags strides
    agg aggregate apply applymap transform eval query plot hist boxplot style pivot_table info
    to_clipboard to_csv to_excel to_feather to_gbq to_hdf to_html to_iceberg to_json to_latex to_markdown to_orc
    to_parquet to_pickle to_sql to_stata to_string to_typst to_xarray to_xml ExcelFile ExcelWriter HDFStore
    system popen startfile unlink rmtree rmdir mkdir makedirs environ getenv putenv modules
    fit predict""")
NAMEDTUPLE = _names("_asdict _fields _make _replace")


def read_source(path: Path) -> bytes:
    """At most one byte over the limit, so a huge file is refused without being read."""
    with open(path, "rb") as f:
        return f.read(MAX_POLICY_BYTES + 1)


def screen_policy(path: Path) -> list[str]:
    """Problems of a policy file, empty when it is clean."""
    try:
        return screen_source(read_source(Path(path)))[1]
    except OSError as exc:
        return [f"cannot read {Path(path).name}: {exc.strerror or exc}"]


def screen_source(data: bytes, rules: type[_Screen] | None = None) -> tuple[ast.Module | None, list[str]]:
    """The parsed policy and its problems. The child compiles this very tree, so what was screened is what runs."""
    if len(data) > MAX_POLICY_BYTES:
        return None, [f"larger than {MAX_POLICY_BYTES // 1024} KB"]
    try:
        tree = ast.parse(data.decode("utf-8-sig"))
        found = (rules or _Screen)(tree).run()
    except (SyntaxError, ValueError) as exc:
        return None, [f"does not parse: {exc}"]
    except (RecursionError, MemoryError):
        return None, ["nested too deeply"]
    problems = list(dict.fromkeys(f"line {line}: {text}" if line else text for line, text in sorted(found)))
    if len(problems) > MAX_PROBLEMS:
        problems = [*problems[:MAX_PROBLEMS], f"and {len(problems) - MAX_PROBLEMS} more"]
    return tree, problems


def _identifiers(node: ast.AST):
    """Every identifier in a node, wherever the grammar keeps it (names, arguments, imports, match patterns, ...)."""
    if isinstance(node, (ast.Constant, ast.TypeIgnore)):
        return
    for field, value in ast.iter_fields(node):
        if field != "type_comment":
            yield from (v for v in (value if isinstance(value, list) else [value]) if isinstance(v, str))


class _Screen:
    """The lists are class attributes, so that the screen for model code (autoresearch/screen.py) can have its own."""
    modules, from_only, denied, what = MODULES, FROM_ONLY, DENIED_ATTRS, "HeuristicAgent's"

    def __init__(self, tree: ast.Module):
        self.importable = {**{m: names for m, names in self.modules.items() if "." not in m}, **self.from_only}
        self.tree, self.nodes = tree, list(ast.walk(tree))
        self.parent = {child: node for node in self.nodes for child in ast.iter_child_nodes(node)}
        self.found: list[tuple[int, str]] = []
        self.aliases: dict[str, set[str]] = {}      # local name -> modules it may stand for
        self.bound: set[str] = set()                # names the file defines somewhere
        self.classes = {n.name for n in self.nodes if isinstance(n, ast.ClassDef)}
        self.private: set[str] = set()
        self._base()

    def _base(self) -> None:
        self.classes.add("HeuristicAgent")
        self.private |= {n for n in dir(HeuristicAgent) if n.startswith("_") and not n.startswith("__")}

    def say(self, node: ast.AST, text: str) -> None:
        self.found.append((getattr(node, "lineno", 0), text))

    def run(self) -> list[tuple[int, str]]:
        for node in self.nodes:
            self._collect(node)
        for node in self.nodes:
            self._dunders(node)
            if isinstance(node, ast.Name):
                self._name(node)
            elif isinstance(node, ast.Attribute):
                self._attribute(node)
            elif isinstance(node, ast.MatchClass):
                self.say(node, "class patterns read attributes; use isinstance")
            elif isinstance(node, (ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith, ast.Await)):
                self.say(node, "async code not allowed")
            elif isinstance(node, ast.ClassDef) and node.keywords:
                self.say(node, "class keywords such as metaclass not allowed")
        self._entry()
        return self.found

    def _collect(self, node: ast.AST) -> None:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            self._import(node)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            self.bound.add(node.name)
            self.private.add(node.name)
        elif isinstance(node, ast.arg):
            self.bound.add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            self.bound.add(node.id)
            if isinstance(self.parent.get(self.parent[node]), ast.ClassDef):
                self.private.add(node.id)
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store) and _is_self(node.value):
            self.private.add(node.attr)
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            self.bound.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            self.bound.add(node.rest)

    def _import(self, node: ast.Import | ast.ImportFrom) -> None:
        if not isinstance(self.parent.get(node), ast.Module):
            self.say(node, "imports belong at the top of the file")     # in a class body they become attributes
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name not in self.modules or "." in a.name:
                    hint = f"; use `from {a.name} import ...`" if a.name in self.from_only else ""
                    self.say(node, f"import of {a.name!r} not allowed{hint}")
                self.aliases.setdefault(a.asname or a.name.split(".")[0], set()).add(a.name)
            return
        module = node.module or ""
        if node.level or module not in self.importable:
            self.say(node, f"import from {'.' * node.level + module!r} not allowed")
            return
        for a in node.names:
            if a.name not in self.importable[module]:
                self.say(node, f"import of {a.name!r} from {module!r} not allowed")
            self.bound.add(a.asname or a.name)

    def _dunders(self, node: ast.AST) -> None:
        for name in _identifiers(node):
            if not name.startswith("__") or not name.strip("_"):
                continue
            if isinstance(node, ast.ImportFrom) and name == "__future__":
                continue
            if isinstance(node, ast.FunctionDef) and name in METHODS:
                continue
            if isinstance(node, ast.Attribute) and self._super_init(node):
                continue
            self.say(node, f"name {name!r} not allowed (two leading underscores)")

    def _super_init(self, node: ast.Attribute) -> bool:
        """`super().__init__(...)`, called on the spot, is the one dunder attribute a policy needs."""
        call, owner = self.parent.get(node), node.value
        return (node.attr == "__init__" and isinstance(call, ast.Call) and call.func is node
                and isinstance(owner, ast.Call) and isinstance(owner.func, ast.Name) and owner.func.id == "super")

    def _name(self, node: ast.Name) -> None:
        if node.id in self.aliases:
            use = self.parent.get(node)
            if not (isinstance(use, ast.Attribute) and use.value is node):
                self.say(node, f"module {node.id!r} may only be used as {node.id}.<name>")
        elif node.id in FORBIDDEN_BUILTINS:
            self.say(node, f"use of {node.id!r} not allowed")
        elif isinstance(node.ctx, ast.Load) and node.id not in self.bound and node.id not in SAFE_BUILTINS:
            self.say(node, f"name {node.id!r} is not defined in this file")

    def _attribute(self, node: ast.Attribute) -> None:
        modules = self._modules(node.value)
        if modules:
            for module in modules:
                self._module_attribute(node, module)
        elif node.attr in self.denied:
            self.say(node, f"attribute {node.attr!r} not allowed")
        elif node.attr.startswith("_") and not node.attr.startswith("__") and node.attr not in NAMEDTUPLE \
                and not (node.attr in self.private and self._own(node.value)):
            self.say(node, f"private attribute {node.attr!r}: only on self or a class, and only {self.what} or "
                           "one defined in this file")

    def _own(self, node: ast.expr) -> bool:
        """An object of the policy itself, as far as its spelling tells: self, super() or a class of this file."""
        if isinstance(node, ast.Call):
            return isinstance(node.func, ast.Name) and node.func.id in self.classes | {"super"}
        return _is_self(node) or (isinstance(node, ast.Name) and node.id in self.classes)

    def _module_attribute(self, node: ast.Attribute, module: str) -> None:
        inner = f"{module}.{node.attr}"
        if not isinstance(node.ctx, ast.Load):
            self.say(node, f"assigning to {inner} not allowed")
        elif inner in self.modules:
            use = self.parent.get(node)
            if not (isinstance(use, ast.Attribute) and use.value is node):
                self.say(node, f"module {inner!r} may only be used as {inner}.<name>")
        elif node.attr not in self.modules.get(module, ()):
            self.say(node, f"{inner} not allowed")

    def _modules(self, node: ast.expr) -> set[str]:
        """Modules an expression may stand for: an imported name, or a listed submodule of one."""
        if isinstance(node, ast.Name):
            return self.aliases.get(node.id, set())
        if isinstance(node, ast.Attribute):
            return {f"{m}.{node.attr}" for m in self._modules(node.value)} & self.modules.keys()
        return set()

    def _entry(self) -> None:
        imported = any(isinstance(n, ast.ImportFrom) and n.module == "agents.heuristic"
                       and any(a.name == "HeuristicAgent" and not a.asname for a in n.names) for n in self.tree.body)
        if not imported or not any(isinstance(n, ast.ClassDef) and n.name == "Policy" and any(
                isinstance(b, ast.Name) and b.id == "HeuristicAgent" for b in n.bases) for n in self.tree.body):
            self.found.append((0, "no top-level `class Policy(HeuristicAgent)` with HeuristicAgent imported from "
                                  "agents.heuristic"))


def _is_self(node: ast.expr) -> bool:
    return isinstance(node, ast.Name) and node.id in ("self", "cls")
