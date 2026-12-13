"""Machine-enforced CI architecture gate for TrackGen's 6-layer acyclic DAG.

Verifies that:
1. Every top-level module / subpackage under ``track_gen/`` is assigned to an explicit
   layer in :data:`ALLOWED_DEPS` (adding a new subpackage requires an explicit
   architectural placement).
2. The full runtime import graph — including function-local imports, excluding only
   ``if TYPE_CHECKING:`` blocks — has ZERO subpackage cycles and ZERO module-level
   cycles (Tarjan SCCs of size > 1 are empty).
3. Every cross-subpackage runtime import edge respects :data:`ALLOWED_DEPS` (strict
   layered DAG).
4. ``track_gen._src`` does not exist and zero files under ``track_gen/`` or ``tests/``
   import ``track_gen._src``.
5. Generic framework layers (``plugin/``, ``pipeline/``, ``stages/track.py``) contain
   zero code references (identifiers, attributes, or runtime string literals) to
   ``repulsive`` / ``RepulsiveBarriers``.
6. Deferred ``# noqa: PLC0415`` imports outside ``track_gen/testing/`` stay strictly
   within the explicit lazy-import allowlist (preventing cycle-hiding local imports
   from creeping back in).
"""
from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = ROOT / "track_gen"
TESTS_ROOT = ROOT / "tests"

# ---------------------------------------------------------------------------------------
# Layer specification (strict acyclic DAG: L0 -> L1a -> L1b -> L2* -> L3 -> L4* -> L5* -> L6)
# ---------------------------------------------------------------------------------------

_L0 = frozenset({"_types", "ops", "_version"})
_L1A = frozenset({"exec", "interop"})
_L1B = frozenset({"results"})
_L2D_BASE = frozenset({"props", "heightfield", "collision", "localize"})
_L2D_ALL = _L2D_BASE | frozenset({"checkpoints", "progress"})

ALLOWED_DEPS: dict[str, frozenset[str]] = {
    # L0: zero cross-subpackage runtime dependencies
    "_types": frozenset(),
    "ops": frozenset(),
    "_version": frozenset(),
    # L1a: execution & interop
    "exec": frozenset({"_types", "ops"}),
    "interop": frozenset({"_types", "ops", "exec"}),
    # L1b: result containers
    "results": frozenset({"_types", "ops", "exec"}),
    # L2a-c: plugin contract, seeds, pure kernels
    "plugin": frozenset({"_types", "ops", "exec"}),
    "seeds": frozenset({"_types", "ops", "exec"}),
    "_kernels": frozenset({"_types", "ops", "exec", "results", "plugin"}),
    # L2d: domain utilities (with strict internal DAG: props -> checkpoints -> progress)
    "props": frozenset({"_types", "ops", "exec", "results", "_kernels"}),
    "heightfield": frozenset({"_types", "ops", "exec", "results", "_kernels"}),
    "collision": frozenset({"_types", "ops", "exec", "results", "_kernels"}),
    "localize": frozenset({"_types", "ops", "exec", "results", "_kernels"}),
    "checkpoints": frozenset({"_types", "ops", "exec", "results", "_kernels", "props"}),
    "progress": frozenset({"_types", "ops", "exec", "results", "_kernels", "checkpoints"}),
    # L3: built-in stages
    "stages": frozenset({"_types", "ops", "exec", "results", "plugin", "_kernels"}),
    # L4a-b: pipeline compiler & stateful course tools
    "pipeline": frozenset({
        "_types", "ops", "exec", "results", "plugin", "seeds", "_kernels", "stages",
    }),
    "tools": frozenset({
        "_types", "ops", "exec", "results", "_kernels", "pipeline",
    }) | _L2D_ALL,
    # L5a-c: facades, Course orchestrator, top-level package exports
    "_facades": frozenset({
        "_types", "ops", "exec", "results", "plugin", "seeds", "pipeline",
    }),
    "course": frozenset({
        "_types", "ops", "exec", "results", "plugin", "_kernels", "tools", "_facades",
    }) | _L2D_ALL,
    "__init__": frozenset({
        "_types", "_version", "results", "_kernels", "tools", "_facades", "course",
    }) | _L2D_ALL,
    # L6: test & conformance harness (never imported by L0-L5)
    "testing": (
        _L0 | _L1A | _L1B | _L2D_ALL
        | frozenset({"plugin", "seeds", "_kernels", "stages", "pipeline", "tools", "_facades", "course"})
    ),
}

# Tight AST allowlist for function-local imports outside ``track_gen/testing/``
# (catches BOTH ``# noqa: PLC0415`` and un-annotated local imports so cycle-hiding
# deferred imports can never silently creep back in).
LOCAL_IMPORT_ALLOWLIST: dict[str, int] = {
    "track_gen/_facades/gate_generator.py": 4,   # keep `import track_gen` free of pipeline/plugin
    "track_gen/_facades/track_generator.py": 5,  # keep `import track_gen` free of pipeline/plugin
    "track_gen/_kernels/builtin_params.py": 2,   # lazy warp dtype lookup
    "track_gen/_kernels/warp_generate_gates.py": 2,  # lazy gate-gen helpers
    "track_gen/collision.py": 2,                 # lazy collision_sdf kernels
    "track_gen/course.py": 1,                    # keep `import track_gen` free of plugin
    "track_gen/exec/_compat.py": 7,              # Warp private/versioned module probing
    "track_gen/exec/context.py": 1,              # optional torch interop
    "track_gen/interop/__init__.py": 1,          # lazy submodule __getattr__
    "track_gen/interop/torch.py": 1,             # optional torch interop
    "track_gen/pipeline/spec.py": 1,             # pure data module; _jsonable only in to_dict
    "track_gen/stages/__init__.py": 4,           # lazy built-in stage registration
    "track_gen/tools/_component.py": 1,          # keep `import track_gen` free of pipeline/plugin
}

# Tight AST allowlist for dynamic imports (``importlib.import_module`` / ``__import__``).
DYNAMIC_IMPORT_ALLOWLIST: frozenset[str] = frozenset({
    "track_gen/__init__.py",           # lazy .pipeline.presets via __getattr__
    "track_gen/interop/__init__.py",   # lazy .torch submodule
    "track_gen/plugin/_registry.py",   # lazy built-in stage registration on first lookup
})


# ---------------------------------------------------------------------------------------
# AST import graph extractor
# ---------------------------------------------------------------------------------------

def _subpkg(mod: str) -> str:
    parts = mod.split(".")
    return "__init__" if len(parts) == 1 else parts[1]


def _resolve_import_candidates(cur_mod: str, is_pkg: bool, node: ast.AST,
                               root_pkg: str = "track_gen") -> list[str]:
    """Return candidate fully-qualified module names referenced by an Import / ImportFrom."""
    if isinstance(node, ast.Import):
        return [a.name for a in node.names if a.name == root_pkg or a.name.startswith(f"{root_pkg}.")]
    if isinstance(node, ast.ImportFrom):
        if node.level == 0:
            base = node.module or ""
        else:
            parts = cur_mod.split(".")
            base_parts = parts if is_pkg else parts[:-1]
            up = node.level - 1
            if up > len(base_parts):
                return []
            anchor = base_parts[: len(base_parts) - up] if up > 0 else base_parts
            base = ".".join(anchor + ([node.module] if node.module else []))
        if base != root_pkg and not base.startswith(f"{root_pkg}."):
            return []
        out = [base]
        for alias in node.names:
            if alias.name != "*":
                out.append(f"{base}.{alias.name}")
        return out
    return []


def _is_type_checking_guard(test: ast.expr) -> bool:
    return (
        (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING")
        or (isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING")
    )


def _collect_runtime_imports(tree: ast.AST, cur_mod: str, is_pkg: bool,
                             known_mods: set[str],
                             root_pkg: str = "track_gen") -> set[str]:
    """Collect all runtime internal module edges from ``tree`` (skipping ``if TYPE_CHECKING:``)."""
    edges: set[str] = set()

    class _Visitor(ast.NodeVisitor):
        def visit_If(self, node: ast.If) -> None:
            if _is_type_checking_guard(node.test):
                for stmt in node.orelse:
                    self.visit(stmt)
                return
            self.generic_visit(node)

        def _record(self, node: ast.AST) -> None:
            cands = _resolve_import_candidates(cur_mod, is_pkg, node, root_pkg=root_pkg)
            matched = [c for c in cands if c in known_mods]
            if len(matched) > 1:
                base = cands[0]
                specific = [m for m in matched if m != base]
                # Keep `base` too when an ImportFrom mixes a submodule with a package symbol
                # (e.g. `from ..stages import OPEN_KINDS, gates`), while dropping `base` for
                # pure submodule imports (`from . import submod`) to avoid false edges.
                non_mod_names = [c for c in cands[1:] if c not in known_mods]
                matched = (specific + ([base] if base in known_mods and non_mod_names else [])) or [base]
            for target in matched:
                if target != cur_mod:
                    edges.add(target)

        def visit_Import(self, node: ast.Import) -> None:
            self._record(node)

        def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
            self._record(node)

    _Visitor().visit(tree)
    return edges


def _tarjan_sccs(nodes: set[str], adj: dict[str, set[str]]) -> list[list[str]]:
    """Return strongly connected components of size > 1."""
    idx = 0
    stack: list[str] = []
    on_stack: set[str] = set()
    index: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    cycles: list[list[str]] = []

    def strongconnect(v: str) -> None:
        nonlocal idx
        index[v] = lowlink[v] = idx
        idx += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(adj.get(v, ())):
            if w not in index:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], index[w])
        if lowlink[v] == index[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            if len(comp) > 1:
                cycles.append(sorted(comp))

    for n in sorted(nodes):
        if n not in index:
            strongconnect(n)
    return cycles


def _build_package_graph() -> tuple[set[str], dict[str, set[str]], set[str], dict[str, set[str]]]:
    mod_files: dict[str, tuple[Path, bool]] = {}
    for p in sorted(PKG_ROOT.rglob("*.py")):
        rel = p.relative_to(ROOT).with_suffix("")
        parts = list(rel.parts)
        is_pkg = parts[-1] == "__init__"
        if is_pkg:
            parts = parts[:-1]
        mod_files[".".join(parts)] = (p, is_pkg)

    all_mods = set(mod_files)
    mod_edges: dict[str, set[str]] = defaultdict(set)
    pkg_edges: dict[str, set[str]] = defaultdict(set)
    for mod, (path, is_pkg) in sorted(mod_files.items()):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        targets = _collect_runtime_imports(tree, mod, is_pkg, all_mods)
        mod_edges[mod] = targets
        src_sp = _subpkg(mod)
        for dst in targets:
            dst_sp = _subpkg(dst)
            if dst_sp != src_sp:
                pkg_edges[src_sp].add(dst_sp)
    all_pkgs = {_subpkg(m) for m in all_mods}
    return all_mods, mod_edges, all_pkgs, pkg_edges


# ---------------------------------------------------------------------------------------
# Architecture invariants
# ---------------------------------------------------------------------------------------

def test_every_subpackage_is_registered_in_layer_matrix():
    _, _, all_pkgs, _ = _build_package_graph()
    unregistered = sorted(all_pkgs - set(ALLOWED_DEPS))
    stale = sorted(set(ALLOWED_DEPS) - all_pkgs)
    assert not unregistered, f"Unregistered track_gen subpackages (assign a layer): {unregistered}"
    assert not stale, f"Stale entries in ALLOWED_DEPS: {stale}"


def test_allowed_deps_matrix_itself_is_acyclic():
    cycles = _tarjan_sccs(set(ALLOWED_DEPS), {k: set(v) for k, v in ALLOWED_DEPS.items()})
    assert cycles == [], f"ALLOWED_DEPS contains a cycle: {cycles}"


def test_no_subpackage_cycles():
    _, _, all_pkgs, pkg_edges = _build_package_graph()
    cycles = _tarjan_sccs(all_pkgs, pkg_edges)
    assert cycles == [], f"Subpackage import cycles detected: {cycles}"


def test_no_module_level_cycles():
    all_mods, mod_edges, _, _ = _build_package_graph()
    cycles = _tarjan_sccs(all_mods, mod_edges)
    assert cycles == [], f"Module-level import cycles detected: {cycles}"


def test_strict_layer_dependencies():
    _, mod_edges, _, pkg_edges = _build_package_graph()
    violations: list[str] = []
    for src_sp, dsts in sorted(pkg_edges.items()):
        allowed = ALLOWED_DEPS[src_sp]
        for dst_sp in sorted(dsts - allowed):
            offending = sorted(
                f"{m} -> {d}"
                for m, targets in mod_edges.items()
                if _subpkg(m) == src_sp
                for d in targets
                if _subpkg(d) == dst_sp
            )
            violations.append(f"{src_sp} -> {dst_sp} (allowed: {sorted(allowed)}): {offending}")
    assert not violations, "Layer violation(s):\n" + "\n".join(violations)


def test_experimental_is_outside_package():
    assert not (PKG_ROOT / "_experimental").exists(), (
        "track_gen/_experimental must stay outside the shipped package (in experiments/)"
    )


def test_track_gen_src_is_eliminated():
    assert not (PKG_ROOT / "_src").exists(), "track_gen/_src must not exist"
    offenders: list[str] = []
    for base in (PKG_ROOT, TESTS_ROOT):
        for p in sorted(base.rglob("*.py")):
            tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        if a.name == "track_gen._src" or a.name.startswith("track_gen._src."):
                            offenders.append(f"{p.relative_to(ROOT)}:{node.lineno}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if mod == "track_gen._src" or mod.startswith("track_gen._src."):
                        offenders.append(f"{p.relative_to(ROOT)}:{node.lineno}")
    assert offenders == [], f"Found imports of deleted track_gen._src: {offenders}"


def test_legacy_config_surface_is_eliminated():
    """0.4 pure PipelineSpec cutover: deleted legacy modules and symbols must stay gone."""
    import track_gen
    from track_gen import course, pipeline, plugin

    for rel in (
        "_types/configs.py",
        "pipeline/legacy.py",
        "pipeline/_legacy_inflate.py",
        "plugin/_specs.py",
    ):
        assert not (PKG_ROOT / rel).exists(), f"Deleted legacy module reappeared: track_gen/{rel}"

    assert not hasattr(track_gen, "TrackGenConfig")
    assert not hasattr(track_gen, "GateGenConfig")
    assert not hasattr(course, "CourseConfig")
    assert not hasattr(course.Course, "from_config")
    assert not hasattr(plugin, "GeneratorSpec")
    assert not hasattr(plugin.Params, "from_legacy")
    assert not hasattr(pipeline, "legacy")

    banned = frozenset({
        "TrackGenConfig",
        "GateGenConfig",
        "CourseConfig",
        "GeneratorSpec",
        "_FlatParams",
        "from_legacy",
    })
    offenders: list[str] = []
    for path in sorted(PKG_ROOT.rglob("*.py")):
        rel = path.relative_to(PKG_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in banned:
                offenders.append(f"track_gen/{rel}:{node.lineno} Name({node.id})")
            elif isinstance(node, ast.Attribute) and node.attr in banned:
                offenders.append(f"track_gen/{rel}:{node.lineno} Attribute({node.attr})")
            elif isinstance(node, ast.ClassDef) and node.name in banned:
                offenders.append(f"track_gen/{rel}:{node.lineno} ClassDef({node.name})")
            elif isinstance(node, ast.FunctionDef) and node.name in banned:
                offenders.append(f"track_gen/{rel}:{node.lineno} FunctionDef({node.name})")
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name in banned or (alias.asname and alias.asname in banned):
                        offenders.append(f"track_gen/{rel}:{node.lineno} ImportFrom({alias.name})")
    assert offenders == [], f"Deleted legacy symbols referenced in track_gen/: {offenders}"


def _docstring_nodes(tree: ast.AST) -> set[int]:
    """Return ``id()`` of AST Constant nodes that are module/class/function docstrings."""
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                ids.add(id(node.body[0].value))
    return ids


def test_no_repulsive_special_casing_in_generic_layers():
    """Generic layers (plugin/, pipeline/, stages/track.py) must contain zero code
    references (identifiers, attributes, or non-docstring string literals) to
    ``repulsive`` or ``RepulsiveBarriers``."""
    targets = [
        *sorted((PKG_ROOT / "plugin").rglob("*.py")),
        *sorted((PKG_ROOT / "pipeline").rglob("*.py")),
        PKG_ROOT / "stages" / "track.py",
    ]
    hits: list[str] = []
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        doc_ids = _docstring_nodes(tree)
        rel = path.relative_to(ROOT).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and "repulsive" in node.id.lower():
                hits.append(f"{rel}:{node.lineno} Name({node.id!r})")
            elif isinstance(node, ast.Attribute) and "repulsive" in node.attr.lower():
                hits.append(f"{rel}:{node.lineno} Attr({node.attr!r})")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and \
                    "repulsive" in node.name.lower():
                hits.append(f"{rel}:{node.lineno} Def({node.name!r})")
            elif isinstance(node, ast.arg) and "repulsive" in node.arg.lower():
                hits.append(f"{rel}:{node.lineno} Arg({node.arg!r})")
            elif isinstance(node, ast.keyword) and node.arg and "repulsive" in node.arg.lower():
                hits.append(f"{rel}:{node.lineno} Kwarg({node.arg!r})")
            elif isinstance(node, ast.Import):
                for a in node.names:
                    if "repulsive" in a.name.lower() or (a.asname and "repulsive" in a.asname.lower()):
                        hits.append(f"{rel}:{node.lineno} Import({a.name!r})")
            elif isinstance(node, ast.ImportFrom):
                if node.module and "repulsive" in node.module.lower():
                    hits.append(f"{rel}:{node.lineno} ImportFrom({node.module!r})")
                for a in node.names:
                    if "repulsive" in a.name.lower() or (a.asname and "repulsive" in a.asname.lower()):
                        hits.append(f"{rel}:{node.lineno} ImportFrom({a.name!r})")
            elif (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in doc_ids
                and "repulsive" in node.value.lower()
            ):
                hits.append(f"{rel}:{node.lineno} Str({node.value!r})")
    assert hits == [], "Repulsive special-casing leaked into generic layers:\n" + "\n".join(hits)


def test_function_local_import_allowlist_stays_tight():
    """Every function-local ``import`` / ``from ... import`` outside
    ``track_gen/testing/`` (annotated with ``# noqa: PLC0415`` or not) must stay
    within :data:`LOCAL_IMPORT_ALLOWLIST`."""
    counts: dict[str, int] = defaultdict(int)
    for p in sorted(PKG_ROOT.rglob("*.py")):
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith("track_gen/testing/"):
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))

        class _LocalFinder(ast.NodeVisitor):
            def __init__(self) -> None:
                self.depth = 0

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                self.depth += 1
                self.generic_visit(node)
                self.depth -= 1

            visit_AsyncFunctionDef = visit_FunctionDef

            def visit_Import(self, node: ast.Import) -> None:
                if self.depth > 0:
                    counts[rel] += 1

            def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
                if self.depth > 0:
                    counts[rel] += 1

        _LocalFinder().visit(tree)

    unexpected = sorted(set(counts) - set(LOCAL_IMPORT_ALLOWLIST))
    over_budget = [
        f"{path}: {counts[path]} > allowed {LOCAL_IMPORT_ALLOWLIST[path]}"
        for path in sorted(set(counts) & set(LOCAL_IMPORT_ALLOWLIST))
        if counts[path] > LOCAL_IMPORT_ALLOWLIST[path]
    ]
    assert not unexpected, (
        "Unallowlisted function-local import(s) — hoist to module top level "
        f"or justify in LOCAL_IMPORT_ALLOWLIST: {unexpected}"
    )
    assert not over_budget, f"Function-local import budget exceeded: {over_budget}"


def test_dynamic_imports_stay_allowlisted():
    """``importlib.import_module`` and ``__import__`` must stay strictly within
    :data:`DYNAMIC_IMPORT_ALLOWLIST` so dynamic imports cannot bypass the DAG gate."""
    offenders: list[str] = []
    for p in sorted(PKG_ROOT.rglob("*.py")):
        rel = p.relative_to(ROOT).as_posix()
        if rel in DYNAMIC_IMPORT_ALLOWLIST:
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Name) and fn.id in ("__import__", "import_module"):
                    offenders.append(f"{rel}:{node.lineno} {fn.id}()")
                elif isinstance(fn, ast.Attribute) and fn.attr == "import_module":
                    offenders.append(f"{rel}:{node.lineno} .{fn.attr}()")
    assert not offenders, (
        "Unallowlisted dynamic import(s) could bypass the AST layer gate:\n"
        + "\n".join(offenders)
    )


def test_code_quality_and_compat_purge_gates():
    """Enforce the v0.4 dead-code, compat-shim, and archaeology purge gates."""
    from track_gen import PerEnvSeededRNG

    # 1. Deleted files / directories stay gone.
    assert not (PKG_ROOT / "_kernels" / "rng_kernels.py").exists()
    assert not (PKG_ROOT / "_experimental").exists()

    # 2. Slim PerEnvSeededRNG contract.
    assert not hasattr(PerEnvSeededRNG, "states_warp")
    assert not hasattr(PerEnvSeededRNG, "to_tuple")
    leaked_samplers = [
        a for a in dir(PerEnvSeededRNG)
        if a.startswith("sample_") and a.endswith("_warp")
    ]
    assert not leaked_samplers, f"Unexpected PerEnvSeededRNG warp samplers: {leaked_samplers}"

    # 3-5. Source-level hygiene across track_gen/**/*.py.
    # Match across newlines too so wrapped docstrings like "roadmap\nPR13d" cannot slip past.
    archaeology_re = re.compile(
        r"(?:roadmap\s+PR\d+|0\.2\.0\.dev\d+|\bPR(?:[89]|1[0-5])[a-z]?\b)",
        re.IGNORECASE,
    )
    banned_defs = frozenset({
        "RelaxScratch",
        "InflateScratch",
        "_finalize_frame_k",
        "_finalize_validity_k",
    })
    allowed_sync_importers = frozenset({"track_gen/_types/__init__.py"})

    archaeology_hits: list[str] = []
    sync_hits: list[str] = []
    def_hits: list[str] = []

    for path in sorted(PKG_ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        for m in archaeology_re.finditer(text):
            lineno = text.count("\n", 0, m.start()) + 1
            snippet = m.group(0).replace("\n", " ")
            archaeology_hits.append(f"{rel}:{lineno}: {snippet!r}")
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name in banned_defs:
                    def_hits.append(f"{rel}:{node.lineno}: {type(node).__name__}({node.name})")
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id in banned_defs:
                        def_hits.append(f"{rel}:{node.lineno}: Assign({tgt.id})")
            elif isinstance(node, ast.AnnAssign):
                if isinstance(node.target, ast.Name) and node.target.id in banned_defs:
                    def_hits.append(f"{rel}:{node.lineno}: AnnAssign({node.target.id})")
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    bound = alias.asname or alias.name
                    if alias.name in banned_defs or bound in banned_defs:
                        def_hits.append(f"{rel}:{node.lineno}: ImportFrom({alias.name})")
                    if alias.name == "_sync" and rel not in allowed_sync_importers:
                        sync_hits.append(f"{rel}:{node.lineno}: from {node.module} import _sync")

    assert not archaeology_hits, (
        "Found historical roadmap PR / 0.2.0.dev archaeology in track_gen/:\n"
        + "\n".join(archaeology_hits[:20])
        + (f"\n... ({len(archaeology_hits)} total)" if len(archaeology_hits) > 20 else "")
    )
    assert not sync_hits, "Found unauthorized _sync imports in track_gen/:\n" + "\n".join(sync_hits)
    assert not def_hits, "Found deleted scratch/gate kernel symbols in track_gen/:\n" + "\n".join(def_hits)


# ---------------------------------------------------------------------------------------
# Self-tests for the AST resolver and cycle detector
# ---------------------------------------------------------------------------------------

def test_ast_resolver_handles_relative_local_and_type_checking_imports():
    known = {
        "pkg",
        "pkg.a",
        "pkg.a.x",
        "pkg.b",
        "pkg.b.y",
        "pkg.c",
    }
    # Non-package module pkg.a.x doing relative + local + TYPE_CHECKING imports
    src_leaf = """
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from ..c import something
else:
    from .. import b

def helper():
    from ..b import y
    return y
"""
    edges_leaf = _collect_runtime_imports(
        ast.parse(src_leaf), "pkg.a.x", is_pkg=False, known_mods=known, root_pkg="pkg",
    )
    assert edges_leaf == {"pkg.b", "pkg.b.y"}
    assert "pkg.c" not in edges_leaf

    # Package __init__.py (pkg.a) doing `from . import x` and `from .. import c`
    src_pkg = """
from . import x
async def run():
    from .. import c
    return c
"""
    edges_pkg = _collect_runtime_imports(
        ast.parse(src_pkg), "pkg.a", is_pkg=True, known_mods=known, root_pkg="pkg",
    )
    assert edges_pkg == {"pkg.a.x", "pkg.c"}

    # Cycle detector catches both 2-cycles and 3-cycles, ignores DAGs
    assert _tarjan_sccs({"a", "b", "c"}, {"a": {"b"}, "b": {"c"}, "c": set()}) == []
    assert _tarjan_sccs({"a", "b", "c"}, {"a": {"b"}, "b": {"a"}, "c": set()}) == [["a", "b"]]
    assert _tarjan_sccs({"a", "b", "c"}, {"a": {"b"}, "b": {"c"}, "c": {"a"}}) == [["a", "b", "c"]]
