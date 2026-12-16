"""    python scripts/render/test_worker_argv.py

Every sidecar flag must survive render_params.json -> fast_patch -> render_command -> render.py.

render.py ends in a strict `parse_args()`, so a flag render_command emits that render.py never
declared kills the render at startup. A quieter hop: a flag the patch path never forwards is
accepted in silence and simply does nothing -- the run succeeds and the patched episodes are the
only ones missing that stream. Both halves are checked here by reading the source, so neither
needs a GPU.
"""
import ast
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_failures = []


def _check(name, got, want):
    if got == want:
        print(f"  PASS  {name}")
        return
    print(f"  FAIL  {name}\n        got : {got}\n        want: {want}")
    _failures.append(name)


def _tree(name):
    return ast.parse((HERE / name).read_text()), (HERE / name).read_text()


def _declared_options(tree):
    """Every '--flag' string passed to an add_argument() call anywhere in the file."""
    out = set()
    for n in ast.walk(tree):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr == "add_argument"):
            for a in n.args:
                if isinstance(a, ast.Constant) and isinstance(a.value, str) \
                        and a.value.startswith("--"):
                    out.add(a.value)
    return out


def _func_source(src, tree, name):
    fn = next((n for n in ast.walk(tree)
               if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name), None)
    if fn is None:
        return None
    lines = src.splitlines()
    return "\n".join(lines[fn.lineno - 1:fn.end_lineno])


def main():
    print("D: render_command actually forwards them to the render.py argv")
    cp_tree, cp_src = _tree("completion.py")
    rc = _func_source(cp_src, cp_tree, "render_command") or ""
    for flag in ("--extra_rgb", "--extra_depth", "--depth_gop"):
        _check(f"render_command emits {flag}", f'"{flag}"' in rc, True)

    print("\nF: the PATCH paths render with the same sidecars as the episodes they sit beside")
    # fast_patch.py re-renders holes into an existing dataset. A sidecar flag it drops leaves the
    # patched episodes as the only ones in the dataset missing that stream -- a difference no
    # video scan reports, because every file it does find is valid.
    fp_src = (HERE / "fast_patch.py").read_text()
    fp_tree = ast.parse(fp_src)
    call = _func_source(fp_src, fp_tree, "main") or fp_src
    for kw in ("extra_rgb", "extra_depth", "depth_gop", "depth_format"):
        _check(f"fast_patch forwards {kw} from render_params.json",
               # rargs.get("x"), rargs.get("x", default) and int(rargs.get("x") or n) all count.
               bool(re.search(rf'\b{kw}\s*=\s*(int\()?rargs\.get\(\s*"{kw}"', call)), True)
    # ...and it can only forward what render.py actually recorded there.
    rr_src = (HERE / "render.py").read_text()
    rp = _func_source(rr_src, ast.parse(rr_src), "_rp_args") or ""
    for kw in ("extra_rgb", "extra_depth", "depth_gop", "depth_format"):
        _check(f"render.py records {kw} in render_params.json",
               bool(re.search(rf'"{kw}"\s*:', rp)), True)

    # render_from_params.py is the standalone replay of one params file: same flag surface.
    rfp_tree, rfp_src = _tree("render_from_params.py")
    rfp_declared = _declared_options(rfp_tree)
    for flag in ("--extra_rgb", "--extra_depth", "--depth_gop", "--depth_format"):
        _check(f"render_from_params declares {flag}", flag in rfp_declared, True)
    for kw in ("extra_rgb", "extra_depth", "depth_gop"):
        _check(f"render_from_params passes {kw} to the recorder",
               bool(re.search(rf"\b{kw}\s*=\s*args\.{kw}\b", rfp_src)), True)

    print("\nE: and render.py declares what render_command emits")
    rr_tree, _ = _tree("render.py")
    rr_declared = _declared_options(rr_tree)
    rc_emitted = set(re.findall(r'"(--[A-Za-z0-9_]+)"', rc))
    _check("no flag reaches render.py undeclared", sorted(rc_emitted - rr_declared), [])

    print("\nG: rg8_55_224 and the GOP flags survive fast_patch -> render_command -> render.py")
    _check("render.py accepts --extra_depth rg8_55_224",
           bool(re.search(r'"--extra_depth".*?choices=\[[^\]]*"rg8_55_224"', rr_src, re.S)), True)
    for flag in ("--extra_rgb_GOP", "--rgb_GOP"):
        _check(f"render.py declares {flag}", flag in rr_declared, True)
    for kw, attr in (("extra_rgb_gop", "extra_rgb_GOP"), ("rgb_gop", "rgb_GOP")):
        _check(f"fast_patch forwards {kw} from render_params.json",
               bool(re.search(rf'\b{kw}\s*=\s*\(?int\(\s*rargs(\.get\(\s*|\[)"{attr}"', call)), True)
        _check(f"render.py records {attr} in render_params.json",
               bool(re.search(rf'"{attr}"\s*:', rp)), True)
    for flag in ("--extra_rgb_GOP", "--rgb_GOP"):
        _check(f"render_command emits {flag}", f'"{flag}"' in rc, True)

    print("\nI: --render_scale / --skip_depth survive fast_patch -> render_command -> render.py")
    for flag in ("--render_scale", "--skip_depth"):
        _check(f"render.py declares {flag}", flag in rr_declared, True)
    for kw in ("render_scale", "skip_depth"):
        _check(f"fast_patch forwards {kw} from render_params.json",
               bool(re.search(rf'\b{kw}\s*=.*rargs.*"{kw}"', call)), True)
        _check(f"render.py records {kw} in render_params.json", f'"{kw}"' in rp, True)
        _check(f"render_command emits --{kw}", f'"--{kw}"' in rc, True)
    sys.path.insert(0, str(HERE))
    import completion as _cp
    _kw = dict(python="py", script="rr.py", src="s", envs_dir=None, out_root="o", flags="f", n=1,
               num_envs=4, assets_paths=[])
    _item = {"episode_offset": 0, "max_episodes": 4, "problems": ["p"]}
    _off = _cp.render_command(_item, **_kw)
    _on = _cp.render_command(_item, render_scale=2.0, skip_depth=True, **_kw)
    _check("defaults emit neither new flag",
           [f for f in ("--render_scale", "--skip_depth") if f in _off], [])
    _check("set values are emitted", ("--render_scale" in _on, "2.0" in _on, "--skip_depth" in _on),
           (True, True, True))

    print("\nJ: --split_groups reaches render.py")
    _check("render.py declares --split_groups", "--split_groups" in rr_declared, True)
    _check("render_command emits --split_groups only when set",
           ("--split_groups" in _cp.render_command(_item, split_groups=True, **_kw),
            "--split_groups" in _off), (True, False))

    print()
    if _failures:
        print(f"{len(_failures)} FAILURE(S): {_failures}")
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
