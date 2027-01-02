"""Import behaviour, checked in fresh interpreters (modules are cached)."""

import subprocess
import sys

import pytest


def run(code):
    """Run code in a new Python process; return (returncode, stdout, stderr)."""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


def test_import_ts4d_does_not_load_pyarrow_or_gdal():
    code = (
        "import sys, ts4d; " "print('pyarrow' in sys.modules, 'osgeo' in sys.modules)"
    )
    assert run(code) == (0, "False False", "")


def test_import_ts4d_io_does_not_load_pyarrow():
    code = "import sys, ts4d.io; print('pyarrow' in sys.modules)"
    assert run(code) == (0, "False", "")


def test_explicit_import_forms_work():
    pytest.importorskip("pyarrow")
    code = (
        "from ts4d.io.parquet import ParquetSource; "
        "import ts4d.io.parquet; print('ok')"
    )
    assert run(code) == (0, "ok", "")


def test_missing_pyarrow_gives_install_hint():
    # sys.modules[name] = None makes `import name` fail, as if not installed
    code = (
        "import sys; sys.modules['pyarrow'] = None\n"
        "try:\n    import ts4d.io.parquet\n"
        "except ImportError as e:\n    print(e)"
    )
    rc, out, _ = run(code)
    assert rc == 0 and "pip install ts4d[parquet]" in out


def test_changelog_mentions_the_current_version():
    """A version bump without a changelog entry is a bump nobody can read."""
    import pathlib
    import ts4d

    root = pathlib.Path(ts4d.__file__).resolve().parents[2]
    changelog = root / "CHANGELOG.md"
    if not changelog.exists():  # installed without the repo beside it
        import pytest

        pytest.skip("CHANGELOG.md is not next to the package")
    assert f"[{ts4d.__version__}]" in changelog.read_text()


def test_every_source_file_ends_with_the_marker():
    """A convention nobody checks is a convention that drifts."""
    import pathlib
    import ts4d

    root = pathlib.Path(ts4d.__file__).resolve().parents[2]
    if not (root / "tests").is_dir():  # installed away from the repo
        import pytest

        pytest.skip("the repo is not next to the package")
    missing = [
        str(p.relative_to(root))
        for folder in ("src", "tools", "tests")
        for p in sorted((root / folder).rglob("*.py"))
        if "__pycache__" not in p.parts
        and not p.read_text().rstrip().endswith("# end of file")
    ]
    assert missing == []


def test_the_package_type_checks():
    """Signatures say what the options are; a checker keeps them honest."""
    import pathlib
    import shutil
    import subprocess

    import pytest

    import ts4d

    if shutil.which("mypy") is None:
        pytest.skip("mypy is not installed; it is in the dev dependency group")
    root = pathlib.Path(ts4d.__file__).resolve().parents[2]
    if not (root / "pyproject.toml").exists():
        pytest.skip("the repo is not next to the package")
    done = subprocess.run(["mypy"], cwd=root, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


def test_the_source_is_black_formatted():
    """Formatting nobody checks is formatting that drifts, same as the rest."""
    import pathlib
    import shutil
    import subprocess

    import pytest

    import ts4d

    if shutil.which("black") is None:
        pytest.skip("black is not installed; it is in the dev dependency group")
    root = pathlib.Path(ts4d.__file__).resolve().parents[2]
    if not (root / "pyproject.toml").exists():
        pytest.skip("the repo is not next to the package")
    done = subprocess.run(
        ["black", "--check", "--quiet", "src", "tests", "tools"],
        cwd=root,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stdout + done.stderr


#### Docstrings that are kept in step by hand
def test_every_parameter_is_documented():
    """Catches the drift that duplicated docstrings invite: a parameter
    added to a signature and not to the text above it."""
    import inspect

    from ts4d import Grid, PointCollection, PointSeries
    from ts4d import referencing, trajectories

    targets = []
    for owner in (PointCollection, PointSeries, Grid, trajectories.Trajectory):
        for name, member in vars(owner).items():
            if name.startswith("_") or not callable(member):
                continue
            targets.append((f"{owner.__name__}.{name}", member))
    targets.append(("fit_ramp", referencing.fit_ramp))

    missing = []
    for label, func in targets:
        doc = inspect.getdoc(func) or ""
        if "Parameters" not in doc:
            continue  # a short docstring documents its arguments in prose
        for param in inspect.signature(func).parameters:
            if param in ("self", "cls") or param in doc:
                continue
            missing.append(f"{label}({param})")
    assert not missing, f"undocumented parameters: {', '.join(missing)}"


# end of file
