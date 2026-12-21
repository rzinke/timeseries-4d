"""Import behaviour, checked in fresh interpreters (modules are cached)."""

import subprocess
import sys

import pytest


def run(code):
    """Run code in a new Python process; return (returncode, stdout, stderr)."""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


def test_import_ts4d_does_not_load_pyarrow_or_gdal():
    code = ("import sys, ts4d; "
            "print('pyarrow' in sys.modules, 'osgeo' in sys.modules)")
    assert run(code) == (0, "False False", "")


def test_import_ts4d_io_does_not_load_pyarrow():
    code = "import sys, ts4d.io; print('pyarrow' in sys.modules)"
    assert run(code) == (0, "False", "")


def test_explicit_import_forms_work():
    pytest.importorskip("pyarrow")
    code = ("from ts4d.io.parquet import ParquetSource; "
            "import ts4d.io.parquet; print('ok')")
    assert run(code) == (0, "ok", "")


def test_missing_pyarrow_gives_install_hint():
    # sys.modules[name] = None makes `import name` fail, as if not installed
    code = ("import sys; sys.modules['pyarrow'] = None\n"
            "try:\n    import ts4d.io.parquet\n"
            "except ImportError as e:\n    print(e)")
    rc, out, _ = run(code)
    assert rc == 0 and "pip install ts4d[parquet]" in out


def test_changelog_mentions_the_current_version():
    """A version bump without a changelog entry is a bump nobody can read."""
    import pathlib
    import ts4d
    root = pathlib.Path(ts4d.__file__).resolve().parents[2]
    changelog = root / "CHANGELOG.md"
    if not changelog.exists():          # installed without the repo beside it
        import pytest
        pytest.skip("CHANGELOG.md is not next to the package")
    assert f"[{ts4d.__version__}]" in changelog.read_text()
