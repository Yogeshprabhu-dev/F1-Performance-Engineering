"""Smoke tests for dashboard syntax and main entry point."""

import py_compile
from main import main


def test_dashboard_compiles():
    py_compile.compile("dashboard/platform_app.py", doraise=True)
    py_compile.compile("dashboard/app.py", doraise=True)


def test_main_entrypoint(capsys):
    main()
    captured = capsys.readouterr()
    assert "240" in captured.out
    assert "129693" in captured.out
