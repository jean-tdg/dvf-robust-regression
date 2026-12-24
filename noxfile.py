"""Every check of the project: ``uv run nox``."""

import nox

nox.options.default_venv_backend = "none"


@nox.session
def lint(session: nox.Session) -> None:
    """Check format, lint rules, types and layers."""
    session.run("ruff", "format", "--check", ".")
    session.run("ruff", "check", ".")
    session.run("mypy", "src", "tests")
    session.run("lint-imports")


@nox.session
def tests(session: nox.Session) -> None:
    """Run the tests and the doctests with branch coverage."""
    session.run("pytest", "--cov")
