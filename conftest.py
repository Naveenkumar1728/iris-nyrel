"""Pytest root configuration.

**The model tier is opt-in.** It used to run whenever Ollama happened to be
reachable, which made suite runtime and pass/fail depend on ambient state — a
transient socket timeout against a loading model turned up as a failure in what
was meant to be a stub-tier run, and the same run silently covered more or less
depending on whether a server was up. Running the slow, nondeterministic tier is
now a decision: set `NYREL_MODEL_TESTS=1`, or select the marker with
`-m model`. Availability is still checked after that, so opting in without a
server skips rather than errors.


Its presence at the project root is what puts the root on `sys.path`, so tests
import `nyrel` without the package needing to be installed.

**Test data rule (CLAUDE.md).** Every fixture in `tests/` is obviously
synthetic — placeholder content strings, arbitrary coordinates — and writes only
to pytest `tmp_path`. Nothing under `tests/` may write to `config.DATA_DIR` or
construct content that could plausibly read as earned memory, so there is no
path by which development fixtures leak into a real instance's substrate.
"""

import os

import pytest

MODEL_TIER_ENV = "NYREL_MODEL_TESTS"


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "model: exercises the real model through Ollama. Slow and "
        "nondeterministic; opt in with NYREL_MODEL_TESTS=1 or `-m model`.",
    )


def model_tier_requested(config) -> bool:
    """Did the caller ask for the model tier, by env var or by marker selection?"""
    if os.environ.get(MODEL_TIER_ENV, "").strip() not in ("", "0", "false"):
        return True
    selected = config.getoption("-m", default="") or ""
    # `-m model` selects it; `-m "not model"` explicitly does not.
    return "model" in selected and "not model" not in selected


def pytest_collection_modifyitems(config, items):
    if model_tier_requested(config):
        return
    skip = pytest.mark.skip(
        reason=f"model tier is opt-in: set {MODEL_TIER_ENV}=1 or use -m model"
    )
    for item in items:
        if "model" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _her_state_stays_out_of_tests(tmp_path, monkeypatch):
    """Saving her state is ON BY DEFAULT in `app.build` (ruling of 2026-10-15), to
    `config.HER_STATE_PATH`. Every test gets that path redirected to its own tmp file, so no
    test can read or overwrite her real life under `config.DATA_DIR` — the test data rule above,
    enforced rather than relied on."""
    from nyrel import config

    monkeypatch.setattr(config, "HER_STATE_PATH", tmp_path / "her_state.json")
