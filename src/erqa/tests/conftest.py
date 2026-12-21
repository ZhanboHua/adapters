"""Keep local routing credentials and overrides out of offline tests."""

import os

import pytest


@pytest.fixture(autouse=True)
def clear_erqa_settings(monkeypatch):
    for name in list(os.environ):
        if name.startswith("ERQA_"):
            monkeypatch.delenv(name)
