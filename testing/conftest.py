def pytest_configure(config):
    config.addinivalue_line("markers", "lean: needs the Lean toolchain (lake on PATH); deselected in CI, "
                                       "run locally with `pytest -m lean`")
