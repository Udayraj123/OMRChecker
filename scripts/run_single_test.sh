#!/bin/sh
uv run python3 -m pytest --cache-clear -rfpsxEX -vv "src/tests/test_all_samples.py::test_run_sample[1-mobile-camera]"
