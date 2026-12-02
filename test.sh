#!/bin/bash
PYTHONPATH=src uv run python -m unittest discover -s tests "$@"
