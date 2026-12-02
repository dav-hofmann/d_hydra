#!/bin/bash
PYTHONPATH=src python -m unittest discover -s tests "$@"
