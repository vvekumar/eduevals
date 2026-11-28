"""Ensures the repo root is on sys.path so `import schema`, `import personas`,
etc. resolve the same way whether tests are run via pytest or `python -m
unittest` from any working directory."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
