"""Punct de intrare compatibil; implementarea este în agents/arhiva/ghid_smolagents.py."""

import sys
from importlib import import_module
from pathlib import Path
from runpy import run_module

agents_dir = str(Path(__file__).resolve().parent)
if agents_dir not in sys.path:
    sys.path.insert(0, agents_dir)

if __name__ == "__main__":
    run_module("arhiva.ghid_smolagents", run_name="__main__")
else:
    sys.modules[__name__] = import_module("arhiva.ghid_smolagents")
