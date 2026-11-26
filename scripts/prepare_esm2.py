#!/usr/bin/env python3
"""Compatibility entry point for esm2/esm2_const.py."""
from pathlib import Path
import runpy

if __name__ == '__main__':
    runpy.run_path(str(Path(__file__).resolve().parents[1] / 'esm2/esm2_const.py'), run_name='__main__')
