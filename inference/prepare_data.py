#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Backward-compatible entry point: delegates to rise_ibd.inference.prepare_data.

Usage (from repository root):
    python inference/prepare_data.py convert --vcf in.vcf.gz --map genetic_map.txt --out my_data
After pip-installing RISE, you can also run:
    rise-prepare convert --vcf in.vcf.gz --map genetic_map.txt --out my_data
"""
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from rise_ibd.inference.prepare_data import main

if __name__ == "__main__":
    main()
