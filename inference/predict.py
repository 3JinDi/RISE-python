#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Backward-compatible entry point: delegates to rise_ibd.inference.predict.

Usage (from repository root, without pip-installing the package):
    python inference/predict.py --data my_data --pairs pairs.txt
After pip-installing RISE, you can also simply run:
    rise-infer --data my_data --pairs pairs.txt
"""
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from rise_ibd.inference.predict import main

if __name__ == "__main__":
    main()
