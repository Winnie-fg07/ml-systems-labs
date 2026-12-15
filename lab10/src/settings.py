"""Paths and settings for Lab 10. Every path is built from this file's location."""
import json
import os

SRC = os.path.dirname(os.path.abspath(__file__))   # ml-systems-labs/lab10/src
LAB = os.path.dirname(SRC)                          # ml-systems-labs/lab10
ROOT = os.path.dirname(LAB)                         # ml-systems-labs


def p(*parts):
    """Absolute path from a path relative to the repo root."""
    return os.path.join(ROOT, *parts)


with open(os.path.join(LAB, "config.json")) as f:
    CFG = json.load(f)

THRESHOLD = round(CFG["lab8_accuracy"] - CFG["regression_margin"], 4)   # regression-test threshold