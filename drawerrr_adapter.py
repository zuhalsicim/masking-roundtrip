# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Standalone Drawerrr data_leakage adapter entrypoint (loaded by file path)."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from maskrt.guard import redact  # noqa: E402

__all__ = ["redact"]
