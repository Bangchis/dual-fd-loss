"""Prompt handling."""
from __future__ import annotations

import random
from pathlib import Path
from typing import List, Optional


class PromptSource:
    """Prompts from a text file (one per line). With no file, every call returns None."""

    def __init__(self, path: Optional[str], seed: int):
        self.prompts: Optional[List[str]] = None
        if path is not None:
            lines = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()]
            self.prompts = [line for line in lines if line]
            if not self.prompts:
                raise ValueError(f"no prompts found in {path}")
        self._rng = random.Random(seed)

    def sample(self, n: int) -> Optional[List[str]]:
        """Random prompts for a training batch."""
        if self.prompts is None:
            return None
        return self._rng.choices(self.prompts, k=n)

    def fixed(self, n: int, offset: int = 0) -> Optional[List[str]]:
        """Deterministic prompts (cycled through the file), e.g. for evaluation."""
        if self.prompts is None:
            return None
        return [self.prompts[(offset + i) % len(self.prompts)] for i in range(n)]
