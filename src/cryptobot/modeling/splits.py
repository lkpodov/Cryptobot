from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import pandas as pd


@dataclass
class Fold:
    fold: int
    train_idx: List[int]
    val_idx: List[int]
    test_idx: List[int]


def make_walk_forward_folds(
    n_samples: int,
    n_folds: int,
    val_size: int,
    test_size: int,
    min_train_size: int,
) -> List[Fold]:
    """Create expanding-window walk-forward folds on index positions [0..n_samples-1].

    Each fold (from oldest to newest) is:
      train: [0, train_end)
      val:   [train_end, val_end)
      test:  [val_end, test_end)

    We build folds backward from the end to keep the newest folds near the present.
    """
    folds: List[Fold] = []
    for i in range(n_folds):
        test_end = n_samples - i * test_size
        test_start = test_end - test_size
        val_end = test_start
        val_start = val_end - val_size
        train_end = val_start

        if train_end < min_train_size:
            break
        if val_start < 0 or test_start < 0:
            break

        train_idx = list(range(0, train_end))
        val_idx = list(range(val_start, val_end))
        test_idx = list(range(test_start, test_end))

        folds.append(Fold(fold=i + 1, train_idx=train_idx, val_idx=val_idx, test_idx=test_idx))

    # Return in chronological order (oldest first)
    folds = list(reversed(folds))
    return folds
