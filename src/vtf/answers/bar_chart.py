from typing import Any

import numpy as np


def solve_bar_chart(data: dict[str, Any]) -> str:
    labels = [str(label) for label in data["labels"]]
    values = [float(value) for value in data["values"]]
    if not labels or len(labels) != len(values):
        raise ValueError("Bar chart data must contain non-empty aligned labels and values")
    tallest_index = int(np.argmax(values))
    return labels[tallest_index]
