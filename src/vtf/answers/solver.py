from typing import Any

import numpy as np

from vtf.schemas import AnswerValue


def solve_task_data(family: str, skill: str, data: dict[str, Any]) -> AnswerValue:
    if skill == "argmax":
        labels = [str(label) for label in data["labels"]]
        values = [float(v) for v in data["values"]]
        if not labels or len(labels) != len(values):
            raise ValueError(f"Invalid labels/values for {family} argmax")
        return labels[int(np.argmax(values))]

    if skill == "rank":
        labels = [str(label) for label in data["labels"]]
        values = [float(v) for v in data["values"]]
        if len(labels) < 2 or len(labels) != len(values):
            raise ValueError(f"Invalid labels/values for {family} rank")
        ordered_indices = sorted(range(len(values)), key=lambda i: values[i], reverse=True)
        return labels[ordered_indices[1]]

    if skill == "read_value":
        if family == "table":
            rows = [str(r) for r in data["rows"]]
            cols = [str(c) for c in data["columns"]]
            matrix = data["matrix"]
            target_row = str(data["target_row"])
            target_col = str(data["target_col"])
            r_idx = rows.index(target_row)
            c_idx = cols.index(target_col)
            return float(matrix[r_idx][c_idx])
        labels = [str(label) for label in data["labels"]]
        values = [float(v) for v in data["values"]]
        target = str(data["target_label"])
        return float(values[labels.index(target)])

    if skill == "compare":
        item_a = str(data["compare_a"])
        item_b = str(data["compare_b"])
        if family == "table":
            rows = [str(r) for r in data["rows"]]
            cols = [str(c) for c in data["columns"]]
            c_idx = cols.index(str(data["target_col"]))
            matrix = data["matrix"]
            val_a = float(matrix[rows.index(item_a)][c_idx])
            val_b = float(matrix[rows.index(item_b)][c_idx])
        else:
            labels = [str(label) for label in data["labels"]]
            values = [float(v) for v in data["values"]]
            val_a = values[labels.index(item_a)]
            val_b = values[labels.index(item_b)]
        if val_a == val_b:
            raise ValueError("Compare items have tied values")
        return item_a if val_a > val_b else item_b

    if skill == "count":
        threshold = float(data["threshold"])
        if family == "table":
            cols = [str(c) for c in data["columns"]]
            c_idx = cols.index(str(data["target_col"]))
            values = [float(row[c_idx]) for row in data["matrix"]]
        else:
            values = [float(v) for v in data["values"]]
        return sum(1 for v in values if v > threshold)

    if skill == "sum_diff":
        item_a = str(data["item_a"])
        item_b = str(data["item_b"])
        op = str(data["op"])
        if family == "table":
            rows = [str(r) for r in data["rows"]]
            cols = [str(c) for c in data["columns"]]
            c_idx = cols.index(str(data["target_col"]))
            matrix = data["matrix"]
            val_a = float(matrix[rows.index(item_a)][c_idx])
            val_b = float(matrix[rows.index(item_b)][c_idx])
        else:
            labels = [str(label) for label in data["labels"]]
            values = [float(v) for v in data["values"]]
            val_a = values[labels.index(item_a)]
            val_b = values[labels.index(item_b)]
        return float(val_a + val_b) if op == "sum" else float(abs(val_a - val_b))

    if skill == "find_trend":
        values = [float(v) for v in data["values"]]
        if len(values) < 2 or values[-1] == values[0]:
            raise ValueError("Trend requires distinct start and end values")
        is_increasing = values[-1] > values[0]
        if data.get("use_boolean"):
            return is_increasing
        return "increasing" if is_increasing else "decreasing"

    if skill == "locate_position":
        rows = [str(r) for r in data["rows"]]
        cols = [str(c) for c in data["columns"]]
        c_idx = cols.index(str(data["target_col"]))
        target_val = float(data["target_value"])
        matches = [
            rows[r_idx]
            for r_idx, row in enumerate(data["matrix"])
            if float(row[c_idx]) == target_val
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected unique match for {target_val}, got {matches}")
        return matches[0]

    if skill == "read_legend":
        if family == "grouped_bar":
            categories = [str(c) for c in data["categories"]]
            series_names = [str(s) for s in data["series_names"]]
            series_values: dict[str, list[float]] = data["series_values"]
            cat_idx = categories.index(str(data["target_category"]))
            scored = [(name, float(series_values[name][cat_idx])) for name in series_names]
            scored.sort(key=lambda item: item[1], reverse=True)
            if len(scored) >= 2 and scored[0][1] == scored[1][1]:
                raise ValueError("Tied series values in read_legend")
            return scored[0][0]
        labels = [str(label) for label in data["labels"]]
        values = [float(v) for v in data["values"]]
        mode = str(data.get("legend_mode", "largest"))
        if mode == "smallest":
            return labels[int(np.argmin(values))]
        return labels[int(np.argmax(values))]

    raise ValueError(f"Unsupported skill {skill!r} for family {family!r}")
