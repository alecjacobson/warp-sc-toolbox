"""Read the original MATLAB export format, preserving column order and IEEE special values."""

from pathlib import Path

import numpy as np


def cases(name, group=None):
    """Yield the inputs, expected outputs, tolerance and description for each matching case."""
    lines = iter((Path(__file__).parent / "gold" / f"{name}.gold").read_text().splitlines())
    found = False
    for line in lines:
        fields = line.split()
        if not fields:
            continue
        tag = fields[0]
        if tag == "GROUP":
            current = fields[1]
        elif tag == "CASE":
            inputs, outputs = {}, {}
        elif tag == "DESC":
            desc = line[5:]
        elif tag == "TOL":
            tol = float(fields[1])
        elif tag in ("INPUT", "OUTPUT"):
            target = inputs if tag == "INPUT" else outputs
            key = fields[1]
            if fields[2] == "STR":
                target[key] = next(lines)
            elif fields[2] != "SKIP":
                rows, cols = map(int, fields[2:4])
                data = np.array([float(s) for _ in range(rows) for s in next(lines).split()])
                if fields[4] == "C":
                    data = data.view(np.complex128)
                target[key] = data if 1 in (rows, cols) else data.reshape(rows, cols)
        elif tag == "ENDCASE" and (group is None or current == group):
            found = True
            yield inputs, outputs, tol, desc
    if not found:
        raise KeyError(f"No goldens for {name}/{group}")
