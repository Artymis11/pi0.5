import re
import numpy as np

PHASE = re.compile(r"\[webui-phase\] (enter|exit) phase=(recording|saving) episode=(\d+)")
LOOP_GAP = re.compile(r"loop_gap: n=([1-9]\d*) min=([\d.]+) p50=([\d.]+) p95=([\d.]+) max=([\d.]+)ms")


def recorder_gaps(log):
    attempts = {}
    saved = {}
    current = None
    for line in log.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        if phase := PHASE.search(line):
            event, name, ordinal_text = phase.groups()
            ordinal = int(ordinal_text)
            if event == "enter" and name == "recording":
                current = attempts[ordinal] = []
            elif event == "exit" and name == "recording":
                current = None
            elif event == "enter" and name == "saving" and ordinal in attempts:
                saved[ordinal] = attempts[ordinal]
        elif current is not None and (gap := LOOP_GAP.search(line)):
            _, minimum, median, p95, maximum = gap.groups()
            current.append((float(minimum), float(median), float(p95), float(maximum)))

    return {
        ordinal: {"rolling_windows": len(values), "min_ms": min(r[0] for r in values),
                  "median_of_window_p50_ms": float(np.median([r[1] for r in values])),
                  "worst_window_p95_ms": max(r[2] for r in values), "max_ms": max(r[3] for r in values)}
        for ordinal, values in saved.items() if values
    }
