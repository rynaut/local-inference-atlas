"""Small helpers shared by the Atlas scripts. A blank is a blank: nothing is zero-filled."""
import statistics


def _num(x):
    if x is None or x == "":
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def summarize(values):
    """n, median, min, max of the numeric values; all blank (None) when there are none."""
    v = [n for n in (_num(x) for x in values) if n is not None]
    if not v:
        return {"n": 0, "median": None, "min": None, "max": None}
    return {"n": len(v), "median": statistics.median(v), "min": min(v), "max": max(v)}
