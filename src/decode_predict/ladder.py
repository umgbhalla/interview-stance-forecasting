"""C9 research plan rev 24. Stable model keys are independent of display labels."""

RUNGS = {
    "chance": "B0",
    "train-prior": "B0",
    "population": "B0",
    "last-stance": "B1",
    "majority": "B1",
    "long-run-mean": "B1",
    "drift": "B6",
    "ridge": "Primary",
    "logistic": "Primary",
    "selected": "Policy",
    "camp-line": "B2",
    "content": "B3",
    "tree": "B4",
    "hybrid-tree": "B4",
    "fft": "B4",
    "corels": "B4",
    "gosdt": "B4",
    "rulefit": "B4",
    "random-forest": "B5",
    "gbt": "B5",
    "tabpfn": "B5",
    "hierarchical": "B6",
    "hierarchical-negativity": "B6",
}


def label(name):
    """Keep external diagnostics unclassified rather than assigning a false rung."""
    if name not in RUNGS:
        return name
    rung = RUNGS[name]
    qualifier = " prototype" if name.startswith("hierarchical") else ""
    return f"{rung}{qualifier} · {name}"
