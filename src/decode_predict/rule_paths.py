"""Trace the actual fitted binary decision for each B4 host prediction."""

import numpy as np

from .tabular import _estimator

RULES = ("fft", "corels", "gosdt", "rulefit")


def _binary(x, test):
    # Prefix-only cuts, with duplicate and constant predicates removed.
    names, columns = [], []
    for col in x:
        for cut in np.unique(x[col].quantile([0.25, 0.5, 0.75])):
            flag = x[col].to_numpy() > cut
            if (
                flag.any()
                and not flag.all()
                and not any(np.array_equal(flag, c) for c in columns)
            ):
                columns.append(flag)
                names.append((col, cut))
    if not columns:
        # All quartiles can equal the maximum for rare low values.
        col = x.nunique().idxmax()
        cut = x[col].min()
        columns.append((x[col] > cut).to_numpy())
        names.append((col, cut))
    return (
        np.column_stack(columns).astype(np.uint8, order="C"),
        np.column_stack([test[c] > v for c, v in names]).astype(np.uint8, order="C"),
        [f"{c} > {v!s}" for c, v in names],
    )


def _list_path(model, row, names):
    steps = []
    for rule in model.rl_.rules:
        (index,) = rule["antecedents"]  # max_card=1
        if index == 0:
            steps.append("default")
            return steps, int(rule["prediction"])
        j = abs(index) - 1
        hit = bool(row[j]) == (index > 0)
        steps.append(f"{'NOT ' if index < 0 else ''}({names[j]})={hit}")
        if hit:
            return steps, int(rule["prediction"])
    raise ValueError("CORELS list lacks a default")


def _tree_path(model, row, names):
    node = model.trees_[0].tree
    steps = []
    while hasattr(node, "feature"):
        hit = bool(row[node.feature])
        steps.append(f"({names[node.feature]})={hit}")
        node = node.left_child if hit else node.right_child
    return steps or ["root leaf"], int(model.classes_[node.prediction])


def _fft_paths(model, test):
    cues = model.get_tree(decision_view=False)
    outcomes = model._predict_all(test, cues)
    for _, row in outcomes.iterrows():
        steps = []
        for idx, hit in row.dropna().items():
            cue = cues.loc[idx]
            steps.append(f"{cue.feature} {cue.direction} {cue.threshold}={bool(hit)}")
        yield steps, int(row.dropna().iloc[-1])


def _rulefit_paths(model, test):
    x = test.to_numpy()
    scaled = model.friedscale.scale(x)
    rules = model.rules_without_feature_names_
    hits = model.transform(x, [str(r) for r in rules])
    for i, values in enumerate(scaled):
        total = float(np.asarray(model.intercept).item())
        steps = [f"intercept {total}"]
        for col, coef, value in zip(
            test, model.coef[: x.shape[1]], values, strict=True
        ):
            if coef:
                steps.append(f"{col} scaled({value}) * {coef}")
                total += coef * value
        for active, rule, display in zip(hits[i], rules, model.rules_, strict=True):
            if active:
                steps.append(f"({display}) * {rule.args[0]}")
                total += rule.args[0]
        steps.append(f"score {total} > 0.5")
        yield steps, int(total > 0.5)


def rule_forecast(name, x, test, targets):
    """Estimate sign frequencies conditional on a hard negative vote in fit."""
    y = (targets[:, 0] > 0.5).astype(int)
    if np.unique(y).size == 1 or not x.nunique().gt(1).any():
        vote = int(y.mean() > 0.5)
        train_votes = np.full(len(x), vote)
        votes = np.full(len(test), vote)
        traces = [(["constant prefix"], vote)] * len(test)
    else:
        model = _estimator(name, None)
        if name in ("corels", "gosdt"):
            train, queries, names = _binary(x, test)
            model.fit(train, y)
            path = _list_path if name == "corels" else _tree_path
            traces = [path(model, row, names) for row in queries]
        elif name == "fft":
            train, queries = x, test
            model.fit(train, y)
            traces = list(_fft_paths(model, test))
        else:
            train, queries = x.to_numpy(), test.to_numpy()
            model.fit(train, y, feature_names=list(x))
            traces = list(_rulefit_paths(model, test))
        train_votes = model.predict(train).astype(int)
        votes = model.predict(queries).astype(int)
    if not np.array_equal(votes, [vote for _, vote in traces]):
        raise ValueError(f"{name} path disagrees with classifier")
    counts = np.array([targets[train_votes == v].sum(axis=0) for v in (0, 1)])
    probs = (counts + 0.5) / (counts.sum(axis=1, keepdims=True) + 1.5)
    paths = [
        " → ".join(
            [
                *steps,
                f"negative vote {v}",
                f"prefix mass {counts[v].tolist()}",
                f"P(neg) {probs[v, 0]}",
            ]
        )
        for steps, v in traces
    ]
    return probs[votes], paths
