"""Forward, mode-separated TRAIN diagnostics for a known person's answers."""

from itertools import islice

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

from .cv import folds
from .host_features import KNN_COLUMNS
from .host_ladder import forecasts
from .next_stage import NEIGHBORS, b3
from .primary import GRID, _check_rows
from .score import cluster_weights

SITUATION = ["medium", "occasion", "promotional", "host_stance_prior", "initiated_by"]
INPUTS = [*KNN_COLUMNS, "topic", "q_length", "ref_is_policy", *SITUATION]
FAMILIES = {
    "B1": ["long-run-mean", "last-stance"],
    "B3": list(NEIGHBORS),
    **{name: [f"{name}-{c}" for c in GRID] for name in ("additive", "interaction")},
}
ORDER = [candidate for group in FAMILIES.values() for candidate in group]


def features(fit, queries):
    """Fit coding on the prefix. Centering removes duplicate constant interactions."""
    topic = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(
        fit[["topic"]]
    )
    context = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(
        fit[SITUATION]
    )
    mean = context.transform(fit[SITUATION]).mean(axis=0)

    def design(frame):
        t = topic.transform(frame[["topic"]])
        z = context.transform(frame[SITUATION]) - mean
        main = np.column_stack([t, z])
        interaction = (t[:, :, None] * z[:, None, :]).reshape(len(frame), -1)
        return main, np.column_stack([main, interaction])

    return zip(("additive", "interaction"), design(fit), design(queries), strict=True)


def predict(fit, valid):
    queries = valid[INPUTS].drop_duplicates("question_id").reset_index(drop=True)
    if fit.empty:
        return {key: np.full(len(valid), 1 / 3) for key in ORDER}
    if (
        fit.date.max() >= valid.date.min()
        or fit.episode_id.isin(valid.episode_id).any()
    ):
        raise ValueError("overlapping histories")
    probs = {name: p[:, 0] for name, p, _ in islice(forecasts(fit, queries, None), 2)}
    probs.update({name: b3(fit, queries, k)[:, 0] for name, k in NEIGHBORS.items()})
    y = fit.sign.lt(0).astype(int)
    for family, x, test in features(fit, queries):
        for c in GRID:
            if y.nunique() == 1:
                p = np.full(len(queries), (y.sum() + 0.5) / (len(y) + 1))
            else:
                model = LogisticRegression(C=c, max_iter=1000).fit(x, y)
                p = model.predict_proba(test)[:, 1]
            probs[f"{family}-{c}"] = p
    index = pd.Index(queries.question_id).get_indexer(valid.question_id)
    return {k: v[index] for k, v in probs.items()}


def losses(rows):
    truth = rows.sign.lt(0)
    return -np.log(np.maximum(np.where(truth, rows.p_neg, 1 - rows.p_neg), 1e-15))


def choose(inner):
    """First eligible candidate by registered order. Never optimize outer results."""
    groups = {**FAMILIES, "selected": ORDER}
    if inner.empty or inner.episode_id.nunique() < 2:
        return {name: candidates[0] for name, candidates in groups.items()}
    weights = cluster_weights(inner.episode_id.to_numpy())
    risks = {}
    for key in ORDER:
        loss = losses(inner.assign(p_neg=inner[key]))
        risks[key] = (loss.mean(), np.std(weights @ loss / weights.sum(axis=1), ddof=1))
    choices = {}
    for name, candidates in groups.items():
        best = min(candidates, key=lambda c: risks[c][0])
        choices[name] = next(c for c in candidates if risks[c][0] <= sum(risks[best]))
    return choices


def signature_cv(rows, situations, tours):
    """Never share training examples or choices across modes or attribution sources."""
    _check_rows(rows)
    # Accept only primary episodes. The #4530 primary episode ID is the
    # appearance ID. Secondary copies must never create additional folds.
    context = situations[["appearance_id", *SITUATION]].rename(
        columns={"appearance_id": "episode_id"}
    )
    context = context.assign(mode=context.medium).merge(
        tours[["episode_id", "tour_id"]],
        on="episode_id",
        how="left",
        validate="one_to_one",
    )
    data = rows.merge(context, on="episode_id", how="left", validate="many_to_one")
    if data[[*INPUTS, "mode", "tour_id", "attribution_method"]].isna().any().any():
        raise ValueError("incomplete TRAIN situation inputs")
    if (
        data.groupby("question_id")[["topic", "attribution_method"]]
        .nunique()
        .gt(1)
        .any()
        .any()
    ):
        raise ValueError("inconsistent question metadata")
    results = []
    for source, track in data.groupby("attribution_method"):
        if track.date.nunique() < 8:
            continue
        for fold, (train, test) in enumerate(
            folds(track, track.date, min_train_dates=5), 1
        ):
            for mode, valid in test.groupby("mode"):
                inner = []
                for earlier, later in folds(train, train.date):
                    inner_valid = later[later["mode"] == mode]
                    if len(inner_valid):
                        forecasts_inner = predict(
                            earlier[earlier["mode"] == mode], inner_valid
                        )
                        inner.append(
                            inner_valid[["episode_id", "sign"]].assign(
                                **forecasts_inner
                            )
                        )
                prefix = (
                    pd.concat(inner, ignore_index=True) if inner else pd.DataFrame()
                )
                choices = choose(prefix)
                fit = train[train["mode"] == mode]
                preds = predict(fit, valid)
                for family, key in choices.items():
                    results.append(
                        valid[
                            [
                                "source_id",
                                "episode_id",
                                "tour_id",
                                "question_id",
                                "date",
                                "sign",
                            ]
                        ].assign(
                            fold=fold,
                            mode=mode,
                            attribution_method=source,
                            model=family,
                            choice=key,
                            fit_episodes=fit.episode_id.nunique(),
                            fit_end=fit.date.max() if len(fit) else None,
                            inner_episodes=prefix.episode_id.nunique()
                            if len(prefix)
                            else 0,
                            p_neg=preds[key],
                        )
                    )
    return pd.concat(results, ignore_index=True) if results else pd.DataFrame()


def scores(predictions):
    """Pair fixed outer losses by answer and resample complete tours within mode."""
    if predictions.empty:
        return pd.DataFrame()
    output = []
    for (source, mode), group in predictions.groupby(["attribution_method", "mode"]):
        group = group.assign(loss=losses(group))
        wide = group.pivot(index="source_id", columns="model", values="loss")
        if wide.isna().any().any():
            raise ValueError("unpaired forecasts")
        tags = group.drop_duplicates("source_id").set_index("source_id").loc[wide.index]
        weights = (
            cluster_weights(tags.tour_id.to_numpy())
            if tags.tour_id.nunique() > 1
            else None
        )
        for model, part in group.groupby("model"):
            row = {
                "attribution_method": source,
                "mode": mode,
                "model": model,
                "answers": len(part),
                "episodes": part.episode_id.nunique(),
                "tours": part.tour_id.nunique(),
                "log_loss": part.loss.mean(),
                "brier": ((part.p_neg - part.sign.lt(0)) ** 2).mean(),
            }
            for ref in ["B1", "B3", "additive"]:
                delta = (wide[model] - wide[ref]).to_numpy()
                row[f"delta_{ref}"] = delta.mean()
                if weights is not None:
                    draws = weights @ delta / weights.sum(axis=1)
                    row[f"low_{ref}"], row[f"high_{ref}"] = np.quantile(
                        draws, [0.025, 0.975]
                    )
            output.append(row)
    return pd.DataFrame(output)


def mode_checks(links, field):
    """Exact conditional two-mode test per verified item. Never permits pooling."""
    from itertools import combinations
    from math import comb, prod

    if field not in ("medium", "attribution_method"):
        raise ValueError("invalid mode field")
    if not (
        links.split.eq("train").all()
        and links.match.eq("SAME_ITEM").all()
        and links.polarity.isin([-1, 1]).all()
        and links.sign.isin([-1, 0, 1]).all()
        and not links[["item_id", "appearance_id", field]].isna().any().any()
    ):
        raise ValueError("need verified TRAIN links")
    groups = links.assign(aligned=links.sign * links.polarity).groupby(
        ["item_id", "appearance_id"]
    )
    if groups[field].nunique().gt(1).any():
        raise ValueError("ambiguous appearance mode")
    unit = groups.first().loc[groups.aligned.nunique() == 1].reset_index()
    results = []
    for item, observations in unit.groupby("item_id"):
        table = pd.crosstab(observations[field], observations.aligned).reindex(
            columns=[-1, 0, 1], fill_value=0
        )
        for a, b in combinations(table.index, 2):
            left, right = table.loc[a], table.loc[b]
            totals = left + right
            n = int(left.sum())

            def mass(counts, totals):
                return prod(
                    comb(int(t), int(k)) for t, k in zip(totals, counts, strict=True)
                )

            observed = mass(left, totals)
            tail = 0
            for neg in range(min(n, int(totals[-1])) + 1):
                for zero in range(min(n - neg, int(totals[0])) + 1):
                    pos = n - neg - zero
                    if pos <= totals[1]:
                        weight = mass([neg, zero, pos], totals)
                        if weight <= observed:
                            tail += weight
            results.append(
                {
                    "item_id": item,
                    "first": a,
                    "second": b,
                    "first_counts": left.tolist(),
                    "second_counts": right.tolist(),
                    "p_exact": tail / comb(int(totals.sum()), n),
                }
            )
    return pd.DataFrame(results)
