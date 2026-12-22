"""Wybór wariantu, decyzje przy ograniczonym budżecie i ocena końcowa."""
import json
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut

from . import speed_dating as sd
from . import tuning


LABELS = {"grid": "Grid", "optuna": "Optuna", "ga_rf": "GA bez maski", "ga": "GA z maską"}
BASE = "LR (baseline)"
RUN = sd.OUT / "przebiegi" / "etap2_v2"


def load_trials(data, directory=RUN):
    """Wczytuje zapisane próby i sprawdza, czy pasują do obecnych kolumn i podziału."""
    directory = Path(directory)
    meta = json.loads((directory / "protocol.json").read_text())
    splits = sd.group_splits(data.X_train, data.y_train, data.groups_train)
    waves = [sorted(data.groups_train.iloc[j].unique().tolist()) for _, j in splits]
    if (meta["quick"] or meta["features"] != data.columns.all or meta["validation_waves"] != waves
            or meta["options"] != tuning.OPTIONS or meta["trees"] != tuning.forest(tuning.DEFAULT).n_estimators):
        raise ValueError("Dane lub protokół się zmieniły. Wykonaj ponownie src.tuning.")
    tables = []
    for method, file in tuning.LOG_NAMES.items():
        table = pd.read_csv(directory / file, dtype={"maska": str})
        expected = {42: 16} if method == "grid" else dict.fromkeys(tuning.SEEDS, tuning.BUDGET)
        if table.groupby("ziarno").size().to_dict() != expected or not table.metoda.eq(method).all():
            raise ValueError(f"Niepełny przebieg: {file}")
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def trial_summary(trials):
    """Kolejność prób pochodzi z dziennika, nie z rankingu wyników."""
    rows = []
    for (method, seed), run in trials.groupby(["metoda", "ziarno"], sort=False):
        best = run.loc[run["ROC AUC mean"].idxmax()]
        rows.append({"metoda": LABELS[method], "ziarno": seed, "oceny": len(run),
                     "po 16": run["ROC AUC mean"].iloc[:16].max(),
                     "pełny budżet": best["ROC AUC mean"], "cechy": best.n_cech,
                     "czas [s]": best["czas przebiegu [s]"]})
    return pd.DataFrame(rows)


def selected_columns(columns, bits):
    if len(bits) != len(columns.all) or set(bits) - {"0", "1"} or "1" not in bits:
        raise ValueError("Nieprawidłowa maska cech")
    return columns.subset([name for name, bit in zip(columns.all, bits) if bit == "1"])


def candidates(data, comparison, trials):
    """Każda fabryka tworzy nowy, niewytrenowany model."""
    zoo = sd.model_zoo()
    columns = data.columns
    models = {name: partial(sd.make_pipeline, "mediana", create(), columns)
              for name, create in zoo.items() if name != "Dummy"}
    models.update({"CatBoost": sd.cat_model, "LR 22": sd.short_model})
    single = comparison["best_model"]
    factories = {name: models[name] for name in dict.fromkeys([BASE, "RF", single])}
    for method, label in LABELS.items():
        subset = trials[trials.metoda == method]
        best = subset.loc[subset["ROC AUC mean"].idxmax()]
        keep = selected_columns(columns, best.maska)
        params = json.loads(best.parametry)
        factories[label] = partial(sd.make_pipeline, "mediana", tuning.forest(params), keep)

    sel = comparison["selection"]
    if sel["k"] is not None:
        method, k = sel["method"], int(sel["k"])
        label = f"{sel['model']} + {method} ({k})"
        def selected():
            step = ("selekcja", sd.make_selector(method, k))
            return sd.make_pipeline("mediana", zoo[sel["model"]](), columns, [step])
        factories[label] = selected
    ensemble = comparison["best_ensemble"]
    factories[ensemble] = sd.ensemble_zoo(columns, comparison["components"])[ensemble]
    return factories


def fit_and_predict(factory, data):
    model = factory()
    kwargs = {"groups": data.groups_train.to_numpy()} if getattr(model, "needs_groups", False) else {}
    model.fit(data.X_train, data.y_train, **kwargs)
    train = sd.predict_score(model, data.X_train)
    valid = sd.predict_score(model, data.X_test)
    return roc_auc_score(data.y_train, train), valid


def f1_threshold(truth, score):
    """Maksymalne F1 na predykcjach spoza foldu. Przy remisie mniej propozycji."""
    precision, recall, thresholds = precision_recall_curve(truth, score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best = np.flatnonzero(f1[:-1] == f1[:-1].max())[-1]
    return float(thresholds[best])


def compare_cv(data, factories, jobs=5):
    X, y, waves = data.X_train, data.y_train, data.groups_train
    splits = sd.group_splits(X, y, waves)
    rows = []
    oof = pd.DataFrame({"fala": waves, "match": y})
    for name, make in factories.items():
        table, predictions = sd.cross_validate(make, X, y, waves, splits, n_jobs=jobs)
        repeats = [sd.out_of_fold(predictions[i:i + 5], len(y)) for i in (0, 5)]
        oof[name] = np.mean(repeats, axis=0)
        rows.append({"model": name, "CV AUC": table["ROC AUC"].mean(),
                     "CV std": table["ROC AUC"].std(), "CV AP": table.AP.mean(),
                     "CV P@10%": table["P@10%"].mean(), "próg F1": f1_threshold(y, oof[name])})
    return pd.DataFrame(rows).set_index("model"), oof


def check_holdout(data, factories, cv):
    """Kandydat ustalony przed pierwszą oceną na holdoucie. Pozostałe wyniki są opisowe."""
    candidate = cv["CV AUC"].idxmax()
    table = cv.copy()
    for name, make in factories.items():
        _, score = fit_and_predict(make, data)
        table.loc[name, "holdout AUC"] = roc_auc_score(data.y_test, score)
        table.loc[name, "holdout P@10%"] = sd.precision_at_k(data.y_test, score, 0.1)
    passes = table.loc[candidate, "holdout AUC"] >= table.loc["RF", "holdout AUC"]
    return table, candidate, candidate if passes else "RF"


def leave_one_wave_out(data, factories, jobs=5):
    X, y, waves = data.X_train, data.y_train, data.groups_train
    splits = list(LeaveOneGroupOut().split(X, y, waves))
    rows = []
    for name, make in factories.items():
        table, _ = sd.cross_validate(make, X, y, waves, splits, n_jobs=jobs)
        table["fala"] = [waves.iloc[j[0]] for _, j in splits]
        rows.append(table.assign(model=name))
    return pd.concat(rows, ignore_index=True)


def test_models(data, factories, winner):
    """Każdy model ma jeden wiersz. Wyboru nie zmieniamy na podstawie tej tabeli."""
    rows = []
    predictions = pd.DataFrame({"fala": data.groups_test, "match": data.y_test})
    for name, make in factories.items():
        train_auc, score = fit_and_predict(make, data)
        rows.append({"model": name, "wybrany": name == winner, "ROC AUC train": train_auc,
                     **sd.scores_ext(data.y_test, score)})
        predictions[name] = score
    return pd.DataFrame(rows).set_index("model"), predictions


def top_fraction(score, fraction=0.1):
    """Wybierz określoną liczbę par nawet wtedy, gdy na granicy są remisy."""
    count = max(1, round(len(score) * fraction))
    return score.rank(ascending=False, method="first") <= count


def decision_table(raw, predictions, winner, threshold):
    rows = []
    by_wave = []
    y = predictions.match
    for name in dict.fromkeys([BASE, winner]):
        score = predictions[name]
        rules = {
            "próg 0,5": score >= 0.5,
            "próg z CV": score >= threshold[name],
            "top 10% łącznie": top_fraction(score),
            "top 10% na falę": score.groupby(predictions.fala).transform(top_fraction),
        }
        for rule, chosen in rules.items():
            tn, fp, fn, tp = confusion_matrix(y, chosen, labels=[0, 1]).ravel()
            rows.append({"model": name, "reguła": rule, "wskazania": chosen.sum(),
                         "osoby": raw.loc[chosen, "iid_woman"].nunique() + raw.loc[chosen, "iid_man"].nunique(),
                         "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                         "precision": tp / max(tp + fp, 1), "recall": tp / (tp + fn),
                         "F1": 2 * tp / (2 * tp + fp + fn)})
        for wave, part in predictions.groupby("fala"):
            local = top_fraction(part[name])
            global_list = rules["top 10% łącznie"].loc[part.index]
            by_wave.append({"model": name, "fala": wave, "pary": len(part), "matche": part.match.sum(),
                            "AUC": roc_auc_score(part.match, part[name]), "globalnie": global_list.sum(),
                            "lokalnie": local.sum(), "trafienia": part.match[local].sum()})
    return pd.DataFrame(rows), pd.DataFrame(by_wave)


def paired_bootstrap(predictions, winner):
    """Dokładny bootstrap pięciu fal: 5⁵ uporządkowanych losowań, wspólnych dla obu modeli.

    AUC to odsetek wygranych porównań match kontra brak matcha (remis = pół).
    Zliczamy je raz dla każdej pary fal. Przy ponownym losowaniu mnożymy przez
    liczby wystąpień obu fal, zamiast sortować te same prognozy tysiące razy.
    """
    groups = [part for _, part in predictions.groupby("fala")]
    n = len(groups)
    if n != 5:
        raise ValueError("Pełna enumeracja jest przewidziana dla pięciu fal testowych.")
    weights = np.array([np.bincount(draw, minlength=n) for draw in product(range(n), repeat=n)])
    positives = np.array([part.match.sum() for part in groups])
    negatives = np.array([len(part) for part in groups]) - positives
    comparisons = (weights @ positives) * (weights @ negatives)

    def sampled_auc(name):
        wins = np.zeros((n, n))
        for i, first in enumerate(groups):
            good = first.loc[first.match == 1, name].to_numpy()[:, None]
            for j, second in enumerate(groups):
                bad = second.loc[second.match == 0, name].to_numpy()
                wins[i, j] = (good > bad).sum() + 0.5 * (good == bad).sum()
        return ((weights @ wins) * weights).sum(axis=1) / comparisons

    final = sampled_auc(winner)
    difference = final - sampled_auc(BASE)
    return {"AUC": np.percentile(final, [2.5, 97.5]).tolist(),
            "różnica": np.percentile(difference, [2.5, 97.5]).tolist()}
