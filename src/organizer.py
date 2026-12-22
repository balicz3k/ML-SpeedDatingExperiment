"""Dwa niezależne zadania: plan pierwszej rundy i prognoza po trzech rozmowach."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .speed_dating import short_features


def predict(features, target, train, valid):
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(C=0.01, max_iter=2000))
    model.fit(features.loc[train], target.loc[train])
    return model.predict_proba(features.loc[valid])[:, 1]


def one_round(pairs):
    """Jedna propozycja na osobę. W prostokątnej macierzy część osób czeka."""
    scores = pairs.pivot(index="iid_woman", columns="iid_man", values="score")
    if scores.isna().any().any():
        raise ValueError("Do symulacji potrzebne są wyniki wszystkich par w wydarzeniu.")
    women, men = linear_sum_assignment(scores.to_numpy(), maximize=True)
    return list(zip(scores.index[women], scores.columns[men]))


def schedule(data):
    X = short_features(data.X_train)
    y, waves = data.y_train, data.groups_train
    results = []
    for wave in sorted(waves.unique()):
        valid = waves == wave
        pairs = data.train.loc[valid, ["iid_woman", "iid_man"]].copy()
        pairs["score"] = predict(X, y, ~valid, valid)
        assigned = one_round(pairs)
        # Dopiero gotowy przydział porównujemy z obserwowanymi decyzjami.
        pairs["match"] = y.loc[valid]
        top = pairs.nlargest(len(assigned), "score")
        observed = pairs.set_index(["iid_woman", "iid_man"]).loc[assigned, "match"]
        results.append({"fala": wave, "miejsca": len(assigned), "trafienia": observed.sum(),
                        "losowo": len(assigned) * pairs.match.mean(), "top": top.match.sum(),
                        "osoby_top": top.iid_woman.nunique() + top.iid_man.nunique()})
    return pd.DataFrame(results)


def first_three(raw):
    """Wykorzystaj tylko fale z pełną macierzą spotkań i zgodną kolejnością."""
    history = pd.DataFrame(index=raw.index)
    for wave, group in raw.groupby("wave_woman"):
        n = group.iid_woman.nunique()
        if n != group.iid_man.nunique() or len(group) != n * n or n <= 3:
            continue
        if not group.order_woman.equals(group.order_man):
            continue
        if set(group.order_woman) != set(range(1, n + 1)):
            continue
        for key in ("iid_woman", "iid_man"):
            if group.duplicated([key, "order_woman"]).any():
                raise ValueError(f"Podwójne spotkanie w tej samej rundzie, fala {wave}")
        early = group[group.order_woman <= 3].copy()
        later = group[group.order_woman > 3]
        early["tak_K"] = early.outcome.isin([1, 2])
        early["tak_M"] = early.outcome.isin([1, 3])
        for key, own, received in [("iid_woman", "tak_K", "tak_M"), ("iid_man", "tak_M", "tak_K")]:
            rates = early.groupby(key)[[own, received]].mean()
            history.loc[later.index, key + "_dane"] = later[key].map(rates[own])
            history.loc[later.index, key + "_otrzymane"] = later[key].map(rates[received])
    return history.dropna()


def after_three(data):
    history = first_three(data.train)
    X = short_features(data.X_train).loc[history.index]
    y = data.y_train.loc[history.index]
    waves = data.groups_train.loc[history.index]
    results = []
    for name, features in [("ankiety i organizacja", X), ("historia", history),
                           ("oba źródła", X.join(history))]:
        for wave in sorted(waves.unique()):
            valid = waves == wave
            score = predict(features, y, ~valid, valid)
            truth = y.loc[valid].to_numpy()
            count = max(1, round(0.1 * len(truth)))
            selected = np.argsort(-score, kind="stable")[:count]
            results.append({"wariant": name, "fala": wave, "pary": len(truth),
                            "AUC": roc_auc_score(truth, score), "propozycje": count,
                            "trafienia": truth[selected].sum()})
    return pd.DataFrame(results)
