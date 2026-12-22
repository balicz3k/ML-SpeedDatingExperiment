"""Etap 3: ten sam model i te same fale, różne rozkłady klas na treningu."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler, SMOTENC
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .speed_dating import SEED, TRAITS, precision_at_k


PEOPLE = ("woman", "man")
POINTS = [[f"{trait}1_1_{person}" for trait in TRAITS] for person in PEOPLE]
NUMERIC = ["age_woman", "age_man", "int_corr_woman", *POINTS[0], *POINTS[1]]
CATEGORICAL = ["race_woman", "goal_woman", "race_man", "goal_man"]
FEATURES = NUMERIC + CATEGORICAL
METHODS = ("brak", "wagi", "ROS", "RUS", "SMOTENC")
METRICS = ["AP", "recall", "P@10%", "AUC", "Brier", "czas_ms"]


def _complete(frame):
    """Po imputacji medianami suma sześciu udziałów nie musi już wynosić 100."""
    for block in POINTS:
        total = frame[block].sum(axis=1)
        frame[block] = frame[block].div(total.replace(0, np.nan), axis=0).fillna(1 / 6) * 100
    return frame


@dataclass
class PairModel:
    imputer: ColumnTransformer
    scaler: StandardScaler
    encoder: ColumnTransformer
    lr: LogisticRegression

    def transform(self, X):
        frame = _complete(self.imputer.transform(X[FEATURES]))
        frame[NUMERIC] = self.scaler.transform(frame[NUMERIC])
        return self.encoder.transform(frame)

    def score(self, X):
        return self.lr.predict_proba(self.transform(X))[:, 1]


def synthetic_checks(real, synthetic):
    """Liczba wierszy z co najmniej jednym problemem danego rodzaju (skale oryginalne)."""
    values = synthetic[NUMERIC]
    outside = (values < real[NUMERIC].min() - 1e-8) | (values > real[NUMERIC].max() + 1e-8)
    unknown = [~synthetic[c].isin(real[c]) for c in CATEGORICAL]
    bad_sum = [~np.isclose(synthetic[b].sum(axis=1), 100) for b in POINTS]
    ages = synthetic[["age_woman", "age_man"]]
    # Prawidłowe osobno kody nie gwarantują, że taki zestaw wystąpił wśród par.
    new_combo = ~pd.MultiIndex.from_frame(synthetic[CATEGORICAL]).isin(
        pd.MultiIndex.from_frame(real[CATEGORICAL]))
    return {
        "syntetyczne": len(synthetic),
        "poza_zakresem": int(outside.any(axis=1).sum()),
        "obcy_kod": int(np.any(unknown, axis=0).sum()),
        "błędna_suma": int(np.any(bad_sum, axis=0).sum()),
        "ułamkowy_wiek": int((~np.isclose(ages, ages.round())).any(axis=1).sum()),
        "nowy_układ_kodów": int(new_combo.sum()),
    }


def fit_pairs(X, y, method="brak", seed=SEED, audit=None):
    """X i y to wyłącznie udostępnione przykłady treningowe. Walidacja nie trafia do samplera."""
    if method not in METHODS:
        raise ValueError(method)
    imputer = ColumnTransformer([
        ("liczby", SimpleImputer(strategy="median", keep_empty_features=True), NUMERIC),
        ("kody", SimpleImputer(strategy="most_frequent", keep_empty_features=True), CATEGORICAL),
    ], verbose_feature_names_out=False).set_output(transform="pandas")
    real = _complete(imputer.fit_transform(X[FEATURES].astype(float)))
    scaler = StandardScaler().fit(real[NUMERIC])
    train = real.copy()
    train[NUMERIC] = scaler.transform(real[NUMERIC])
    labels = np.asarray(y)
    if method in ("ROS", "RUS", "SMOTENC"):
        sampler = {
            "ROS": RandomOverSampler(random_state=seed),
            "RUS": RandomUnderSampler(random_state=seed),
            "SMOTENC": SMOTENC(categorical_features=CATEGORICAL, k_neighbors=5, random_state=seed),
        }[method]
        train, labels = sampler.fit_resample(train, labels)
    if audit is not None:
        audit.update(n_po=len(labels), match_po=int(labels.sum()))
        if method == "SMOTENC":
            extra = train.iloc[len(real):].copy()
            extra[NUMERIC] = scaler.inverse_transform(extra[NUMERIC])
            audit.update(synthetic_checks(real, extra))

    encoder = ColumnTransformer([
        ("liczby", "passthrough", NUMERIC),
        ("kody", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    lr = LogisticRegression(C=1., max_iter=5000, random_state=seed,
                            class_weight="balanced" if method == "wagi" else None)
    lr.fit(encoder.fit_transform(train), labels)
    return PairModel(imputer, scaler, encoder, lr)


def metrics(y, p):
    return {"AP": average_precision_score(y, p),
            "recall": recall_score(y, p >= .5, zero_division=0),
            "P@10%": precision_at_k(y, p, .1),
            "AUC": roc_auc_score(y, p),
            "Brier": brier_score_loss(y, p)}


def summary(rows, by, columns=METRICS):
    stats = rows.groupby(by, sort=False)[columns].agg(["mean", "std"])
    stats.columns = [f"{col}_{measure}" for col, measure in stats.columns]
    return stats.reset_index()


def _calibrator(X, y, groups, method, seed):
    """Sigmoida na logitach spoza wewnętrznego foldu; etykiety w naturalnej proporcji."""
    logits = np.empty(len(y))
    for train, valid in GroupKFold(n_splits=3).split(X, groups=groups):
        model = fit_pairs(X.iloc[train], y.iloc[train], method, seed)
        logits[valid] = model.lr.decision_function(model.transform(X.iloc[valid]))
    return LogisticRegression(C=1., max_iter=5000).fit(logits[:, None], y)


def compare_methods(X, y, groups, splits):
    """Pomiar czasu głównego dopasowania obejmuje audyt; kalibracja ma osobny licznik."""
    rows, checks = [], []
    for fold, (train, valid) in enumerate(splits):
        x_fit, y_fit = X.iloc[train], y.iloc[train]
        x_val, y_val = X.iloc[valid], y.iloc[valid]
        seed = SEED + fold
        for method in METHODS:
            audit = {}
            start = perf_counter()
            model = fit_pairs(x_fit, y_fit, method, seed, audit)
            fit_ms = 1000 * (perf_counter() - start)
            if method == "SMOTENC":
                checks.append({"fold": fold, **audit})
            p = model.score(x_val)
            start = perf_counter()
            sigmoid = _calibrator(x_fit, y_fit, groups.iloc[train], method, seed)
            calibration_ms = 1000 * (perf_counter() - start)
            logits = model.lr.decision_function(model.transform(x_val))
            calibrated = sigmoid.predict_proba(logits[:, None])[:, 1]
            rows.append({
                "fold": fold, "metoda": method, "seed": seed, "n_train": len(train),
                "n_val": len(valid), "n_po": audit["n_po"], "match_po": audit["match_po"],
                "udział_train": y_fit.mean(), "udział_val": y_val.mean(),
                **metrics(y_val, p), "czas_ms": fit_ms,
                "recall_udział": recall_score(y_val, p >= y_fit.mean()),
                "wskazane_05": (p >= .5).mean(), "wskazane_udział": (p >= y_fit.mean()).mean(),
                "Brier_kal": brier_score_loss(y_val, calibrated),
                "recall_kal": recall_score(y_val, calibrated >= .5),
                "średnia_p": p.mean(), "średnia_kal": calibrated.mean(),
                "kalibracja_ms": calibration_ms,
            })
    return pd.DataFrame(rows), pd.DataFrame(checks)
