"""Kontrole wniosków etapu 2 na 13 falach rozwojowych. Test nie bierze udziału,
a fale kontrolne (holdout) służą tylko do powtórzenia reguły wyboru dla innych ziaren.

Uruchomienie z katalogu głównego: python -m src.controls
"""
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from . import speed_dating as sd

ROOT = sd.DATA.parent
OUT = ROOT / "out" / "eksperymenty"
REPORT = ROOT / "raport"
C_VALUES = [1, 0.1, 0.01, 0.001]
K_VALUES = [5, 10, 15, 20, 30, 45, 60, 90, 130]
WAVE_COUNTS = [2, 4, 6, 8, 10]
INNER_SEEDS = [0, 1, 2, 3, 4]
DRAWS = 4
SELECTOR_SEEDS = list(range(42, 62))


def full_pipeline(columns, C):
    model = LogisticRegression(C=C, class_weight="balanced", max_iter=5000)
    return sd.make_pipeline("mediana", model, columns)


def short_pipeline(C):
    model = sd.short_model()
    model.set_params(model__C=C)
    return model


def regularisation(X, y, waves, columns, splits):
    """AUC dla czterech wartości C, na pełnym i krótkim zestawie cech."""
    rows = []
    for C in C_VALUES:
        for name, make in (("123 cechy", lambda: full_pipeline(columns, C)),
                           ("22 cechy", lambda: short_pipeline(C))):
            table, _ = sd.cross_validate(make, X, y, waves, splits)
            rows.append({"cechy": name, "C": C, "AUC": table["ROC AUC"].mean(),
                         "std": table["ROC AUC"].std(), "AUC uczenie": table["ROC AUC train"].mean()})
    return pd.DataFrame(rows)


def variant_scores(X, y, columns, fit, val):
    """AUC każdego wariantu regresji: bez selekcji, ExtraTrees i filtr korelacji."""
    prep = sd.make_preprocess(columns)
    A, B = prep.fit_transform(X.iloc[fit]), prep.transform(X.iloc[val])
    target, truth = y.iloc[fit], y.iloc[val]
    trees = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                                 random_state=sd.SEED).fit(A, target)
    order = np.argsort(-trees.feature_importances_)
    chosen = {"bez selekcji": np.arange(A.shape[1])}
    for k in K_VALUES:
        chosen[f"ExtraTrees {k}"] = order[:k]
        chosen[f"korelacje {k}"] = np.flatnonzero(sd.CorrelationFilter(k).fit(A, target).get_support())
    return {name: roc_auc_score(truth, sd.baseline_model().fit(A[:, cols], target).predict_proba(B[:, cols])[:, 1])
            for name, cols in chosen.items()}


def nested_choice(X, y, waves, columns, splits):
    """Wewnętrzne foldy wybierają wariant, zewnętrzny fold mierzy tylko ten wybór."""
    jobs = [(i, None, fit, val) for i, (fit, val) in enumerate(splits)]
    for i, (fit, _) in enumerate(splits):
        for seed in INNER_SEEDS:
            inner = GroupKFold(5, shuffle=True, random_state=seed)
            jobs += [(i, seed, fit[a], fit[b]) for a, b in inner.split(fit, groups=waves.iloc[fit])]
    results = Parallel(-1)(delayed(variant_scores)(X, y, columns, fit, val) for _, _, fit, val in jobs)
    outer = {i: r for (i, seed, _, _), r in zip(jobs, results) if seed is None}
    rows = []
    for seed in INNER_SEEDS:
        for i in outer:
            inner = pd.DataFrame([r for (j, s, _, _), r in zip(jobs, results) if j == i and s == seed])
            best = inner.mean().idxmax()
            rows.append({"ziarno": seed, "fold": i, "wybrany": best, "AUC": outer[i][best]})
    return pd.DataFrame(rows), pd.DataFrame(outer.values()).mean()


def wave_curve(X, y, waves, columns, splits):
    """Krzywa uczenia, w której dokładamy całe fale, a nie pojedyncze wiersze."""
    models = {"LR (baseline)": lambda: full_pipeline(columns, 1), "LR 22": lambda: short_pipeline(0.01)}

    def one(name, count, split, draw):
        # Przy dwóch falach część kolumn bywa pusta; imputer je wtedy pomija.
        warnings.filterwarnings("ignore", message="Skipping features")
        fit, val = splits[split]
        rng = np.random.default_rng(100 * split + draw)
        picked = rng.choice(np.unique(waves.iloc[fit]), count, replace=False)
        part = fit[np.isin(waves.iloc[fit], picked)]
        model = models[name]().fit(X.iloc[part], y.iloc[part])
        return {"model": name, "fale": count, "fold": split, "losowanie": draw, "pary": len(part),
                "AUC": roc_auc_score(y.iloc[val], model.predict_proba(X.iloc[val])[:, 1])}

    return pd.DataFrame(Parallel(-1)(delayed(one)(name, count, split, draw)
                        for name in models for count in WAVE_COUNTS
                        for split in range(len(splits)) for draw in range(DRAWS)))


def selector_seeds(data, splits):
    """Czy reguła wyboru wskaże ten sam wariant, gdy selektor ExtraTrees dostanie inne ziarno?"""
    X, y = data.X_train, data.y_train
    folds = [(X.iloc[f], y.iloc[f], X.iloc[v], y.iloc[v]) for f, v in splits]
    folds.append((X, y, data.X_test, data.y_test))

    def one(seed, fold):
        A, target, B, truth = folds[fold]
        step = ("selekcja", sd.make_selector("ExtraTrees", 45, seed))
        model = sd.make_pipeline("mediana", sd.baseline_model(), data.columns, [step]).fit(A, target)
        return roc_auc_score(truth, model.predict_proba(B)[:, 1])

    values = Parallel(-1)(delayed(one)(s, f) for s in SELECTOR_SEEDS for f in range(len(folds)))
    values = np.reshape(values, (len(SELECTOR_SEEDS), len(folds)))
    table = pd.DataFrame({"ziarno": SELECTOR_SEEDS, "CV AUC": values[:, :-1].mean(axis=1), "holdout AUC": values[:, -1]})
    finalists = pd.read_csv(OUT / "strojenie_podsumowanie.csv").set_index("model")
    rivals = finalists.drop(index="LR (baseline) + ExtraTrees (45)")
    table["lider CV"] = table["CV AUC"] > rivals["CV AUC"].max()
    table["wybrany"] = table["lider CV"] & (table["holdout AUC"] >= rivals.loc["RF", "holdout AUC"])
    return table


def write_report(reg, nested, ordinary, curve, seeds):
    number = sd.tex_number
    runs = nested.groupby("ziarno")["AUC"].mean()
    auc = reg.pivot(index="C", columns="cechy", values="AUC").sort_index(ascending=False)
    train = reg.pivot(index="C", columns="cechy", values="AUC uczenie")
    means = curve.groupby(["model", "fale"])["AUC"].mean()
    macros = {"NestedAuc": number(runs.mean()), "NestedMin": number(runs.min()), "NestedMax": number(runs.max()),
              "OrdinaryBest": number(ordinary.max()), "FullStrongAuc": number(auc.loc[0.001, "123 cechy"]),
              "FullWeakAuc": number(auc.loc[1, "123 cechy"]),
              "WavesBaseFirst": number(means["LR (baseline)", 2]), "WavesBaseLast": number(means["LR (baseline)", 10]),
              "WavesShortFirst": number(means["LR 22", 2]), "WavesShortLast": number(means["LR 22", 10]),
              "SeedsAuc": number(seeds["CV AUC"].mean()), "SeedsMin": number(seeds["CV AUC"].min()),
              "SeedsMax": number(seeds["CV AUC"].max()), "SeedsHold": number(seeds["holdout AUC"].mean()),
              "SeedsChosen": int(seeds["wybrany"].sum()), "SeedsCount": len(seeds)}
    sd.write_macros(REPORT / "wyniki_kontrole.tex", macros, "src/controls.py")
    lines = [f"${f'{C:g}'.replace('.', '{,}')}$ & {number(auc.loc[C, '123 cechy'])} & "
             f"{number(train.loc[C, '123 cechy'])} & {number(auc.loc[C, '22 cechy'])} \\\\" for C in auc.index]
    table = ["% wygenerowane przez src/controls.py", r"\begin{table}[H]", r"\centering", r"\small",
             r"\caption{Siła regularyzacji a~średnie ROC AUC w~10 podziałach. Mniejsze $C$ to silniejsza kara.}",
             r"\label{tab:regularyzacja}", r"\begin{tabular}{lccc}", r"\toprule",
             r"$C$ & 123 cechy & 123, uczenie & 22 cechy \\", r"\midrule", *lines, r"\bottomrule",
             r"\end{tabular}", r"\end{table}"]
    (REPORT / "tab_regularyzacja.tex").write_text("\n".join(table) + "\n", encoding="utf-8")


def main():
    data = sd.development_data(sd.load_data())
    X, y, waves = data.X_train, data.y_train, data.groups_train
    splits = sd.group_splits(X, y, waves)
    reg = regularisation(X, y, waves, data.columns, splits)
    nested, ordinary = nested_choice(X, y, waves, data.columns, splits)
    curve = wave_curve(X, y, waves, data.columns, splits)
    seeds = selector_seeds(data, splits)
    for name, table in (("ziarna_selektora", seeds), ("regularyzacja", reg), ("zagniezdzona", nested), ("krzywa_fal", curve)):
        table.to_csv(OUT / f"kontrola_{name}.csv", index=False)
    write_report(reg, nested, ordinary, curve, seeds)
    print(seeds.round(3).to_string(index=False))
    print(reg.round(3).to_string(index=False))
    print("Zwykła CV, trzy najlepsze:", ordinary.nlargest(3).round(4).to_dict())
    print("Zagnieżdżona CV na ziarno:", nested.groupby("ziarno")["AUC"].mean().round(4).to_dict())
    print(nested["wybrany"].value_counts().to_string())
    print(curve.groupby(["model", "fale"])["AUC"].mean().unstack().round(3).to_string())


if __name__ == "__main__":
    main()
