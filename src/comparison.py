"""Diagnostyka walidacji i eksport tabel z notatnika 5."""
from itertools import combinations
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.metrics import cohen_kappa_score, roc_auc_score

from .speed_dating import SEED, predict_score, scores_ext, tex_number


def fold_plan(splits, waves, folds=5):
    """Sprawdza rozłączność fal i dokładnie jedną predykcję na parę w powtórzeniu."""
    assert len(splits) == 2 * folds
    plan = []
    for i, (train, valid) in enumerate(splits):
        a, b = waves.iloc[train], waves.iloc[valid]
        assert not set(a) & set(b) and len(a) + len(b) == len(waves)
        plan.append({"split": i, "powtórzenie": i // folds + 1, "fold": i % folds + 1,
                     "n_train": len(a), "n_val": len(b),
                     "fale_train": sorted(a.unique().astype(int).tolist()),
                     "fale_val": sorted(b.unique().astype(int).tolist())})
    for start in range(0, len(splits), folds):
        valid = np.concatenate([v for _, v in splits[start:start + folds]])
        np.testing.assert_array_equal(np.sort(valid), np.arange(len(waves)))
    return pd.DataFrame(plan)


def _evaluate(factory, X, y, waves, train, valid, split, permutation):
    """Jak cross_validate, ale zachowuje też cechy, wagi i diagnostykę z tego samego dopasowania."""
    model = factory()
    Xt, yt = X.iloc[train], y.iloc[train]
    Xv, yv = X.iloc[valid], y.iloc[valid]
    kwargs = {"groups": waves.iloc[train].to_numpy()} if getattr(model, "needs_groups", False) else {}
    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always", ConvergenceWarning)
        start = perf_counter()
        model.fit(Xt, yt, **kwargs)
        elapsed = perf_counter() - start
    convergence = sum(issubclass(w.category, ConvergenceWarning) for w in notices)
    for w in notices:
        if not issubclass(w.category, ConvergenceWarning):
            warnings.warn(w.message, w.category)
    score = predict_score(model, Xv)
    row = {"split": split, "czas [s]": elapsed, "ostrzeżenia o zbieżności": convergence,
           "ROC AUC train": roc_auc_score(yt, predict_score(model, Xt)), **scores_ext(yv, score)}

    steps = getattr(model, "named_steps", {})
    if "selekcja" in steps or permutation:
        names = steps["preprocess"].get_feature_names_out()
        row["liczba cech"] = len(names)
        if "selekcja" in steps:
            selected = names[steps["selekcja"].get_support()]
            row["cechy"] = [n.split("__", 1)[-1] for n in selected]
    if hasattr(model, "meta_"):
        row.update({f"waga {name}": w for (name, _), w in zip(model.estimators, model.meta_.coef_[0])})
    importance = None
    if permutation:
        result = permutation_importance(model, Xv, yv, scoring="roc_auc", n_repeats=3,
                                        random_state=SEED + split, n_jobs=1)
        importance = pd.Series(result.importances_mean, index=X.columns, name=split)
    return row, score, importance


def evaluate(factory, X, y, waves, splits, permutation=False):
    """Jeden przebieg CV. Zwraca metryki, wyniki OOF z obu powtórzeń i ważności RF."""
    results = Parallel(n_jobs=-1)(
        delayed(_evaluate)(factory, X, y, waves, t, v, i, permutation)
        for i, (t, v) in enumerate(splits)
    )
    rows, scores, importance = zip(*results)
    oof = np.full((len(y), 2), np.nan)
    for i, ((_, valid), score) in enumerate(zip(splits, scores)):
        oof[valid, i // (len(splits) // 2)] = score
    assert np.isfinite(oof).all()
    return pd.DataFrame(rows), oof, pd.concat(importance, axis=1) if permutation else None


def top_in_wave(scores, waves, fraction=0.10):
    """Dokładnie k zaproszeń na falę. Przy remisie decyduje kolejność w danych."""
    rank = scores.groupby(waves).rank(method="first", ascending=False)
    size = waves.groupby(waves).transform("size")
    budget = (fraction * size).round().clip(lower=1).astype(int)
    chosen = rank.le(budget, axis=0)
    counts = chosen.groupby(waves).sum()
    assert counts.eq(budget.groupby(waves).first(), axis=0).all().all()
    return chosen, rank.astype(int), budget


def common_errors(y, scores, chosen):
    """Q operuje na poprawności, kappa na decyzjach, korelacja na wynikach."""
    correct = chosen.eq(y, axis=0)
    rho = scores.corr(method="spearman")
    rows = []
    for first, second in combinations(scores.columns, 2):
        a, b = correct[first], correct[second]
        same = (a & b).sum() * (~a & ~b).sum()
        different = (a & ~b).sum() * (~a & b).sum()
        rows.append({"model A": first, "model B": second,
                     "wspólne FP": (~a & ~b & y.eq(0)).sum(),
                     "wspólne FN": (~a & ~b & y.eq(1)).sum(),
                     "wspólny błąd": (~a & ~b).mean(), "Spearman": rho.loc[first, second],
                     "Q": (same - different) / (same + different) if same + different else np.nan,
                     "kappa": cohen_kappa_score(chosen[first], chosen[second])})
    return pd.DataFrame(rows)


def subgroups(raw):
    """Kategorie z ankiety przed spotkaniem; braków nie traktujemy jako osobnej grupy."""
    race = {1: "czarnoskóra", 2: "biała", 3: "latynoska", 4: "azjatycka", 5: "rdzenna", 6: "inna"}
    goal = {1: "zabawa", 2: "nowi ludzie", 3: "randka", 4: "poważny związek",
            5: "dla samego udziału", 6: "inny"}

    def age(column):
        return pd.cut(raw[column], [0, 22, 25, 28, np.inf], labels=["≤22", "23–25", "26–28", "29+"])

    same = raw["race_woman"].eq(raw["race_man"]).where(raw[["race_woman", "race_man"]].notna().all(axis=1))
    return {
        "wiek kobiety": age("age_woman"),
        "wiek mężczyzny": age("age_man"),
        "różnica wieku": pd.cut((raw.age_man - raw.age_woman).abs(), [-1, 1, 3, 6, np.inf],
                                 labels=["0–1", "2–3", "4–6", "7+"]),
        "rasa kobiety": raw.race_woman.map(race),
        "rasa mężczyzny": raw.race_man.map(race),
        "rasa pary": same.map({False: "różna", True: "ta sama"}),
        "cel kobiety": raw.goal_woman.map(goal),
        "cel mężczyzny": raw.goal_man.map(goal),
        "fala": raw.wave_woman.astype(int),
    }


def group_scores(raw, y, scores, chosen, base, best):
    """Budżet ustalono dla fali, nie dla każdej podgrupy z osobna."""
    rows = []
    for variable, labels in subgroups(raw).items():
        for label, part in raw.groupby(labels, observed=True):
            idx = part.index
            truth = y.loc[idx]
            row = {"zmienna": variable, "grupa": str(label), "pary": len(idx),
                   "K": part.iid_woman.nunique(), "M": part.iid_man.nunique(),
                   "matche": truth.sum(), "matche %": 100 * truth.mean()}
            enough = len(idx) >= 40 and min(truth.sum(), len(idx) - truth.sum()) >= 5
            for code, model in [("B", base), ("N", best)]:
                invited = chosen.loc[idx, model]
                row[f"AUC {code}"] = roc_auc_score(truth, scores.loc[idx, model]) if enough else np.nan
                row[f"FP {code}"] = (invited & truth.eq(0)).sum()
                row[f"FN {code}"] = (~invited & truth.eq(1)).sum()
                row[f"błąd % {code}"] = 100 * invited.ne(truth).mean()
            rows.append(row)
    return pd.DataFrame(rows)


def _table(name, caption, columns, header, rows, wide=True):
    environment = "table*" if wide else "table"
    lines = [r"\begin{" + environment + ("}[t]" if wide else "}[H]"), r"\centering",
             r"\caption{" + caption + "}", r"\label{tab:" + name + "}", r"\footnotesize",
             r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}" + columns + "@{}}",
             r"\toprule", header + r"\\", r"\midrule", *rows, r"\bottomrule",
             r"\end{tabular}", r"\end{" + environment + "}"]
    Path(f"raport/tab_{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_tables(comparison, descriptions, teams, best, groups, stable):
    """Tabele z tych samych obiektów, które są wyświetlane w notatniku."""
    def pm(row, metric):
        return tex_number(row[metric + " mean"]) + r" $\pm$ " + tex_number(row[metric + " std"])

    rows = []
    for name, r in comparison.iterrows():
        cells = [name, descriptions[name], pm(r, "ROC AUC"), pm(r, "AP"), pm(r, "P@10%"),
                 tex_number(r["P@20% mean"]), tex_number(r["F1 (match) mean"]),
                 tex_number(r["ROC AUC train mean"]), tex_number(r["czas [s] mean"], 2)]
        rows.append(" & ".join(cells) + r"\\")
    _table("modele", r"Porównanie na 13 falach: 2 razy 5 foldów grupowych. Podano średnie, a dla pierwszych "
           r"trzech miar także odchylenie standardowe. Czas dotyczy uczenia na jednym foldzie.", "llccccccr",
           r"Model & Ustawienia & ROC AUC & AP & P@10\% & P@20\% & F1 (0,5) & AUC uczenie & Czas [s]", rows)

    rows = []
    first_team = teams.index[teams["rodzaj"].eq("zespół")][0]
    for name, r in teams.iterrows():
        if name == first_team:
            rows.append(r"\midrule")
        cells = [name, pm(r, "ROC AUC"), tex_number(r["P@10% mean"]), tex_number(r["czas [s] mean"], 2)]
        rows.append(" & ".join(cells) + r"\\")
    _table("zespoly", "Modele odniesienia i zespoły. Najlepszy pojedynczy: " + best +
           ". Czas uczenia na fold.", "lccr", r"Model & ROC AUC & P@10\% & Czas [s]", rows, wide=False)

    rows = []
    for variable, part in groups.groupby("zmienna", sort=False):
        if variable == "fala":
            continue
        for i, (_, r) in enumerate(part.iterrows()):
            cells = [variable if i == 0 else "", r["grupa"].replace("≤", r"$\leq$"),
                     str(r["pary"]), str(r["K"]), str(r["M"]), tex_number(r["matche %"], 1)]
            for code in ["B", "N"]:
                auc = r[f"AUC {code}"]
                cells.extend(["--" if pd.isna(auc) else tex_number(auc), str(r[f"FP {code}"]),
                              str(r[f"FN {code}"]), tex_number(r[f"błąd % {code}"], 1)])
            rows.append(" & ".join(cells) + r"\\")
    _table("grupy", r"Predykcje spoza foldu, top 10\% w każdej fali. K i M: liczby różnych kobiet "
           r"i mężczyzn; B: regresja bazowa; N: " + best + r". Brak AUC przy mniej niż 40 parach lub "
           r"5 przykładach którejś klasy.", "llrrrrcrrrcrrr",
           r"Zmienna & Grupa & Pary & K & M & Match \% & AUC B & FP B & FN B & Błąd \% B "
           r"& AUC N & FP N & FN N & Błąd \% N", rows)
    names = [r"\texttt{" + feature.replace("_", r"\_") + "}" for feature in stable]
    Path("raport/cechy_stabilne.tex").write_text((", ".join(names) or "brak") + "\n", encoding="utf-8")
