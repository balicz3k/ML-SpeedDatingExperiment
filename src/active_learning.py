"""Etap 3: symulacja pytań o decyzje par na niezmiennej puli treningowej."""
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from .imbalance import FEATURES, METRICS, fit_pairs, metrics, summary


STRATEGIES = ("losowanie", "niepewność", "niepewność + różnorodność")
SEEDS = (42, 43, 44)
BUDGETS = tuple(range(10, 100, 10))
FULL = "pełny nadzór"


def query(model, pool, count, strategy, rng):
    """Zwraca pozycje w bieżącej puli. Strategia nie otrzymuje żadnych etykiet."""
    if strategy not in STRATEGIES:
        raise ValueError(strategy)
    if strategy == "losowanie" or model is None:
        return rng.choice(len(pool), count, replace=False)
    points = model.transform(pool)
    distance = np.abs(model.lr.predict_proba(points)[:, 1] - .5)
    order = np.argsort(distance, kind="stable")
    if strategy == "niepewność":
        return order[:count]

    # Najpierw ograniczamy wybór do 3 razy liczniejszej grupy niepewnych par.
    # Każda kolejna ma być jak najdalej od najbliższego już wybranego przykładu.
    candidates = order[:3 * count]
    vectors = points[candidates]
    nearest = np.full(len(candidates), np.inf)
    selected = []
    for _ in range(count):
        i = int(nearest.argmax())  # w pierwszym kroku najbardziej niepewna para
        selected.append(i)
        dist = cdist(vectors, vectors[[i]], metric="sqeuclidean").ravel()
        nearest = np.minimum(nearest, dist)
        nearest[i] = -np.inf  # nie powtarzaj wiersza nawet przy identycznych wektorach
    return candidates[selected]


def trajectory(X, reveal, strategy, seed, budgets=BUDGETS):
    """Generator nie widzi walidacji. Wyrocznia odpowiada tylko na nowe pytania."""
    rng = np.random.default_rng(seed)
    hidden = np.arange(len(X))
    seen = np.array([], dtype=int)
    labels = np.array([], dtype=int)
    model = None
    elapsed = 0.
    for budget in budgets:
        start = perf_counter()
        count = round(len(X) * budget / 100) - len(seen)
        if not 0 < count <= len(hidden):
            raise ValueError("Budżety muszą dawać rosnącą liczbę par z puli.")
        positions = query(model, X.iloc[hidden], count, strategy, rng)
        batch = hidden[positions]
        hidden = np.delete(hidden, positions)
        seen = np.concatenate([seen, batch])
        labels = np.concatenate([labels, reveal(batch)])
        # Nie dobieramy startu z góry według klas. Przy jednej klasie dalej losujemy.
        model = fit_pairs(X.iloc[seen], labels) if np.unique(labels).size == 2 else None
        elapsed += 1000 * (perf_counter() - start)
        yield budget, batch, len(seen), labels.mean(), model, elapsed


def simulate(X, y, splits, seeds=SEEDS, budgets=BUDGETS):
    """Pełny nadzór liczony raz na fold. Indeksy zapytań dotyczą 13 fal rozwojowych."""
    rows = []
    X = X[FEATURES]
    for fold, (train, valid) in enumerate(splits):
        pool, x_val = X.iloc[train], X.iloc[valid]

        def reveal(indices):
            return y.iloc[train[indices]].to_numpy()

        for seed in seeds:
            for strategy in STRATEGIES:
                for budget, batch, size, rate, model, ms in trajectory(
                        pool, reveal, strategy, seed, budgets):
                    p = model.score(x_val) if model is not None else np.full(len(valid), rate)
                    rows.append({
                        "fold": fold, "seed": seed, "strategia": strategy, "budżet": budget,
                        "n_train": len(train), "etykiety": size, "udział_match": rate,
                        "nowe_indeksy": " ".join(map(str, train[batch])),
                        **metrics(y.iloc[valid], p), "czas_ms": ms,
                    })
        start = perf_counter()
        model = fit_pairs(pool, y.iloc[train])
        elapsed = 1000 * (perf_counter() - start)
        rows.append({
            "fold": fold, "seed": None, "strategia": FULL, "budżet": 100,
            "n_train": len(train), "etykiety": len(train), "udział_match": y.iloc[train].mean(),
            "nowe_indeksy": "", **metrics(y.iloc[valid], model.score(x_val)), "czas_ms": elapsed,
        })
    return pd.DataFrame(rows)


def learning_curve(rows):
    """Najpierw średnia po ziarnach, potem równoważne foldy (nie 30 niezależnych prób)."""
    columns = ["etykiety", "udział_match", *METRICS]
    by = ["strategia", "budżet"]
    folds = rows.groupby([*by, "fold"], sort=False, as_index=False)[columns].mean()
    return summary(folds, by, columns)
