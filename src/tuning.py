"""Porównanie strategii szukania ustawień lasu. Bez dostępu do holdoutu i testu."""
import argparse
import json
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from . import speed_dating as sd


# Pierwsza wartość każdego genu to ustawienie lasu z porównania modeli.
OPTIONS = {
    "min_samples_leaf": [10, 5, 20, 40],
    "max_features": ["sqrt", 0.02, 0.05, 0.2],
    "max_depth": [None, 4, 8, 16],
    "class_weight": ["balanced_subsample", None],
    "max_samples": [None, 0.65, 0.85],
}
DEFAULT = {name: values[0] for name, values in OPTIONS.items()}
SEEDS = (42, 43, 44)
POPULATION = 12
ELITES = 2
CHILDREN = 8
GENERATIONS = 7
BUDGET = POPULATION + (GENERATIONS - 1) * CHILDREN
LOG_NAMES = {"grid": "grid.csv", "optuna": "optuna.csv", "ga_rf": "ga_rf.csv", "ga": "ga.csv"}


def forest(params):
    return sd.model_zoo()["RF"]().set_params(**params)


def encode_fold(data, train, valid):
    """Dopasuj medianę i kodowanie raz na fold, nie raz na osobnika.

    Każda transformacja jest tu jednokolumnowa. Dzięki temu można stosować maskę
    po kodowaniu, o ile usuwamy wszystkie kolumny one-hot należące do danej cechy.
    Dla KNN lub MICE taki skrót byłby błędny.
    """
    columns = data.columns
    preprocess = sd.make_preprocess(columns)
    learn = preprocess.fit_transform(data.X_train.iloc[train])
    check = preprocess.transform(data.X_train.iloc[valid])
    names = preprocess.get_feature_names_out()
    owners = []
    for encoded in names:
        kind, feature = encoded.split("__", 1)
        if kind == "nominalne":
            feature = next(name for name in columns.nominal if feature.startswith(name + "_"))
        owners.append(columns.all.index(feature))
    return (learn.astype("float32"), check.astype("float32"), data.y_train.iloc[train].to_numpy(),
            data.y_train.iloc[valid].to_numpy(), np.asarray(owners))


def assess_fold(fold, params, mask):
    learn, check, y_train, y_valid, owners = fold
    included = mask[owners]
    model = forest(params)
    start = perf_counter()
    model.fit(learn[:, included], y_train)
    score = model.predict_proba(check[:, included])[:, 1]
    return (roc_auc_score(y_valid, score), sd.precision_at_k(y_valid, score, 0.1),
            perf_counter() - start)


def evaluate(batch, folds, workers):
    tasks = (delayed(assess_fold)(fold, params, mask)
             for params, mask in batch for fold in folds)
    measurements = np.asarray(workers(tasks)).reshape(len(batch), len(folds), 3)
    results = []
    for (params, mask), values in zip(batch, measurements):
        auc, precision, seconds = values.T
        results.append({
            "parametry": json.dumps(params, sort_keys=True),
            "maska": "".join(map(str, mask.astype(int))),
            "n_cech": int(mask.sum()),
            "ROC AUC mean": auc.mean(), "ROC AUC std": auc.std(ddof=1),
            "P@10% mean": precision.mean(), "P@10% std": precision.std(ddof=1),
            "AUC foldy": json.dumps(auc.tolist()), "P@10% foldy": json.dumps(precision.tolist()),
            "suma czasu foldów [s]": seconds.sum(),
        })
    return results


def grid(n_features):
    for leaf, fraction in product(OPTIONS["min_samples_leaf"], OPTIONS["max_features"]):
        params = dict(DEFAULT, min_samples_leaf=leaf, max_features=fraction)
        yield params, np.ones(n_features, dtype=bool)


def optuna_search(seed, n_features, assess, budget):
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.enqueue_trial(DEFAULT)
    # Cztery równoległe próby. Po każdej paczce TPE zna już nowe wyniki.
    for start in range(0, budget, 4):
        trials = [study.ask() for _ in range(min(4, budget - start))]
        batch = []
        for trial in trials:
            params = {name: trial.suggest_categorical(name, choices) for name, choices in OPTIONS.items()}
            batch.append((params, np.ones(n_features, dtype=bool)))
        for trial, score in zip(trials, assess(batch, None)):
            study.tell(trial, score)


def draw_params(rng):
    return {name: choices[rng.integers(len(choices))] for name, choices in OPTIONS.items()}


def breed(rng, population, with_mask):
    """Turniej trzech rodziców, krzyżowanie jednorodne i mutacja."""
    def tournament():
        indices = rng.choice(len(population), size=3, replace=False)
        winner = max(indices, key=lambda i: population[i][0])
        return population[winner][1]

    first, second = tournament(), tournament()
    params, mask = first[0].copy(), first[1].copy()
    if rng.random() < 0.9:
        for name in OPTIONS:
            if rng.random() < 0.5:
                params[name] = second[0][name]
        mask = np.where(rng.random(len(mask)) < 0.5, mask, second[1])

    for name, choices in OPTIONS.items():
        if rng.random() < 0.25:
            different = [value for value in choices if value != params[name]]
            params[name] = different[rng.integers(len(different))]
    if with_mask:
        mask ^= rng.random(len(mask)) < 2 / len(mask)
        if mask.sum() < 5:
            mask[rng.choice(len(mask), 5, replace=False)] = True
    return params, mask


def genetic_search(seed, n_features, assess, with_mask, generations):
    rng = np.random.default_rng(seed)
    all_features = np.ones(n_features, dtype=bool)
    population = []
    seen = set()
    for generation in range(generations):
        count = POPULATION if generation == 0 else CHILDREN
        batch = []
        while len(batch) < count:
            if generation:
                candidate = breed(rng, population, with_mask)
            elif not batch:
                candidate = (DEFAULT, all_features)
            else:
                mask = rng.random(n_features) < 0.8 if with_mask else all_features
                candidate = (draw_params(rng), mask)
            key = (tuple(candidate[0].values()), candidate[1].tobytes())
            if key not in seen:
                seen.add(key)
                batch.append(candidate)
        scores = assess(batch, generation)
        ranked = sorted(population, key=lambda pair: pair[0], reverse=True)
        # Dwie elity i wszystkie dzieci. Od drugiego pokolenia populacja liczy 10.
        population = ranked[:ELITES] + list(zip(scores, batch))


def run(directory, n_jobs=8, quick=False):
    """Stroi las wszystkimi metodami i zapisuje próby w nowym katalogu. `quick` to krótki test działania."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    data = sd.development_data(sd.load_data())
    splits = sd.group_splits(data.X_train, data.y_train, data.groups_train)
    if quick:
        splits = splits[:2]
    folds = [encode_fold(data, train, valid) for train, valid in splits]
    n_features = len(data.columns.all)
    manifest = {
        "features": data.columns.all, "options": OPTIONS, "quick": quick,
        "trees": forest(DEFAULT).n_estimators,
        "validation_waves": [sorted(data.groups_train.iloc[j].unique().tolist()) for _, j in splits],
    }
    (directory / "protocol.json").write_text(json.dumps(manifest, indent=2))
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with Parallel(n_jobs=n_jobs, batch_size=1) as workers:
        for method, filename in LOG_NAMES.items():
            seeds = SEEDS[:1] if method == "grid" or quick else SEEDS
            for seed in seeds:
                start = perf_counter()
                rows = []

                def assess(batch, generation):
                    results = evaluate(batch, folds, workers)
                    for row in results:
                        rows.append({"metoda": method, "ziarno": seed, "nr": len(rows) + 1,
                                     "pokolenie": generation, **row})
                    return [row["ROC AUC mean"] for row in results]

                if method == "grid":
                    assess(list(grid(n_features))[:2 if quick else 16], None)
                elif method == "optuna":
                    optuna_search(seed, n_features, assess, 4 if quick else BUDGET)
                else:
                    genetic_search(seed, n_features, assess, method == "ga", 2 if quick else GENERATIONS)
                table = pd.DataFrame(rows)
                table["czas przebiegu [s]"] = perf_counter() - start
                table.to_csv(directory / filename, mode="a", index=False, header=seed == seeds[0])
                print(method, seed, len(rows), round(table["ROC AUC mean"].max(), 4),
                      round(perf_counter() - start, 1), "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    run(args.directory, args.jobs, args.quick)
