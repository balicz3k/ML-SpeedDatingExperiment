"""Jedna definicja pary, podziałów, przetwarzania i metryk dla wszystkich modeli."""
from dataclasses import dataclass, field
from pathlib import Path
import csv
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, BayesianRidge
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.feature_selection import SelectorMixin
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (roc_auc_score, average_precision_score, balanced_accuracy_score,
                             f1_score, accuracy_score)

SEED = 42
SEEDS = list(range(42, 52))          # losowość modelu na ustalonym podziale
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "out"
EXPERIMENTS = OUT / "eksperymenty"

ID_AND_LOGISTICS = ["iid", "id", "idg", "partner", "pid", "wave", "position", "positin1"]
TEXT_COLUMNS = ["field", "career", "from", "undergra", "zipcode"]
NOMINAL_BASE = ["race", "goal", "field_cd", "career_c", "condtn"]
SKEWED_BASE = ["income", "tuition", "mn_sat"]
POINT_BLOCKS = ["1_1", "2_1", "4_1"]
TRAITS = ["attr", "sinc", "intel", "fun", "amb", "shar"]
# Kolumny wyłączone w etapie 1. Lista jest stała, więc nie zależy od podziału walidacji.
SPARSE_COLUMNS = ["expnum_woman", "expnum_man", "mn_sat_man", "income_man"]
HOLDOUT_WAVES = (4, 14, 15)
TEST_WAVES = (1, 2, 9, 16, 18)


# ---------------------------------------------------------------- dane i cechy (etap 1)
def base_name(column):
    return column.rsplit("_", 1)[0] if column.endswith(("_woman", "_man")) else column


def prepare_features(frame):
    """Wybór cech + cechy pochodne. Nie uczy się niczego z danych (bez przecieku)."""
    data = frame.drop(columns=["outcome"])
    data = data.drop(columns=[c for c in data.columns
                              if base_name(c) in ID_AND_LOGISTICS + TEXT_COLUMNS + ["gender"]])
    data = data.copy()
    data["age_diff"] = data["age_man"] - data["age_woman"]
    data["same_field"] = (data["field_cd_woman"] == data["field_cd_man"]).astype(float)
    data.loc[data[["field_cd_woman", "field_cd_man"]].isna().any(axis=1), "same_field"] = np.nan
    # W pliku źródłowym brak odpowiedzi zapisano także jako „różne pochodzenie”.
    unknown = data[["race_woman", "race_man"]].isna().any(axis=1)
    data.loc[unknown, ["samerace_woman", "samerace_man"]] = np.nan
    return data.sort_index(axis=1)


def find_duplicated_columns(frame):
    """Zachowaj własny profil osoby, niezależnie od kolejności kolumn w CSV."""
    copies = {f"{name}_man": f"{name}_woman" for name in ("condtn", "int_corr", "samerace")}
    for person, partner in [("woman", "man"), ("man", "woman")]:
        for name in ("age", "race"):
            copies[f"{name}_o_{person}"] = f"{name}_{partner}"
        for abbreviation, trait in zip(("att", "sin", "int", "fun", "amb", "sha"), TRAITS):
            copies[f"pf_o_{abbreviation}_{person}"] = f"{trait}1_1_{partner}"
    for copy, original in copies.items():
        if not frame[copy].equals(frame[original]):
            raise ValueError(f"Niezgodne dane partnera: {copy} oraz {original}")
    return list(copies)


def normalise_point_blocks(frame):
    """Bloki punktowe (*1_1, *2_1, *4_1) przeliczone na udziały sumujące się do 100."""
    frame = frame.copy()
    for person in ["woman", "man"]:
        for block in POINT_BLOCKS:
            cols = [f"{t}{block}_{person}" for t in TRAITS if f"{t}{block}_{person}" in frame]
            total = frame[cols].sum(axis=1, min_count=len(cols))
            frame[cols] = frame[cols].div(total.replace(0, np.nan), axis=0) * 100
    return frame


@dataclass
class ColumnGroups:
    numeric: list
    skewed: list
    nominal: list

    @classmethod
    def from_frame(cls, frame):
        nominal = [c for c in frame.columns if base_name(c) in NOMINAL_BASE]
        skewed = [c for c in frame.columns if base_name(c) in SKEWED_BASE]
        numeric = [c for c in frame.columns if c not in nominal + skewed]
        return cls(numeric, skewed, nominal)

    @property
    def all(self):
        return self.numeric + self.skewed + self.nominal

    def subset(self, keep):
        """Tylko wybrane surowe kolumny (maska cech w selekcji i algorytmie genetycznym)."""
        keep = set(keep)
        return ColumnGroups([c for c in self.numeric if c in keep], [c for c in self.skewed if c in keep],
                            [c for c in self.nominal if c in keep])


@dataclass
class Dataset:
    train: pd.DataFrame            # surowe wiersze (z wiekiem, rasą, falą – do analizy grup)
    test: pd.DataFrame
    X_train: pd.DataFrame          # cechy po selekcji z etapu 1
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    groups_train: pd.Series        # numer fali
    groups_test: pd.Series
    columns: ColumnGroups
    duplicated: list = field(default_factory=list)
    too_sparse: list = field(default_factory=list)


def load_data(data_dir=DATA):
    """Przygotowanie bez dopasowywania czegokolwiek na walidacji lub teście."""
    train = pd.read_csv(Path(data_dir) / "meetings_train.csv")
    test = pd.read_csv(Path(data_dir) / "meetings_test.csv")
    if set(test.wave_woman) != set(TEST_WAVES) or set(train.wave_woman) & set(TEST_WAVES):
        raise ValueError("Podział fal inny niż w notatniku 3.")
    people = ["iid_woman", "iid_man"]
    if set(train[people].values.flat) & set(test[people].values.flat):
        raise ValueError("Wspólny uczestnik zbioru uczącego i testu.")
    for part in (train, test):
        if part.duplicated(people).any() or not part.wave_man.equals(part.wave_woman):
            raise ValueError("Powtórzona para lub sprzeczne numery fal.")
        if not part.outcome.isin([1, 2, 3, 4]).all():
            raise ValueError("Nieznana para decyzji.")
    y_train = (train["outcome"] == 1).astype(int)
    y_test = (test["outcome"] == 1).astype(int)

    X_train = prepare_features(train)
    X_test = prepare_features(test)
    duplicated = find_duplicated_columns(X_train)
    find_duplicated_columns(X_test)
    X_train, X_test = X_train.drop(columns=duplicated), X_test.drop(columns=duplicated)
    X_train, X_test = normalise_point_blocks(X_train), normalise_point_blocks(X_test)
    too_sparse = SPARSE_COLUMNS.copy()
    X_train, X_test = X_train.drop(columns=too_sparse), X_test.drop(columns=too_sparse)
    return Dataset(train, test, X_train, X_test, y_train, y_test, train["wave_woman"], test["wave_woman"],
                   ColumnGroups.from_frame(X_train), duplicated, too_sparse)


def development_data(data):
    """13 fal do eksperymentów; pola *_test w tym widoku zawierają wyłącznie holdout."""
    hold = data.groups_train.isin(HOLDOUT_WAVES)

    def parts(frame):
        return frame.loc[~hold].reset_index(drop=True), frame.loc[hold].reset_index(drop=True)

    return Dataset(*parts(data.train), *parts(data.X_train), *parts(data.y_train),
                   *parts(data.groups_train), data.columns, data.duplicated, data.too_sparse)


# ---------------------------------------------------------------- potok przetwarzania (etap 1)
def make_imputer(name, seed=SEED):
    if name == "średnia":
        return SimpleImputer(strategy="mean")
    if name == "mediana":
        return SimpleImputer(strategy="median")
    if name == "dominanta":
        return SimpleImputer(strategy="most_frequent")
    if name == "KNN (k=5)":
        # KNN liczy odległości, więc najpierw standaryzujemy cechy
        return Pipeline([("scale", StandardScaler()), ("impute", KNNImputer(n_neighbors=5))])
    if name == "MICE":
        # regresje łańcuchowe na cechach wystandaryzowanych; wartości ograniczone do +-5 odchyleń
        return Pipeline([("scale", StandardScaler()),
                         ("impute", IterativeImputer(estimator=BayesianRidge(), max_iter=10,
                                                     min_value=-5, max_value=5, random_state=seed))])
    raise ValueError(name)


def make_preprocess(columns, imputer_name="mediana"):
    numeric_steps = [("impute", make_imputer(imputer_name)), ("scale", StandardScaler())]
    skewed_steps = [("impute", make_imputer(imputer_name)), ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                    ("scale", StandardScaler())]
    if imputer_name in ("KNN (k=5)", "MICE"):  # te imputery standaryzują w środku, więc log1p przed nimi
        skewed_steps = [("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")), ("impute", make_imputer(imputer_name)),
                        ("scale", StandardScaler())]
    nominal_steps = [("impute", SimpleImputer(strategy="most_frequent")),
                     ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20,
                                              sparse_output=False))]
    parts = [("liczbowe", Pipeline(numeric_steps), columns.numeric),
             ("skosne", Pipeline(skewed_steps), columns.skewed),
             ("nominalne", Pipeline(nominal_steps), columns.nominal)]
    return ColumnTransformer([p for p in parts if p[2]])


def make_pipeline(imputer_name, model, columns, extra_steps=()):
    """Potok z etapu 1: przetwarzanie -> (opcjonalnie selekcja cech) -> model."""
    return Pipeline([("preprocess", make_preprocess(columns, imputer_name)), *extra_steps, ("model", model)])


def baseline_model(seed=SEED):
    return LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, random_state=seed)


# ---------------------------------------------------------------- metryki
def precision_at_k(y_true, score, fraction):
    """Udział matchy wśród `fraction` spotkań z najwyższym wynikiem modelu."""
    y_true = np.asarray(y_true)
    k = max(1, int(round(fraction * len(y_true))))
    top = np.argsort(-np.asarray(score), kind="stable")[:k]
    return y_true[top].mean()


def scores(y_true, probability, threshold=0.5):
    """Metryki z etapu 1 (próg 0,5)."""
    predicted = (probability >= threshold).astype(int)
    return {"ROC AUC": roc_auc_score(y_true, probability),
            "AP": average_precision_score(y_true, probability),
            "balanced acc": balanced_accuracy_score(y_true, predicted),
            "F1 (match)": f1_score(y_true, predicted, zero_division=0),
            "accuracy": accuracy_score(y_true, predicted)}


def scores_ext(y_true, probability, threshold=0.5):
    """Metryki etapu 2: jak w etapie 1 + precision@10% i @20%."""
    result = scores(y_true, probability, threshold)
    result["P@10%"] = precision_at_k(y_true, probability, 0.10)
    result["P@20%"] = precision_at_k(y_true, probability, 0.20)
    return result


METRICS = ["ROC AUC", "AP", "P@10%", "P@20%", "F1 (match)", "balanced acc", "accuracy"]


# ---------------------------------------------------------------- walidacja grupowa
def group_splits(X, y, groups, n_splits=5, repeats=2, seed=SEED):
    """W każdym powtórzeniu każda fala jest dokładnie raz w walidacji."""
    splits = []
    for repeat in range(repeats):
        splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + repeat)
        splits.extend(splitter.split(X, y, groups))
    return splits


def holdout_split(X, y, groups):
    """Indeksy ustalonych fal kontrolnych w pełnym train."""
    mask = np.isin(np.asarray(groups), HOLDOUT_WAVES)
    return np.flatnonzero(~mask), np.flatnonzero(mask), list(HOLDOUT_WAVES)


def predict_score(model, X):
    """Prawdopodobieństwo klasy match; dla głosowania większościowego – udział głosów."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)[:, 1]
        except AttributeError:
            pass
    return model.predict(X).astype(float)


def _fit_one(make_model, X, y, groups, fit_index, val_index, split_id):
    model = make_model()
    X_fit, y_fit = X.iloc[fit_index], y.iloc[fit_index]
    start = time.perf_counter()
    if getattr(model, "needs_groups", False):
        model.fit(X_fit, y_fit, groups=np.asarray(groups)[fit_index])
    else:
        model.fit(X_fit, y_fit)
    fit_time = time.perf_counter() - start
    val_score = predict_score(model, X.iloc[val_index])
    train_score = predict_score(model, X_fit)
    row = {"split": split_id, "czas [s]": fit_time,
           **scores_ext(y.iloc[val_index], val_score),
           "ROC AUC train": roc_auc_score(y_fit, train_score)}
    return row, val_index, val_score


def cross_validate(make_model, X, y, groups, splits, n_jobs=-1):
    """Uczy model w każdym podziale (równolegle). Zwraca tabelę metryk i przewidywania walidacyjne."""
    out = Parallel(n_jobs=n_jobs)(delayed(_fit_one)(make_model, X, y, groups, f, v, i)
                                  for i, (f, v) in enumerate(splits))
    table = pd.DataFrame([row for row, _, _ in out])
    predictions = [(val_index, score) for _, val_index, score in out]
    return table, predictions


def out_of_fold(predictions, n):
    """Składa przewidywania z rozłącznych foldów (GroupKFold) w jeden wektor długości n."""
    result = np.full(n, np.nan)
    for index, score in predictions:
        result[index] = score
    return result


def summarise(table, metrics=METRICS + ["ROC AUC train", "czas [s]"]):
    """Średnia i odchylenie standardowe w foldach."""
    stats = table[metrics].agg(["mean", "std"])
    return {f"{m} {s}": stats.loc[s, m] for m in metrics for s in ("mean", "std")}


# ---------------------------------------------------------------- śledzenie eksperymentów
def log_experiment(file_name, **row):
    """Dopisuje jedną próbę (konfiguracja + wyniki + czas) do out/eksperymenty/<plik>.csv."""
    EXPERIMENTS.mkdir(parents=True, exist_ok=True)
    path = EXPERIMENTS / file_name
    row = {"czas_zapisu": time.strftime("%Y-%m-%d %H:%M:%S"), **{
        k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list, tuple)) else v)
        for k, v in row.items()}}
    new_file = not path.exists()
    if not new_file:  # nowe kolumny -> przepisz plik z rozszerzonym nagłówkiem
        old = pd.read_csv(path)
        if set(row) - set(old.columns):
            pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(path, index=False)
            return
        fieldnames = list(old.columns)
    else:
        fieldnames = list(row)
    with open(path, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def reset_experiments(file_name):
    """Czyści plik eksperymentu przed ponownym przebiegiem notatnika (bez dublowania wierszy)."""
    path = EXPERIMENTS / file_name
    if path.exists():
        path.unlink()


# ---------------------------------------------------------------- makra LaTeX-a
def tex_number(value, digits=3):
    return f"{value:.{digits}f}".replace(".", "{,}").replace("-", "$-$")


def write_macros(path, macros, source):
    path = Path(path)
    with open(path, "w") as handle:
        handle.write(f"% Plik generowany automatycznie przez {source} – nie edytować ręcznie.\n")
        for key, value in macros.items():
            handle.write(f"\\newcommand{{\\{key}}}{{{value}}}\n")


# ---------------------------------------------------------------- modele etapu 2


def model_zoo(seed=SEED):
    """Modele porównywane w etapie 2: rozsądne ustawienia, bez strojenia."""
    return {
        "LR (baseline)": lambda: baseline_model(seed),
        "LR ElasticNet": lambda: LogisticRegression(C=0.1, l1_ratio=0.5, solver="saga", class_weight="balanced",
                                                    max_iter=5000, random_state=seed),
        "RF": lambda: RandomForestClassifier(n_estimators=150, min_samples_leaf=10, max_features="sqrt",
                                             class_weight="balanced_subsample", n_jobs=1, random_state=seed),
        "ExtraTrees": lambda: ExtraTreesClassifier(n_estimators=150, min_samples_leaf=10, max_features="sqrt",
                                                   class_weight="balanced_subsample", n_jobs=1, random_state=seed),
        "HGB": lambda: HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_depth=3,
                                                      min_samples_leaf=40, l2_regularization=1.0,
                                                      class_weight="balanced", random_state=seed),
        "SVM": lambda: RankingSVC(C=1.0, kernel="rbf", gamma="scale", class_weight="balanced",
                                  random_state=seed),
        "kNN": lambda: KNeighborsClassifier(n_neighbors=50),
        "MLP": lambda: MLPClassifier(hidden_layer_sizes=(32,), alpha=1.0, max_iter=500, early_stopping=False,
                                     random_state=seed),
        "Dummy": lambda: DummyClassifier(strategy="stratified", random_state=seed),
    }


MODEL_DESCRIPTION = {
    "LR (baseline)": "regresja logistyczna, $C=1$ (etap 1)",
    "LR ElasticNet": "regresja logistyczna L1+L2, $C=0{,}1$",
    "RF": "las losowy, 150 drzew, liść $\\geq 10$",
    "ExtraTrees": "ExtraTrees, 150 drzew, liść $\\geq 10$",
    "HGB": "gradient boosting (HGB), głęb. 3, 200 drzew",
    "SVM": "SVM z jądrem RBF, $C=1$",
    "kNN": "$k$ najbliższych sąsiadów, $k=50$",
    "MLP": "sieć MLP, 32 neurony",
    "Dummy": "losowy (częstość klas)",
}

MACRO_NAME = {"LR (baseline)": "Base", "LR ElasticNet": "Enet", "RF": "Rf", "ExtraTrees": "Et", "HGB": "Hgb",
              "SVM": "Svm", "kNN": "Knn", "MLP": "Mlp", "Dummy": "Rand"}


class RankingSVC(SVC):
    """Stała sigmoida zachowuje ranking SVM. Wynik nie jest kalibrowanym prawdopodobieństwem."""

    def predict_proba(self, X):
        from scipy.special import expit
        score = expit(self.decision_function(X))
        return np.column_stack((1 - score, score))


class GroupEnsemble(ClassifierMixin, BaseEstimator):
    """Zespół z wewnętrzną walidacją grupową (po falach).

    method="stacking": meta-model (regresja logistyczna) uczy się na przewidywaniach składników
        z wewnętrznych foldów GroupKFold, którym składnikom ufać.
    method="hard": głosowanie większościowe; każdy składnik głosuje "match", gdy jego wynik przekracza
        próg, przy którym w wewnętrznych foldach wskazywał tyle par, ile jest matchy. Wynik = udział głosów.
    """
    needs_groups = True

    def __init__(self, estimators, method="stacking", n_splits=5):
        self.estimators = estimators
        self.method = method
        self.n_splits = n_splits

    def _inner_predictions(self, X, y, groups):
        Z = np.zeros((len(X), len(self.estimators)))
        for fit_index, val_index in GroupKFold(n_splits=self.n_splits).split(X, y, groups):
            for j, (_, estimator) in enumerate(self.estimators):
                model = clone(estimator).fit(X.iloc[fit_index], y.iloc[fit_index])
                Z[val_index, j] = model.predict_proba(X.iloc[val_index])[:, 1]
        return Z

    def fit(self, X, y, groups):
        y = pd.Series(np.asarray(y), index=X.index)
        Z = self._inner_predictions(X, y, groups)
        if self.method == "stacking":
            self.meta_ = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(Z, y)
        else:
            self.thresholds_ = np.quantile(Z, 1 - y.mean(), axis=0)
        self.fitted_ = [clone(estimator).fit(X, y) for _, estimator in self.estimators]
        self.classes_ = np.array([0, 1])
        return self

    def component_scores(self, X):
        return np.column_stack([m.predict_proba(X)[:, 1] for m in self.fitted_])

    def predict_proba(self, X):
        Z = self.component_scores(X)
        if self.method == "stacking":
            return self.meta_.predict_proba(Z)
        share = (Z >= self.thresholds_).mean(axis=1)
        return np.column_stack([1 - share, share])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class CorrelationFilter(SelectorMixin, BaseEstimator):
    """Selekcja filtrem korelacji: k cech najsilniej skorelowanych z celem,
    z pominięciem cech skorelowanych (|r| > max_corr) z już wybranymi. Uczy się tylko na foldzie treningowym."""

    def __init__(self, k=20, max_corr=0.8):
        self.k = k
        self.max_corr = max_corr

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            Xc = (X - X.mean(0)) / X.std(0)
            target = np.nan_to_num(np.abs(Xc.T @ ((y - y.mean()) / y.std())) / len(y))
            between = np.nan_to_num(np.abs(np.corrcoef(X, rowvar=False)))
        chosen = []
        for j in np.argsort(-target, kind="stable"):
            if all(between[j, c] <= self.max_corr for c in chosen):
                chosen.append(j)
            if len(chosen) == self.k:
                break
        self.support_ = np.zeros(X.shape[1], dtype=bool)
        self.support_[chosen] = True
        self.n_features_in_ = X.shape[1]
        return self

    def _get_support_mask(self):
        return self.support_


def ensemble_zoo(columns, components, imputer="mediana", seed=SEED):
    """Zespoły z etapu 2 (te same w notatnikach 5 i 6)."""
    from sklearn.ensemble import VotingClassifier, BaggingClassifier
    zoo = model_zoo(seed)

    def pipe(model):
        return make_pipeline(imputer, model, columns)

    def parts():
        return [(name, pipe(zoo[name]())) for name in components]

    return {
        "głosowanie hard": lambda: GroupEnsemble(parts(), method="hard"),
        "głosowanie soft": lambda: VotingClassifier(parts(), voting="soft"),
        "stacking": lambda: GroupEnsemble(parts(), method="stacking"),
        "bagging LR ElasticNet": lambda: pipe(BaggingClassifier(zoo["LR ElasticNet"](), n_estimators=10,
                                                                max_samples=0.8, random_state=seed, n_jobs=1)),
        "bagging HGB": lambda: pipe(BaggingClassifier(zoo["HGB"](), n_estimators=10, max_samples=0.8,
                                                      random_state=seed, n_jobs=1)),
    }


def make_selector(method, k, seed=SEED):
    """Selekcja cech jako krok potoku (dopasowywana tylko na części uczącej)."""
    from sklearn.feature_selection import RFE, SelectFromModel
    if method == "korelacje":
        return CorrelationFilter(k=k, max_corr=0.8)
    if method == "RFE":
        return RFE(LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000), n_features_to_select=k,
                   step=0.1)
    if method == "ExtraTrees":
        return SelectFromModel(ExtraTreesClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                                                    n_jobs=1, random_state=seed), max_features=k, threshold=-np.inf)
    raise ValueError(method)


def short_features(X):
    """22 cechy pary. Nie zakładamy, że znamy już kolejność rozmów."""
    result = X[["int_corr_woman", "same_field", "age_diff"]].copy()
    result["absolute_age_diff"] = X.age_diff.abs()
    for person in ("woman", "man"):
        for name in ("round", "age", "date", "go_out", "exphappy", "attr3_1", "fun3_1", "attr1_1", "shar1_1"):
            column = f"{name}_{person}"
            result[column] = X[column]
    return result


def short_model():
    return Pipeline([
        ("profil", FunctionTransformer(short_features)),
        ("mediana", SimpleImputer(strategy="median")),
        ("skala", StandardScaler()),
        ("model", LogisticRegression(C=0.01, max_iter=2000)),
    ])


def cat_input(X):
    """CatBoost obsługuje NaN w liczbach. Brak kategorii oznaczamy osobnym napisem."""
    result = X.copy()
    for name in ColumnGroups.from_frame(X).nominal:
        result[name] = X[name].astype("string").fillna("brak").astype(str)
    return result


def cat_model(task_type="CPU"):
    from catboost import CatBoostClassifier
    categories = ["condtn_woman"]
    for person in ("woman", "man"):
        categories.extend(f"{base}_{person}" for base in ("race", "field_cd", "goal", "career_c"))
    model = CatBoostClassifier(iterations=120, depth=4, learning_rate=0.04, l2_leaf_reg=8,
                               cat_features=categories, random_seed=SEED, thread_count=1,
                               task_type=task_type, verbose=False, allow_writing_files=False)
    return Pipeline([("kategorie", FunctionTransformer(cat_input)), ("model", model)])
