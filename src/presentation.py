"""Wykresy i eksport tabel z notatnika 6. Ten moduł nie trenuje modeli."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve

from . import speed_dating as sd
from .evaluation import BASE, LABELS

BLUE, ORANGE, GREEN, GREY = "#156897", "#b64a14", "#18775d", "#556275"


def finish(fig, name):
    fig.savefig(sd.OUT / f"e2_{name}.png", dpi=160, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def search_plots(trials):
    fig, ax = plt.subplots(figsize=(8, 4.3), layout="constrained")
    for (method, label), color in zip(LABELS.items(), [GREY, BLUE, ORANGE, GREEN]):
        scores = trials[trials.metoda == method].pivot(index="nr", columns="ziarno", values="ROC AUC mean")
        best = scores.cummax()
        ax.step(best.index, best.median(axis=1), where="post", label=label, color=color, linewidth=2)
        ax.fill_between(best.index, best.min(axis=1), best.max(axis=1), step="post", color=color, alpha=0.1)
    ax.set(xlabel="Liczba ocen konfiguracji na przebieg", ylabel="Najlepsze średnie ROC AUC w CV",
           title="Ile daje kolejna próba? Mediana i zakres wyników między ziarnami")
    ax.legend(ncols=2, frameon=False)
    ax.grid(axis="y", alpha=0.25)
    finish(fig, "strojenie_budzet")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for (seed, run), color in zip(trials[trials.metoda == "ga"].groupby("ziarno"), [BLUE, ORANGE, GREEN]):
        # Liczymy najlepszego osobnika znanego do końca pokolenia (łącznie z elitami).
        best = run.loc[[run[run.pokolenie <= g]["ROC AUC mean"].idxmax() for g in run.pokolenie.unique()]]
        for ax, metric in zip(axes, ["ROC AUC mean", "n_cech"]):
            ax.plot(range(len(best)), best[metric], "o-", label=str(seed), color=color)
            ax.set_xlabel("Pokolenie")
            ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Średnie ROC AUC w CV")
    axes[1].set_ylabel("Liczba cech wejściowych")
    axes[0].legend(title="Ziarno", frameon=False)
    fig.suptitle("GA z maską: najlepszy dotąd osobnik")
    finish(fig, "ga_pokolenia")


def final_plots(predictions, winner, decisions, waves):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for name, color in zip(dict.fromkeys([BASE, "RF", winner]), [GREY, BLUE, ORANGE]):
        x, y, _ = roc_curve(predictions.match, predictions[name])
        axes[0].plot(x, y, label=name, color=color)
        budgets = np.arange(5, 101, 5)
        precision = [sd.precision_at_k(predictions.match, predictions[name], k / 100) for k in budgets]
        axes[1].plot(budgets, np.multiply(100, precision), label=name, color=color)
    axes[0].plot([0, 1], [0, 1], ":", color=GREY)
    axes[0].set(xlabel="Odsetek fałszywych alarmów", ylabel="Czułość", title="ROC na pięciu falach testowych")
    axes[0].legend(frameon=False, loc="lower right", fontsize=9)
    axes[1].axhline(100 * predictions.match.mean(), linestyle=":", color=GREY)
    axes[1].set(xlabel="Wskazane spotkania (%)", ylabel="Matche wśród wskazanych (%)",
                title="Wspólny ranking wszystkich par")
    for ax in axes:
        ax.grid(alpha=0.2)
    finish(fig, "test_koncowy")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), layout="constrained")
    for ax, (_, r) in zip(axes, decisions[decisions.model == winner].iloc[:2].iterrows()):
        counts = np.array([[r.TN, r.FP], [r.FN, r.TP]], dtype=int)
        ConfusionMatrixDisplay(counts, display_labels=["Nie", "Tak"]).plot(
            ax=ax, colorbar=False, values_format="d", cmap="Blues")
        ax.set(xlabel="Decyzja modelu", ylabel="Rzeczywisty match",
               title=f"{r.reguła} · {r.wskazania} wskazań · F1 = {r.F1:.3f}")
    fig.suptitle(f"Te same pary, inne decyzje: {winner}")
    finish(fig, "macierze")

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    part = waves[waves.model == winner]
    x = np.arange(len(part))
    for offset, key, color, label in [(-0.19, "globalnie", BLUE, "10% wszystkich par"),
                                      (0.19, "lokalnie", ORANGE, "10% w każdym wydarzeniu")]:
        bars = ax.bar(x + offset, part[key], width=0.36, color=color, label=label)
        ax.bar_label(bars, padding=3)
    ax.set_xticks(x, [f"Fala {row.fala}\npary: {row.pary}" for row in part.itertuples()])
    ax.set(ylabel="Liczba propozycji", title=f"Podział miejsc między wydarzenia: {winner}")
    ax.margins(y=0.2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=2, frameon=False)
    finish(fig, "miejsca")


def latex_table(filename, caption, header, rows):
    align = "l" + "r" * (len(header) - 1)
    lines = [r"\begin{table*}[t]", r"\centering\small", r"\caption{" + caption + "}",
             r"\label{" + filename.replace("_", ":", 1) + "}",
             r"\begin{tabular}{@{}" + align + "@{}}", r"\toprule", " & ".join(header) + r"\\", r"\midrule"]
    for row in rows:
        lines.append(" & ".join(row) + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    Path(f"raport/{filename}.tex").write_text("\n".join(lines) + "\n")


def write_report(comparison, benchmark, test, winner, candidate, limits, decisions, waves, trials, leave, directory):
    """Wszystkie wartości liczbowe pochodzą z tego samego uruchomienia."""
    number = sd.tex_number
    rows = []
    for name, r in benchmark.iterrows():
        rows.append([name, number(r["CV AUC"]) + r" $\pm$ " + number(r["CV std"]),
                     number(r["CV AP"]), number(r["CV P@10%"]), number(r["holdout AUC"]),
                     number(r["holdout P@10%"])])
    latex_table("tab_strojenie", r"Porównanie finalistów. CV: 13 fal, kontrola: 3 fale. P10 oznacza precision@10\%.",
                ["Wariant", "AUC w CV", "AP w CV", "P10 w CV", "AUC kontrola", "P10 kontrola"], rows)
    rows = []
    for name, r in test.iterrows():
        label = r"\textbf{" + name + "}" if name == winner else name
        metrics = ["ROC AUC train", "ROC AUC", "AP", "P@10%", "P@20%", "F1 (match)", "balanced acc"]
        rows.append([label] + [number(r[key]) for key in metrics])
    latex_table("tab_test", "Wyniki na teście. Pogrubienie oznacza wybór sprzed testu. "
                "Ostatnie dwie kolumny dotyczą progu 0,5.",
                ["Wariant", "AUC train", "AUC test", "AP", r"P@10\%", r"P@20\%", "F1", "Bal. acc."], rows)
    rules = decisions[decisions.model == winner].reset_index(drop=True)
    points = waves[waves.model == winner]
    n = int(points.pary.sum())
    matches = int(points.matche.sum())
    macro = {
        "FinalVariant": winner, "Candidate": candidate, "SingleBest": comparison["best_model"],
        "TeamBest": comparison["best_ensemble"], "FinalThreshold": number(benchmark.loc[winner, "próg F1"]),
        "WinnerCv": number(benchmark.loc[candidate, "CV AUC"]),
        "WinnerHold": number(benchmark.loc[candidate, "holdout AUC"]),
        "DefaultHold": number(benchmark.loc["RF", "holdout AUC"]),
        "TestFinalAuc": number(test.loc[winner, "ROC AUC"]), "TestBaseAuc": number(test.loc[BASE, "ROC AUC"]),
        "TestDefaultAuc": number(test.loc["RF", "ROC AUC"]), "TestFinalAp": number(test.loc[winner, "AP"]),
        "TestFinalPtop": number(test.loc[winner, "P@10%"]), "TestFinalTrain": number(test.loc[winner, "ROC AUC train"]),
        "TestPairs": n, "TestMatches": matches, "NoAccuracy": number(1 - matches / n),
        "LowAuc": number(limits["AUC"][0]), "HighAuc": number(limits["AUC"][1]),
        "DiffLow": number(limits["różnica"][0]), "DiffHigh": number(limits["różnica"][1]),
        "TestGlobal": int(rules.TP[2]), "GlobalCount": int(rules.wskazania[2]),
        "GlobalPeople": int(rules.osoby[2]), "TestLocal": int(rules.TP[3]),
        "LocalCount": int(rules.wskazania[3]), "LocalPeople": int(rules.osoby[3]),
        "LocalBase": int(decisions[decisions.model == BASE].iloc[3].TP),
        "BaseHits": int(decisions[decisions.model == BASE].iloc[2].TP),
        "Expected": number(rules.wskazania[2] * matches / n, 1),
        "HalfCount": int(rules.wskazania[0]), "HalfHits": int(rules.TP[0]),
        "HalfF": number(rules.F1[0]), "CvCount": int(rules.wskazania[1]),
        "CvHits": int(rules.TP[1]), "CvF": number(rules.F1[1]),
        "MeanWave": number(points.AUC.mean()),
        "LeaveAuc": number(leave.loc[leave.model == winner, "ROC AUC"].mean()),
    }
    for method, prefix in [("grid", "Grid"), ("optuna", "Optuna"), ("ga_rf", "Pure"), ("ga", "Mask")]:
        runs = trials[trials.metoda == method].groupby("ziarno")
        macro[prefix + "Median"] = number(runs["ROC AUC mean"].max().median())
        macro[prefix + "Seconds"] = number(runs["czas przebiegu [s]"].first().sum(), 1)
    masks = trials[trials.metoda == "ga"]
    leaders = masks.loc[masks.groupby("ziarno")["ROC AUC mean"].idxmax()]
    macro["CommonGenes"] = sum(all(v == "1" for v in bits) for bits in zip(*leaders.maska))
    macro["BestGenes"] = int(masks.loc[masks["ROC AUC mean"].idxmax()].n_cech)
    sd.write_macros("raport/wyniki_etap2_strojenie.tex", macro, "6_etap2_strojenie.ipynb")
    report = {"final_variant": winner, "candidate": candidate, "bootstrap": limits,
              "tuning": benchmark.reset_index().to_dict("records"), "test": test.reset_index().to_dict("records"),
              "run": str(Path(directory).resolve().relative_to(sd.ROOT))}
    (sd.OUT / "etap2_strojenie.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
