# ML-SpeedDatingExperiment

Projekt z przedmiotu *Zaawansowane metody uczenia maszynowego* (PK, DS1).
Cel: przewidzieć, czy spotkanie w eksperymencie speed dating zakończy się **matchem**
(obie osoby chcą się spotkać ponownie), na podstawie informacji dostępnych **przed** rozmową.

Raport (etap 1 + etap 2, jeden dokument): [`raport/raport.pdf`](raport/raport.pdf).

## Dane

Dane nie są przechowywane w repozytorium. Pochodzą z Kaggle:
[Speed Dating Experiment](https://www.kaggle.com/datasets/annavictoria/speed-dating-experiment)
(Fisman i in., 2006).

Pobranie:
- automatycznie – notatnik 1 pobiera zbiór przez `kagglehub`, albo
- ręcznie – pobierz archiwum ze strony Kaggle i rozpakuj `Speed Dating Data.csv` do katalogu `data/`.

## Uruchomienie

Środowisko: Python 3.12+ (testowane na 3.14), biblioteki z `requirements.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Notatniki uruchamiaj po kolei (każdy korzysta z plików poprzedniego):

| Notatnik | Co robi | Wynik |
|---|---|---|
| `1_speed_dating_experiment-primary_analysis.ipynb` | pobranie danych, pierwszy przegląd: rozmiar, braki, błędne wartości, warianty zapisu tekstu | – |
| `2_preparing_data.ipynb` | połączenie wierszy kobiety i mężczyzny w jedno spotkanie, cel `outcome`, usunięcie cech zapisanych po decyzji, poprawki tekstu i liczb | `data/meetings.csv` |
| `3_data_analysis.ipynb` | EDA: braki, błędy, typy kolumn, wartości odstające, rozkłady, korelacje; **podział grupowy train/test po falach** | `data/meetings_train.csv`, `data/meetings_test.csv`, `data/test_waves.txt` |
| `4_etap1_model.ipynb` | etap 1: selekcja cech, korekta skal, 5 metod imputacji, potok przetwarzania, model bazowy na 10 ziarnach, wpływ rozmiaru zbioru treningowego, wykres 4 zmiennych, ocena na teście | `out/*.png`, `out/wyniki_etap1.json`, `raport/wyniki.tex`, `raport/tabela_walidacja.tex` |
| `5_etap2_modele.ipynb` | etap 2: 9 modeli w tym samym potoku, precision@k (top 10%), zgodność błędów modeli, błędy w grupach, selekcja cech (korelacje, RFE, ExtraTrees, ważność permutacyjna), zespoły (głosowanie, stacking, bagging) | `out/e2_*.png`, `out/etap2_modele.json`, `raport/wyniki_etap2_modele.tex`, `raport/tab_*.tex` |
| `6_etap2_strojenie.ipynb` | etap 2: holdout z 3 fal, grid search, Optuna, algorytm genetyczny (hiperparametry + maska cech), wybór wariantu, jednorazowa ocena na teście | `out/e2_*.png`, `out/etap2_strojenie.json`, `raport/wyniki_etap2_strojenie.tex`, `raport/tab_*.tex` |

Czas na 16-wątkowym CPU: notatnik 4 – ok. 2 min, 5 – ok. 20 min, 6 – ok. 60 min
(obliczenia są równoległe po foldach, GPU nie jest potrzebne).

Wspólny kod notatników 4–6 jest w module [`src/speed_dating.py`](src/speed_dating.py): wczytanie danych
i przygotowanie cech z etapu 1, potok przetwarzania, walidacja grupowa po falach, metryki (w tym precision@k),
modele i zespoły etapu 2 oraz zapis śledzenia eksperymentów.

## Śledzenie eksperymentów

Każda próba (konfiguracja, wyniki w foldach – średnia i odchylenie, czas) jest dopisywana do pliku CSV
w `out/eksperymenty/`:

| Plik | Zawartość |
|---|---|
| `porownanie_modeli.csv` | porównanie 9 modeli + powtórzenia na 5 ziarnach |
| `selekcja_cech.csv` | metoda selekcji × liczba cech × model |
| `zespoly.csv` | zespoły i ich składniki |
| `grid.csv`, `optuna.csv`, `ga.csv` | każda oceniona konfiguracja strojenia (GA: pokolenie, maska cech) |
| `strojenie_podsumowanie.csv` | zwycięzcy metod strojenia: CV i holdout |
| `test_koncowy.csv` | jednorazowa ocena zamrożonych wariantów na teście |

Ponowne uruchomienie notatnika czyści jego pliki i zapisuje je od nowa, więc z plików da się odtworzyć każdy wybór.

## Raport

Źródło w LaTeX (szablon prowadzącego): `raport/raport.tex`. Wszystkie liczby w raporcie pochodzą z plików
generowanych przez notatniki (`raport/wyniki*.tex`, `raport/tab*.tex`, `raport/tabela_walidacja.tex`),
a wykresy z `out/`.

```bash
cd raport
latexmk -pdf raport.tex
```

## Najważniejsze decyzje

- **Jednostka obserwacji:** spotkanie (para kobieta–mężczyzna), 4184 spotkania; match w ok. 16% z nich.
- **Bez przecieku celu:** usunięte oceny wystawione w trakcie rozmowy i ankiety z kolejnych tygodni.
- **Podział grupowy po falach:** ta sama osoba nie występuje w train i test; walidacja i holdout też są po falach.
- **Wszystkie uczone przekształcenia** (imputacja, skalowanie, one-hot, selekcja cech) dopasowywane tylko na części
  treningowej, wewnątrz `Pipeline`.
- **Metryka główna:** ROC AUC; pomocnicze: average precision, precision@10%, balanced accuracy, F1 klasy match.
- **Test** użyty raz, na końcu notatnika 6, dla wariantów zamrożonych wcześniej.
