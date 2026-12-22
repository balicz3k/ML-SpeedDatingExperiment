# ML-SpeedDatingExperiment

Projekt z przedmiotu *Zaawansowane metody uczenia maszynowego* (PK, DS1).
Cel: przewidzieć, czy spotkanie w eksperymencie speed dating zakończy się **matchem**
(obie osoby chcą się spotkać ponownie), na podstawie informacji dostępnych **przed** rozmową.

Raport etapów 1 i 2: [`raport/raport.pdf`](raport/raport.pdf).
Wersja z etapem 3: [`raport/raport_etapy_1_3.pdf`](raport/raport_etapy_1_3.pdf).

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
| `4_etap1_model.ipynb` | etap 1: 123 cechy, 5 metod imputacji, regresja bazowa na 10 podziałach, ziarna lasu, krzywa uczenia, wykres 4 zmiennych. Bez testu | `out/*.png`, `out/wyniki_etap1.json`, `raport/wyniki.tex`, `raport/tabela_walidacja.tex` |
| `5_etap2_modele.ipynb` | etap 2 na 13 falach: modele, w tym LR 22, precision@k, błędy, selekcja i zespoły | `out/e2_*.png`, `out/etap2_modele.json`, `raport/wyniki_etap2_modele.tex`, `raport/tab_*.tex` |
| `6_etap2_strojenie.ipynb` | strojenie lasu, wybór wariantu, kontrola na 3 falach i ocena na teście | `out/e2_*.png`, `out/etap2_strojenie.json`, `raport/wyniki_etap2_strojenie.tex`, `raport/tab_*.tex` |
| `7_etap3_niezbalansowanie.ipynb` | etap 3: wagi klas, ROS, RUS i SMOTENC | `out/e3_niezbalansowanie.png`, `out/eksperymenty/e3_*.csv` |
| `8_etap3_active_learning.ipynb` | etap 3: symulacja ograniczonej liczby etykiet | `out/e3_active_learning.png`, `out/eksperymenty/e3_active_learning*.csv` |
| `9_organizator.ipynb` | przydział jednej rundy i prognoza po trzech rozmowach | `out/e3_historia.png`, `out/eksperymenty/e3_przydzial.csv` |
| `demo_obrona.ipynb` | pokaz zapisanych wyników, bez treningu | – |

Kontrole wniosków etapu 2 (siła regularyzacji, zagnieżdżona CV, krzywa uczenia po całych falach, ziarna selektora) liczy moduł
`src/controls.py`, około 1 min. Zapisuje `out/eksperymenty/kontrola_*.csv`, `raport/wyniki_kontrole.tex`
i `raport/tab_regularyzacja.tex`:
```bash
python -m src.controls
```

Orientacyjny czas: notatnik 4 około 3 min, notatnik 5 około 8–11 min.
Notatnik 6 czyta zapisane strojenie z `out/przebiegi/etap2_v2/` i bez ponownego strojenia trwa poniżej minuty.
Pełne strojenie (`PRZELICZ = True` i nowy `katalog`) trwało około 6 min. GPU nie jest potrzebne.

Wspólny kod jest w pakiecie `src/`. [`src/speed_dating.py`](src/speed_dating.py) wczytuje dane
i przygotowuje cechy z etapu 1, składa potok przetwarzania, walidację grupową po falach, metryki
(w tym precision@k) oraz zapis śledzenia eksperymentów. Porównanie modeli jest w `src/comparison.py`,
wybór i test w `src/evaluation.py`, strojenie w `src/tuning.py`. Etap 3 korzysta z `src/imbalance.py`,
`src/active_learning.py` i `src/organizer.py`.

Testy:
```bash
python -m unittest discover -s tests -v
```
Część testów korzysta z danych, więc najpierw uruchom notatniki 1–3.

## Śledzenie eksperymentów

Każda próba (konfiguracja, wyniki w foldach – średnia i odchylenie, czas) jest dopisywana do pliku CSV
w `out/eksperymenty/`:

| Plik | Zawartość |
|---|---|
| `porownanie_modeli.csv` | porównanie modeli, w tym LR 22 i CatBoost, oraz powtórzenia ziaren |
| `selekcja_cech.csv` | metoda selekcji × liczba cech × model |
| `zespoly.csv` | zespoły i ich składniki |
| `grid.csv`, `optuna.csv`, `ga_rf.csv`, `ga.csv` | każda oceniona konfiguracja strojenia (GA: pokolenie, maska cech) |
| `strojenie_podsumowanie.csv` | dziewięciu finalistów: CV i holdout |
| `kontrola_regularyzacja.csv`, `kontrola_zagniezdzona.csv`, `kontrola_krzywa_fal.csv`, `kontrola_ziarna_selektora.csv` | kontrole wniosków etapu 2 |
| `test_koncowy.csv` | ocena ustalonych wariantów na teście |

Pozostałe pliki to tabele pomocnicze notatników 5 i 6.

Pełne dzienniki strojenia są też w `out/przebiegi/etap2_v2/`. Notatnik 6 czyta ten katalog i przy zapisie wyników kopiuje te same próby do `out/eksperymenty/`.
Ponowne uruchomienie notatnika czyści jego pliki i zapisuje je od nowa, więc z plików da się odtworzyć każdy wybór.

## Raport

Źródło w LaTeX (szablon prowadzącego): `raport/raport.tex`. Większość liczb w raporcie pochodzi z plików
generowanych przez notatniki (`raport/wyniki*.tex`, `raport/tab*.tex`, `raport/tabela_walidacja.tex`),
a wykresy z `out/`.

```bash
cd raport
latexmk -pdf raport.tex
pdflatex -jobname=raport_etapy_1_3 '\def\TrzeciEtap{}\input{raport.tex}'
bibtex raport_etapy_1_3
pdflatex -jobname=raport_etapy_1_3 '\def\TrzeciEtap{}\input{raport.tex}'
pdflatex -jobname=raport_etapy_1_3 '\def\TrzeciEtap{}\input{raport.tex}'
```

## Najważniejsze decyzje

- **Jednostka obserwacji:** spotkanie (para kobieta–mężczyzna), 4184 spotkania; match w ok. 16% z nich.
- **Bez przecieku celu:** usunięte oceny wystawione w trakcie rozmowy i ankiety z kolejnych tygodni.
- **Podział grupowy po falach:** ta sama osoba nie występuje w train i test; walidacja i holdout też są po falach.
- **Wszystkie uczone przekształcenia** (imputacja, skalowanie, one-hot, selekcja cech) dopasowywane tylko na części
  treningowej, wewnątrz `Pipeline`.
- **Metryka główna:** ROC AUC; pomocnicze: average precision, precision@10%, balanced accuracy, F1 klasy match.
- **Test** liczony na końcu notatnika 6, po zamrożeniu wyboru. Te fale były już oglądane we wcześniejszej wersji, więc to nie jest nowa niezależna próba.
- **Wybór:** najwyższe średnie ROC AUC w CV. Holdout może tylko cofnąć kandydata do lasu bez strojenia.
