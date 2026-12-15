# ZMUM – etap 2: wymagania prowadzącego i gdzie są spełnione

Źródło: posty Michała Gandora w zespole Teams „Zaawansowane Metody Uczenia Maszynowego 26/27 zima stac”,
kanał General, z 19.11.2026 i 03.12.2026. **Termin etapu 2: 22.12.2026.** Pytania o implementację
prowadzący prosi kierować na prywatny czat w Teams. W Delcie nie ma osobnego zadania na etap 2: jedyne
zadanie w kursie, „Wstępne przetwarzanie danych”, jest oddane. Formę oddania trzeba więc potwierdzić
z prowadzącym.

Stan na 15.12.2026 (repozytorium na GitHubie, commit `122f651` z 09.12): **wszystkie punkty są zrobione**.
Poniżej każdy punkt ma przypisane miejsce w repozytorium, a na końcu jest lista drobnych poprawek.

## Wymagania z 19.11 (podsumowanie tematów)

| # | Wymaganie (sens) | Gdzie | Stan |
|---|---|---|---|
| 1 | Inny model lepszy od baseline'u; eksperyment lepszy niż sam % wyniku, np. top 10% najpewniejszych predykcji | nb 5 §1–2, `porownanie_modeli.csv`, `e2_precision_at_k.png` | ✔ |
| 2 | Czy modele popełniają te same błędy | nb 5 §3, `e2_zgodnosc_bledow.png` | ✔ |
| 3 | Różne metryki, std w foldach, wyniki na train i test | nb 5 §1 (ROC AUC, AP, P@10/20%, F1, bal. acc; mean+std; ROC AUC train), `test_koncowy.csv` | ✔ |
| 4 | Czy błędy są takie same w różnych grupach danych (np. starsi) | nb 5 §4, `e2_bledy_w_grupach.png`, `raport/tab_grupy.tex` | ✔ |
| 5 | Selekcja cech (korelacje, RFE, ExtraTrees itd.): ile i które cechy utrzymują/poprawiają/pogarszają wynik | nb 5 §5, `selekcja_cech.csv`, `e2_selekcja_krzywa.png`, `e2_waznosc_permutacyjna.png` | ✔ |
| 6 | Modele zespołowe | nb 5 §6 | ✔ |

## Wymagania z 03.12 (dodatkowo do etapu 2)

| # | Wymaganie (sens) | Gdzie | Stan |
|---|---|---|---|
| 7 | Zespoły: soft/hard voting, stacking, bagging; czy to ma sens na tle wyników | nb 5 §6, `zespoly.csv`, `raport/tab_zespoly.tex` | ✔ |
| 8 | Porównanie z najlepszym pojedynczym modelem i wyniki składników | nb 5 §6, raport `etap2_sekcje.tex` (sekcja „Zespoły modeli”) | ✔ |
| 9 | Gdzie zespół pomógł / zaszkodził: przykład błędu, grupa obserwacji lub różnica czasu | nb 5 §6 „Przykład: kiedy zespół pomógł…”, kolumny czasu w `zespoly.csv` | ✔ |
| 10 | Strojenie: grid search (na 4.0) / Optuna, Ray Tune (4.5) / **genetyka (5.0)** | nb 6 §2–4, `grid.csv`, `optuna.csv`, `ga.csv` | ✔ wszystkie trzy |
| 11 | Optymalizacja cech, np. chromosom binarny 1/0 | nb 6 §4 (GA: hiperparametry + maska cech; kolumna `maska` w `ga.csv`) | ✔ |
| 12 | Zapisane parametry i zakresy, metryka wyboru, budżet (liczba prób / limit czasu) | nb 6 §1, raport „Strojenie hiperparametrów → Protokół” | ✔ |
| 13 | Porównanie przed i po strojeniu | `strojenie_podsumowanie.csv` (wiersz „przed strojeniem”), raport „Przed i po strojeniu” | ✔ |
| 14 | Parametry wybierane wewnątrz train, wybrany wariant sprawdzony na odłożonej walidacji | nb 6: holdout z 3 fal + CV na części strojenia; test raz na końcu | ✔ |
| 15 | Porządne śledzenie eksperymentów (W&B, CSV albo NoSQL), możliwe odtworzenie wyboru | `out/eksperymenty/*.csv` (opis w README) | ✔ |
| 16 | Uzupełniony raport | `raport/raport.pdf` (etap 1 + 2 w jednym dokumencie) | ✔ |

## Do zrobienia przez agenta (drobne)

1. **Wykresy bez outputu w notatnikach.** Komórki z wykresami nie mają zapisanych outputów: nb 5 komórki 5, 10, 23 i nb 6 komórka 13 (pliki
   PNG w `out/` są, ale w otwartym notatniku przy obronie wykresu nie widać). Najprościej
   przeliczyć oba notatniki w całości (`jupyter nbconvert --execute --inplace`, nb 5 ok. 20 min,
   nb 6 ok. 60 min na CPU). **Uwaga:** przeliczenie nadpisuje CSV i może minimalnie zmienić liczby, więc
   potem trzeba przebudować raport (`cd raport && latexmk -pdf raport.tex`) i sprawdzić, że liczby
   w PDF zgadzają się z nowymi plikami. Wariant bezpieczniejszy, bez ruszania wyników: wykonać tylko te
   4 komórki wykresów, czyli uruchomić notatnik do nich bez zapisu CSV. Wybrać pierwszy wariant, jeśli
   czas pozwala.
2. **Paczka do oddania** (`raport/do_oddania/`, w `.gitignore`) – zbudować od nowa po ewentualnym
   przeliczeniu: PDF raportu + zip z `git archive HEAD`.
3. Commity małe, polskie, bez `Co-authored-by` i bez wzmianek o AI; wypchnąć na `origin/main`.

Nic więcej merytorycznie nie brakuje. Materiał do obrony jest w `docs/NAUKA.md` (w tym 20 pytań).
