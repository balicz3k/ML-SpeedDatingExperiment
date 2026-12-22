# ZMUM – etap 2: wymagania prowadzącego i gdzie są spełnione

Źródło: posty Michała Gandora w zespole Teams „Zaawansowane Metody Uczenia Maszynowego 26/27 zima stac”,
kanał General, z 19.11.2026 i 03.12.2026. **Termin etapu 2: 22.12.2026.** Pytania o implementację
prowadzący prosi kierować na prywatny czat w Teams. W Delcie nie ma osobnego zadania na etap 2: jedyne
zadanie w kursie, „Wstępne przetwarzanie danych”, jest oddane. Formę oddania trzeba więc potwierdzić
z prowadzącym.

Stan na 22.12.2026: **wszystkie punkty są zrobione**.
Poniżej każdy punkt ma przypisane miejsce w repozytorium. Liczby w raporcie pochodzą z przebiegu z 22.12.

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
| 10 | Strojenie: grid search (na 4.0) / Optuna, Ray Tune (4.5) / **genetyka (5.0)** | nb 6 §2–4, `out/przebiegi/etap2_v2/` oraz kopie w `out/eksperymenty/` | ✔ wszystkie trzy |
| 11 | Optymalizacja cech, np. chromosom binarny 1/0 | nb 6 §4 (GA: hiperparametry + maska cech; kolumna `maska` w `ga.csv`) | ✔ |
| 12 | Zapisane parametry i zakresy, metryka wyboru, budżet (liczba prób / limit czasu) | nb 6 §1, raport „Strojenie hiperparametrów → Protokół” | ✔ |
| 13 | Porównanie przed i po strojeniu | `strojenie_podsumowanie.csv` (wiersz „przed strojeniem”), raport „Przed i po strojeniu” | ✔ |
| 14 | Parametry wybierane wewnątrz train, wybrany wariant sprawdzony na odłożonej walidacji | nb 6: holdout z 3 fal + CV na części strojenia; test raz na końcu | ✔ |
| 15 | Porządne śledzenie eksperymentów (W&B, CSV albo NoSQL), możliwe odtworzenie wyboru | `out/eksperymenty/*.csv` (opis w README) | ✔ |
| 16 | Uzupełniony raport | `raport/raport.pdf` (etap 1 + 2 w jednym dokumencie) | ✔ |

Notatniki 5 i 6 mają zapisane outputy z przebiegu 22.12.2026. Materiał do obrony jest w `docs/NAUKA.md`.
Paczka lokalna leży w `raport/do_oddania/` i nie jest częścią repozytorium.
