# Nauka do obrony – ZMUM, Speed Dating (etap 1 + etap 2)

Każdy temat: **schemat** → **pojęcia (czym jest / co robi)** → **moje liczby** → **gdzie to jest**.
Wykresy są w `out/`, liczby w `raport/wyniki*.tex`, `raport/tab_*.tex` i `out/eksperymenty/*.csv`.
Liczby poniżej są przepisane z tych plików (stan na 09.12.2026) – w razie wątpliwości wierz plikom.

---

## 1. Problem i dane

```
 ankieta przy zapisie (K)        ankieta przy zapisie (M)
            \                          /
             \---> 4-minutowa rozmowa <---/
                         |
          K: "tak"/"nie"    M: "tak"/"nie"
                         |
             match = oboje powiedzieli "tak"
```

* **Jednostka** = jedno spotkanie (para K–M). Surowe dane: 8378 wierszy = decyzje pojedynczych osób.
  Łączę wiersz kobiety i mężczyzny → **4184 spotkania**, match w ok. **16–17%**.
* **Cel** `match` (0/1). **Cechy** tylko sprzed rozmowy: wiek, rasa, kierunek studiów, kariera, zainteresowania (1–10),
  preferencje (rozdanie 100 pkt: atrakcyjność, szczerość, inteligencja, zabawa, ambicja, wspólne zainteresowania),
  samoocena, cel przyjścia (`goal`), jak często randkuje (`date`) i wychodzi (`go_out`).
* **Czego nie biorę:** ocen partnera wystawionych w trakcie/po rozmowie → to byłby **przeciek celu**
  (informacja, której przed rozmową nie ma; model „wiedziałby wynik”).
* Klasy niezbalansowane → **accuracy myli**: model „zawsze nie” ma na teście accuracy 0,843 i jest bezużyteczny.

---

## 2. Podział po falach i przeciek

```
 21 fal (wydarzeń); w fali każdy rozmawia z każdym z drugiej płci
 ┌──────────────── train: 16 fal, 3296 spotkań ────────────────┐ ┌─ test: 5 fal, 888 ─┐
 │ 3 4 5 6 7 8 10 11 12 13 14 15 17 19 20 21                     │ │ 1 2 9 16 18         │
 └──────────────────────────────────────────────────────────────┘ └─────────────────────┘
        │ etap 2 (notatnik 6): holdout = fale 4, 14, 15 (1026 spotkań)
        ▼
  część strojenia = 13 fal (2270) ──► 10 podziałów: 80% fal uczy, 20% fal waliduje (CV)
```

* **GroupShuffleSplit / GroupKFold** – dzielą całe grupy (fale), nie wiersze. Każda osoba ma 10–22 rozmowy w jednej fali.
  Przy losowym podziale wierszy ta sama osoba byłaby w treningu i teście → model „zna” ludzi → zawyżony wynik.
* **Przeciek (leakage)** = informacja z walidacji/testu wpływa na uczenie. Moje zabezpieczenia: podział po falach,
  wszystko, co się uczy (imputacja, skalowanie, one-hot, selekcja cech), siedzi w `Pipeline` i jest dopasowane tylko
  na części uczącej każdego podziału, test użyty **raz**.
* **Holdout** = 3 fale wyjęte z train, których strojenie nie widzi. Sprawdza, czy strojenie nie „przeuczyło się na foldach”.

---

## 3. Potok etapu 1 (`src/speed_dating.py`)

```
 kolumny surowe
   │ bez uczenia: usuń id, tekst, kolumny stałe, 19 duplikatów, kolumny > 60% braków
   │              dodaj age_diff, same_field; bloki punktowe → udziały (fale 6–9 miały skalę 1–10)
   ▼ 123 cechy
 ColumnTransformer ─┬─ liczbowe (111): mediana → StandardScaler
                    ├─ skośne (4: income, tuition, mn_sat): mediana → log1p → StandardScaler
                    └─ nominalne (8: race, goal, field_cd, career_c, condtn): dominanta → one-hot (rzadkie <20 → „inne”)
   ▼ 190 kolumn
 [opcjonalnie: selekcja cech] → model
```

* **Imputacja** – wstawianie wartości w miejsce braków. Proste: średnia/mediana/dominanta; zaawansowane: KNN (wartość od 5 podobnych osób),
  MICE (każda kolumna przewidywana regresją z pozostałych). Etap 1: wyniki w granicach rozrzutu → **mediana** (najprostsza).
* **log1p** – ściska długi ogon dochodów. **StandardScaler** – średnia 0, odchylenie 1 (ważne dla LR, SVM, kNN).
* **One-hot** – kategoria → kolumny 0/1.
* Etap 1 wynik: baseline LR walidacja **0,588 ± 0,045**, test **0,571** (losowy 0,482).
* Moduł `src/speed_dating.py` – ten sam kod w notatnikach 4–6; po przeniesieniu notatnik 4 daje identyczne liczby.

---

## 4. Modele i dlaczego (wykres `out/e2_porownanie_modeli.png`, tabela `raport/tab_modele.tex`)

| Model | Czym jest / co robi | ROC AUC (10 podziałów) | AUC na uczących |
|---|---|---|---|
| RF – las losowy | 500 drzew, każde na losowej próbce wierszy i cech; głosują | **0,611 ± 0,042** | 0,988 |
| LR ElasticNet | regresja z karą L1 (zeruje zbędne wagi) + L2 (zmniejsza wagi) | 0,610 ± 0,035 | 0,777 |
| ExtraTrees | jak las, ale progi podziałów losowe | 0,598 ± 0,041 | 0,988 |
| SVM (RBF) | granica z największym marginesem; jądro RBF = granica krzywa | 0,595 ± 0,037 | 0,981 |
| HGB | gradient boosting: każde kolejne drzewo poprawia błędy poprzednich | 0,591 ± 0,041 | 0,931 |
| LR (baseline) | regresja logistyczna C=1 z etapu 1 | 0,588 ± 0,045 | 0,803 |
| kNN | patrzy na 50 najbliższych spotkań | 0,577 ± 0,038 | 0,741 |
| MLP | mała sieć neuronowa (32 neurony) | 0,569 ± 0,049 | 0,760 |
| Dummy | losuje z częstością klas | 0,491 ± 0,018 | – |

* **Najlepszy = RF** (reguła: najwyższy średni ROC AUC). W tych samych podziałach +0,023 nad baseline, lepszy w 7/10 podziałów.
* **Przeuczenie:** las ~0,99 na uczących vs ~0,61 na walidacji. Dlatego później stroję go w stronę „bardziej losowych” drzew.
* **F1 przy progu 0,5** lasu ≈ 0,02 – nie dlatego, że model zły, tylko jego prawdopodobieństwa rzadko przekraczają 0,5 → porównuję ranking.
* **Ziarna:** las na 5 ziarnach – odchylenie średniego AUC ok. 0,002; największe (MLP) 0,014 ≪ rozrzut między podziałami (~0,04).

---

## 5. Metryki (wykres `out/e2_precision_at_k.png`)

```
 model daje każdemu spotkaniu wynik → sortuję malejąco
 ┌──────── top 10% ────────┐
 │ ● ○ ● ○ ○ ● ○ ○ ● ○ ...  │   precision@10% = liczba ● / liczba spotkań w top 10%
 └─────────────────────────┘   (● = prawdziwy match)

 ROC AUC = P( losowy match dostał wyższy wynik niż losowy brak matcha )   0,5 = losowo, 1 = ideał
```

* **ROC AUC** – jakość całego rankingu, niezależna od progu → **miara główna**.
* **AP (average precision)** – pole pod krzywą precyzja–czułość; czuła na rzadką klasę; losowo ≈ udział matchy (0,17).
* **precision@k** – „ilu z zaproszonych k% par to matche”. To pytanie organizatora.
  Top 10%: **SVM 0,299**, ElasticNet 0,292, baseline 0,267, las 0,258 (losowo 0,167).
  → najlepszy w średniej (las) **nie** jest najlepszy na samej górze rankingu.
* **F1 / balanced accuracy** – jakość decyzji przy progu; zależą od kalibracji.
* **std w foldach** – rozrzut między 10 podziałami; jeśli różnica modeli < std, nie mogę powiedzieć, że jeden jest pewnie lepszy.

---

## 6. Zgodność błędów i błędy w grupach

Wykresy `out/e2_zgodnosc_bledow.png`, `out/e2_bledy_w_grupach.png`, tabela `raport/tab_grupy.tex`.

```
                  model B dobrze   model B źle
 model A dobrze        n11              n10
 model A źle           n01              n00

 Q = (n11·n00 − n01·n10) / (n11·n00 + n01·n10)     1 = mylą się zawsze razem, 0 = niezależnie
```

* **Przewidywania spoza foldu (OOF)** – każde spotkanie przewiduje model, który go nie widział (GroupKFold, 8 foldów po 2 fale).
* Każdy model wskazuje tyle par, ile jest matchy (16,7%) → porównuję błędy, a nie kalibrację.
* Moje liczby: średnia **Q = 0,81**, korelacja Spearmana wyników **0,47**, kappa **0,29**; na **7,0%** spotkań mylą się wszystkie modele.
  Najbardziej podobne: LR baseline ↔ ElasticNet (Spearman 0,87), RF ↔ ExtraTrees i RF ↔ HGB (0,74).
* Wniosek: modele mylą się na tych samych parach → **zespół ma mało do zyskania**.
* **Grupy:** wiek K/M, rasa, ta sama rasa, `goal`, różnica wieku, fala.
  - Największe różnice **między falami**: AUC lasu od **0,431 do 0,723**, 2 z 15 fal poniżej 0,5.
  - Pary **tej samej rasy** trudniejsze (baseline 0,512, las 0,566) niż różnej rasy (0,615 / 0,601).
  - Małe grupy (np. `goal` = poważny związek, ~100 spotkań) → wyniki bardzo niepewne.

---

## 7. Selekcja cech (wykresy `out/e2_selekcja_krzywa.png`, `out/e2_waznosc_permutacyjna.png`)

```
 Pipeline: przetwarzanie → [SELEKCJA k cech] → model      ← selekcja w środku foldu = bez przecieku
 filtr korelacji: sortuj |r(cecha, match)|, pomijaj cechy z |r| > 0,8 do już wybranych, weź k
 RFE:             ucz LR → wyrzuć 10% cech o najmniejszych wagach → powtarzaj aż zostanie k
 ExtraTrees:      ważność cech z lasu ExtraTrees → weź k najlepszych
 permutacyjna:    przemieszaj jedną cechę na walidacji → o ile spadł ROC AUC (tylko do wyjaśnienia)
```

* **Regresja zyskuje dużo:** filtr korelacji, k = 45 → **0,627 ± 0,055** (wszystkie 190 cech: 0,588).
* **Las nie zyskuje:** najlepiej przy wszystkich 190 cechach (0,611) – sam wybiera cechy przy podziałach.
* 26 cech wybieranych w ≥ 8/10 podziałów: m.in. `pf_o_sha` (ile partner daje punktów wspólnym zainteresowaniom),
  `shar1_1`, `concerts`, `date`, `go_out`, `tv`, `movies`, `same_field`, `tuition`, kierunek i kariera.
* Ważność permutacyjna: najważniejsza `pf_o_sha_woman` (spadek ~0,016), reszta tysięczne części → żadna cecha sama nie rozstrzyga.
* Pułapka: k = 45 wybrałem na podziałach całego train; na części strojenia (inne podziały) ta wersja ma już tylko 0,544 → część zysku była dopasowaniem.

---

## 8. Zespoły (wykres `out/e2_zespoly.png`, tabela `raport/tab_zespoly.tex`)

```
 składniki: LR ElasticNet, RF, HGB, SVM
 hard:     [LR] tak  [RF] nie  [HGB] tak  [SVM] nie   → wynik = 2/4 głosów
 soft:     (p_LR + p_RF + p_HGB + p_SVM) / 4
 stacking: składniki → przewidywania z wewnętrznych foldów (po falach) → meta-LR uczy się „komu ufać”
 bagging:  25 kopii modelu, każda na losowych 80% wierszy → średnia
```

| Zespół | ROC AUC | komentarz |
|---|---|---|
| głosowanie soft | **0,621 ± 0,040** | najlepszy; +0,010 ± 0,017 nad lasem, lepszy w 7/10 |
| bagging LR EN | 0,605 | regresja stabilna → nic nie daje, a uczy się ~420 s |
| bagging HGB | 0,601 | lepszy od samego HGB (0,591) – uśrednia zmienny model |
| głosowanie hard | 0,587 | traci informację (tylko 0–4 głosy) |
| stacking | 0,587 | meta-model przeucza się na małej liczbie fal; wagi: RF 1,21, SVM 0,65, EN 0,62, HGB 0,14 |

* **Stacking** = meta-model, który uczy się, którym modelom ufać. Tu ufa najbardziej lasowi.
* **Czy ma sens?** Zysk < rozrzut między podziałami, koszt kilka razy większy, składniki mylą się razem → metodycznie OK, praktycznie mało daje.

---

## 9. Strojenie krok po kroku (wykresy `out/e2_ga_pokolenia.png`, `out/e2_strojenie_budzet.png`)

Stroję **las losowy** (najlepszy w porównaniu). Parametry: `min_samples_leaf` 1–80, `max_features` 0,02–0,6,
`max_depth` {brak, 4, 8, 16}, `class_weight` {balanced_subsample, brak}, imputacja {mediana, KNN}.
Ocena konfiguracji = średni ROC AUC w 10 podziałach części strojenia (13 fal).

```
 GRID:   sprawdź wszystkie kombinacje siatki 4 × 4 (leaf × max_features) = 16 konfiguracji, 43 s
 OPTUNA: próba → wynik → model TPE szacuje, gdzie są dobre obszary → następna próba (60 prób × 3 ziarna)
 GA:
   pokolenie 0: 24 osobniki (1 = ustawienia domyślne + wszystkie cechy, 23 losowe; cecha włączona z p = 0,8)
        │
        ▼  ocena: fitness = średni ROC AUC w CV
   ┌─► selekcja turniejowa: losuję 3 osobniki, wygrywa najlepszy (2 razy → 2 rodziców)
   │   krzyżowanie jednorodne (p = 0,9): każdy gen / bit maski od losowego rodzica
   │   mutacja: gen z p = 0,25 (mały krok albo inna kategoria), bit maski z p = 2/123
   │   elitaryzm: 2 najlepszych przechodzi bez zmian
   └── nowe pokolenie (15 pokoleń; 332 nowe oceny, reszta z pamięci)

 chromosom = [leaf=5 | max_features=0,02 | depth=brak | weight=balanced | mediana || 1 0 1 1 ... 1 ] (123 bity)
```

| Metoda | CV (13 fal) | holdout (3 fale) | ocen | czas |
|---|---|---|---|---|
| przed strojeniem | 0,579 ± 0,052 | 0,551 | 1 | – |
| grid search | 0,586 | 0,575 | 16 | 43 s |
| Optuna | 0,597 | 0,558 | 60 | 222 s |
| **algorytm genetyczny** | **0,630** | **0,584** | 332 | 926 s |
| LR + selekcja (k=45) | 0,544 | 0,556 | 1 | 1 s |
| zespół soft | 0,584 | 0,595 | 1 | 6 s |

* GA wybrał: leaf 5, max_features 0,02 (bardzo losowe drzewa), bez limitu głębokości, mediana, **88 z 123 cech**.
* Różnica CV − holdout = ile „poprawy” to dopasowanie do foldów: największa przy GA (0,630 → 0,584), bo przeszukuje największą przestrzeń.
* Powtórzenia na ziarnach: Optuna rozrzut najlepszych 0,006, GA 0,002 → wynik nie jest przypadkiem jednego ziarna.

---

## 10. Śledzenie eksperymentów

```
 out/eksperymenty/
 ├─ porownanie_modeli.csv      9 modeli + 5 ziaren
 ├─ selekcja_cech.csv          model × metoda × k
 ├─ zespoly.csv
 ├─ grid.csv / optuna.csv / ga.csv   każda konfiguracja (GA: pokolenie, maska cech)
 ├─ strojenie_podsumowanie.csv       zwycięzcy: CV i holdout
 └─ test_koncowy.csv                 jednorazowy test
 wiersz = kiedy | co (parametry, maska) | wynik (średnia, std w foldach) | czas
```

Odtworzenie wyboru: posortuj `ga.csv` po `ROC AUC mean` → zwycięska konfiguracja i maska.

---

## 11. Wynik końcowy i wnioski (wykres `out/e2_test_koncowy.png`, tabela `raport/tab_test.tex`)

**Reguła (ustalona przed holdoutem):** zamrażam kandydata z najwyższym CV na części strojenia; jeśli na holdoucie jest
gorszy niż las bez strojenia, zostaję przy lesie bez strojenia. Zwycięzca: **las + GA** (CV 0,630, holdout 0,584 > 0,551).

| Test (888 spotkań, 5 fal) | ROC AUC | AP | P@10% |
|---|---|---|---|
| LR baseline (etap 1) | 0,571 | 0,202 | 0,225 |
| RF bez strojenia | 0,598 | 0,236 | 0,292 |
| LR + selekcja 45 cech | 0,592 | 0,223 | 0,270 |
| zespół soft | 0,597 | 0,229 | 0,225 |
| **RF + GA (zamrożony)** | **0,622** | **0,254** | **0,337** |

* 95% przedział bootstrap: AUC 0,569–0,673; różnica do baseline **+0,004 … +0,096** → poprawa realna, ale mała.
* F1 lasu przy 0,5 = 0,079 – trzeba dobrać próg; próg z holdoutu (0,387) na teście wskazuje więcej par niż 16,7% → rozkład wyników zmienia się między falami.
* **Wniosek:** z ankiet sprzed spotkania sympatię pary da się przewidzieć tylko słabo (AUC ~0,6) – zgodnie z Joel i in. (2017).

---

## 12. 20 pytań prowadzącego – krótkie odpowiedzi

1. **Dlaczego jednostką jest spotkanie, a nie osoba?** Match to cecha pary – powstaje, gdy obie osoby powiedzą „tak”. Łączę wiersz K i M w jeden (4184 spotkania).
2. **Dlaczego podział po falach?** Ta sama osoba ma 10–22 rozmowy w jednej fali; losowy podział wierszy dałby te same osoby w train i test → przeciek i zawyżony wynik.
3. **Czym jest przeciek i jak go unikasz?** Informacja z walidacji/testu trafia do uczenia. Podział po falach, cechy tylko sprzed rozmowy, wszystkie uczone kroki w `Pipeline`, test użyty raz.
4. **Dlaczego ROC AUC, a nie accuracy?** Klasa match ma ~16%; model „zawsze nie” ma accuracy 0,843. ROC AUC ocenia ranking niezależnie od progu.
5. **Co to precision@10% i co wyszło?** Udział matchy wśród 10% najwyżej ocenionych par. Walidacja: SVM 0,299, baseline 0,267, losowo 0,167. Test: las+GA 0,337 vs baseline 0,225.
6. **Który model jest najlepszy i o ile?** Las losowy: 0,611 ± 0,042 vs baseline 0,588 ± 0,045; w tych samych podziałach +0,023, lepszy w 7/10.
7. **Czemu las ma F1 prawie 0?** Jego prawdopodobieństwa rzadko przekraczają 0,5. Ranking ma dobry, próg trzeba dobrać osobno.
8. **Czy wynik zależy od ziarna?** Mało: las na 5 ziarnach ma odchylenie ok. 0,002; znacznie więcej zmienia podział fal (~0,04).
9. **Czy modele popełniają te same błędy?** Tak: średnia Q = 0,81, kappa 0,29, na 7% spotkań mylą się wszystkie. Dlatego zespoły dają mało.
10. **W jakich grupach model jest słabszy?** Najbardziej różnią się fale (AUC 0,431–0,723). Pary tej samej rasy trudniejsze (0,566) niż różnej (0,601).
11. **Jak robisz selekcję cech bez przecieku?** Selekcja jest krokiem `Pipeline`, więc w każdym podziale wybiera cechy tylko na części uczącej.
12. **Co dała selekcja?** Regresji dużo (0,588 → 0,627 przy 45 cechach, filtr korelacji), lasowi nic (najlepiej wszystkie cechy).
13. **Co to stacking?** Meta-model (regresja logistyczna), który uczy się na przewidywaniach składników z wewnętrznych foldów, którym składnikom ufać. U mnie ufał najbardziej lasowi, ale wyszedł 0,587 – przeuczył się.
14. **Który zespół najlepszy i czy warto?** Głosowanie miękkie 0,621 (+0,010 ± 0,017 nad lasem). Zysk mniejszy niż rozrzut, koszt kilka razy większy – metodycznie poprawny, praktycznie mało daje.
15. **Czym różni się grid search od Optuny?** Grid sprawdza wszystkie punkty siatki (16), Optuna (TPE) wybiera kolejne próby na podstawie poprzednich wyników (60 prób).
16. **Jak działa twój algorytm genetyczny?** Chromosom = 5 hiperparametrów + maska 123 cech; fitness = średni ROC AUC w CV; populacja 24, 15 pokoleń, turniej 3, krzyżowanie jednorodne 0,9, mutacja genu 0,25 i bitu 2/123, elitaryzm 2.
17. **Po co holdout, skoro jest CV?** Strojenie wybiera najlepszy wynik spośród setek prób, więc CV zwycięzcy jest zawyżone. Holdout (3 fale) pokazuje prawdę: GA 0,630 w CV, 0,584 na holdoucie.
18. **Jak wybrałeś model do testu?** Reguła ustalona wcześniej: najwyższe CV na części strojenia + kontrola na holdoucie. Wygrał las + GA.
19. **Jaki jest wynik końcowy?** Test: ROC AUC 0,622 vs 0,571 baseline; P@10% 0,337 vs 0,225; przedział różnicy +0,004…+0,096.
20. **Dlaczego wynik jest tak słaby i co dalej?** Sympatii konkretnej pary prawie nie da się przewidzieć z ankiet (Joel i in. 2017); tylko 21 fal → duża zmienność. Dalej: cechy dopasowania pary, kalibracja, ranking w obrębie fali.
