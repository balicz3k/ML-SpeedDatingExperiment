# Nauka do obrony – ZMUM, Speed Dating (etap 1 + etap 2)

Każdy temat: **schemat** → **pojęcia (czym jest / co robi)** → **moje liczby** → **gdzie to jest**.
Wykresy są w `out/`, liczby w `raport/wyniki*.tex`, `raport/tab_*.tex` i `out/eksperymenty/*.csv`.
Liczby poniżej są przepisane z tych plików (stan na 22.12.2026) – w razie wątpliwości wierz plikom.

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
  Łączę wiersz kobiety i mężczyzny → **4184 spotkania**. W części rozwojowej match ma **15,9%** par.
* **Cel** `match` (0/1). **Cechy** tylko sprzed rozmowy: wiek, rasa, kierunek studiów, kariera, zainteresowania (1–10),
  preferencje (rozdanie 100 pkt: atrakcyjność, szczerość, inteligencja, zabawa, ambicja, wspólne zainteresowania),
  samoocena, cel przyjścia (`goal`), jak często randkuje (`date`) i wychodzi (`go_out`).
* **Czego nie biorę:** ocen partnera wystawionych w trakcie/po rozmowie → to byłby **przeciek celu**
  (informacja, której przed rozmową nie ma; model „wiedziałby wynik”).
* Klasy niezbalansowane → **accuracy myli**: model „zawsze nie” ma na teście accuracy 0,843 i jest bezużyteczny.

---

## 2. Podział po falach i przeciek

```
 21 fal
 rozwój: 13 fal, 2270 par     kontrola: fale 4, 14, 15, 1026 par     test: fale 1, 2, 9, 16, 18, 888 par
 porównanie modeli: 2 × 5 GroupKFold na 13 falach
 końcowe uczenie: 16 fal, 3296 par
```

* **GroupKFold** dzieli całe fale, nie wiersze. Każda osoba ma 5–22 rozmowy.
  Przy losowym podziale wierszy ta sama osoba byłaby w treningu i teście → model „zna” ludzi → zawyżony wynik.
* **Przeciek (leakage)** = informacja z walidacji/testu wpływa na uczenie. Moje zabezpieczenia: podział po falach,
  wszystko, co się uczy (imputacja, skalowanie, one-hot, selekcja cech), siedzi w `Pipeline` i jest dopasowane tylko
  na części uczącej każdego podziału. Test w tym przebiegu jest liczony raz, ale te same fale
  były już oglądane we wcześniejszej wersji projektu.
* **Holdout** = 3 fale wyjęte z train, których strojenie nie widzi. Sprawdza, czy strojenie nie „przeuczyło się na foldach”.

---

## 3. Potok etapu 1 (`src/speed_dating.py`)

```
 kolumny surowe
   │ bez uczenia: usuń id, tekst, kolumny stałe i 19 kopii odpowiedzi partnera
   │              zostaw stałą listę rzadkich pól; dodaj age_diff i same_field
   │              bloki punktowe obu osób przelicz na udziały w 100 punktach
   ▼ 123 cechy, w tym własne odpowiedzi obu osób
 ColumnTransformer ─┬─ liczbowe i porządkowe (110): mediana → StandardScaler
                    ├─ skośne (4): mediana → log1p → StandardScaler
                    └─ nominalne (9): dominanta → one-hot
   ▼ 184–190 kolumn, zależnie od foldu
 [opcjonalnie: selekcja cech] → model
```

* **Imputacja** – wstawianie wartości w miejsce braków. Proste: średnia/mediana/dominanta; zaawansowane: KNN (wartość od 5 podobnych osób),
  MICE (każda kolumna przewidywana regresją z pozostałych). Etap 1: wyniki w granicach rozrzutu → **mediana** (najprostsza).
* **log1p** – ściska długi ogon dochodów. **StandardScaler** – średnia 0, odchylenie 1 (ważne dla LR, SVM, kNN).
* **One-hot** – kategoria → kolumny 0/1.
* Etap 1: regresja z medianą ma na 13 falach ROC AUC **0,542 ± 0,027**, model losowy **0,496**.
  KNN ma wyższą średnią (0,558), ale medianę zostawiam jako prosty punkt odniesienia.
* Krzywa uczenia: przy 10% spotkań walidacja 0,559, przy 100% 0,542. Więcej spotkań tych samych osób nie poprawiło rankingu.
* **Dokładanie całych fal** (2 → 10) daje więcej: baseline 0,513 → 0,542, LR 22 0,539 → 0,600. Nowa fala to nowi ludzie.
* Test baseline jest liczony dopiero w notatniku 6: ROC AUC **0,575**.

---

## 4. Modele i dlaczego (wykres `out/e2_porownanie_modeli.png`, tabela `raport/tab_modele.tex`)

| Model | Czym jest / co robi | ROC AUC (10 podziałów) | AUC na uczących |
|---|---|---|---|
| LR 22 | regresja na 22 cechach, C=0,01 | **0,604 ± 0,061** | 0,665 |
| ExtraTrees | 150 drzew, progi losowe | 0,571 ± 0,051 | 0,982 |
| LR ElasticNet | regresja L1+L2 | 0,569 ± 0,030 | 0,798 |
| SVM (RBF) | granica z jądrem RBF | 0,569 ± 0,051 | 0,983 |
| RF | las losowy, 150 drzew | 0,564 ± 0,067 | 0,983 |
| HGB | gradient boosting | 0,563 ± 0,050 | 0,950 |
| MLP | sieć, 32 neurony | 0,553 ± 0,060 | 1,000 |
| kNN | 50 sąsiadów | 0,548 ± 0,066 | 0,741 |
| LR (baseline) | regresja C=1 z etapu 1 | 0,542 ± 0,027 | 0,835 |
| CatBoost | 120 iteracji, CPU | 0,538 ± 0,065 | 0,880 |
| Dummy | losuje z częstością klas | 0,496 ± 0,028 | 0,505 |

* **Najwyższe CV ma LR 22.** Różnica do baseline wynosi średnio +0,062 i występuje w 8/10 podziałów. Przedział 95% z poprawką Nadeau–Bengio: od −0,038 do 0,163, więc przewaga nie jest pewna.
* **Skąd 22 cechy?** Projekt nie zapisuje, jak je wybrano. Lista pojawiła się w kodzie 22.12, a pierwsza ocena na teście była 9.12. Jej wynik na teście (0,628) nie jest niezależnym dowodem.
* **Baseline ma za słabą karę:** na pełnych 123 cechach C=1 daje 0,542, C=0,1 0,557, C=0,01 0,583, C=0,001 0,599. Duża część przewagi LR 22 to skutek ograniczenia swobody modelu.
* **Przeuczenie:** las ma AUC 0,983 na części uczącej i 0,564 na walidacji. LR 22 ma 0,665 i 0,604.
* **F1 przy progu 0,5** dla LR 22 wynosi 0, bo jej wyniki rzadko przekraczają 0,5. Porównuję ranking.
* **Ziarna:** największe odchylenie średniego AUC między ziarnami ma MLP (0,012).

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
  Top 10% w CV: **LR 22 0,278**, ElasticNet 0,275, baseline 0,229, las 0,199. Losowo około 0,159.
  W tym przebiegu LR 22 prowadzi zarówno w AUC, jak i w top 10%.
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

* **Przewidywania spoza foldu (OOF)** – każde spotkanie przewiduje model, który go nie widział. Są 2 powtórzenia po 5 foldów.
* Moje liczby: średnia **Q = 0,92**, korelacja Spearmana **0,53**, kappa **0,27**; na **8,4%** spotkań mylą się wszystkie porównane modele.
* **Punkt odniesienia:** losowe, niezależne listy top 10% dałyby Q ≈ 0,84, kappę ≈ 0 i ok. 5,6% spotkań z błędem wszystkich naraz.
  Jest 226 miejsc na 360 matchy, więc każdy model musi pominąć co najmniej 134 matche. To zawyża Q.
* Wniosek: Q prawie nic tu nie mówi. Kappa 0,27 oznacza listy podobne bardziej niż losowo, ale dalekie od identycznych.
* **Grupy:** fala 6 ma 25 par, więc nie ma AUC. W pozostałych 12 falach AUC LR 22 wynosi od **0,416 do 0,749**. W 3 falach jest poniżej 0,5.
  - Pary tej samej rasy: baseline 0,502, LR 22 0,579. Pary różnej rasy: 0,582 i 0,594.
  - Fala 20: baseline 0,724, LR 22 0,416.

---

## 7. Selekcja cech (wykresy `out/e2_selekcja_krzywa.png`, `out/e2_waznosc_permutacyjna.png`)

```
 Pipeline: przetwarzanie → [SELEKCJA k cech] → model      ← selekcja w środku foldu = bez przecieku
 filtr korelacji: sortuj |r(cecha, match)|, pomijaj cechy z |r| > 0,8 do już wybranych, weź k
 RFE:             ucz LR → wyrzuć 10% cech o najmniejszych wagach → powtarzaj aż zostanie k
 ExtraTrees:      ważność cech z lasu ExtraTrees → weź k najlepszych
 permutacyjna:    przemieszaj jedną cechę na walidacji → o ile spadł ROC AUC (tylko do wyjaśnienia)
```

* **Najwyższy wynik selekcji:** regresja bazowa, ExtraTrees, 45 cech → **0,608 ± 0,035**. Bez selekcji ta regresja ma 0,542.
* **Las:** najlepszy wariant selekcji ma 0,578 przy 45 cechach. Pełny las ma 0,564.
* 29 kolumn wybieranych w co najmniej 8 z 10 podziałów, m.in. `age_woman`, `same_field`, `date_man`, `samerace_woman`.
* Ważność permutacyjna lasu: największy średni spadek ma `race_man`, około 0,009. Przedziały są szerokie, więc żadna cecha sama nie rozstrzyga.
* Liczbę 45 cech wybrano na tych samych 13 falach, na których liczono CV, więc 0,608 jest zawyżone.
  **Zagnieżdżona CV** (wybór w środku każdego foldu) daje **0,579** (0,575–0,589 dla pięciu ziaren), blisko holdoutu 0,578 i testu 0,571.

---

## 8. Zespoły (wykres `out/e2_zespoly.png`, tabela `raport/tab_zespoly.tex`)

```
 składniki: LR ElasticNet, RF, HGB, SVM
 hard:     [LR] tak  [RF] nie  [HGB] tak  [SVM] nie   → wynik = 2/4 głosów
 soft:     (p_LR + p_RF + p_HGB + p_SVM) / 4
 stacking: składniki → przewidywania z wewnętrznych foldów (po falach) → meta-LR uczy się „komu ufać”
 bagging:  10 kopii modelu, każda na próbie 80% wierszy losowanej ze zwracaniem → średnia
```

| Zespół | ROC AUC | komentarz |
|---|---|---|
| głosowanie soft | **0,575 ± 0,046** | najlepszy zespół; +0,006 ± 0,021 nad ElasticNet, lepszy w 5/10 |
| bagging LR EN | 0,574 | 88 ostrzeżeń o braku zbieżności |
| bagging HGB | 0,564 | prawie jak sam HGB |
| głosowanie hard | 0,556 | zostają tylko głosy 0–4 |
| stacking | 0,556 | średnie wagi: ElasticNet 0,64, SVM 0,43, HGB 0,41, RF 0,24 |

* Żaden zespół nie dochodzi do LR 22 (0,604). Względem LR 22 głosowanie miękkie ma średnio −0,029.
* W top 10% na falę las trafia 46 matchy, a głosowanie miękkie 62. ElasticNet i SVM mają po 60, więc względem nich zysk to tylko 2.
* Wybór LR + ExtraTrees (45) zależy od ziarna selektora: reguła wskazałaby go dla 4 z 20 ziaren. Na teście ma najniższe AUC z dziewięciu finalistów.

---

## 9. Strojenie krok po kroku (wykresy `out/e2_ga_pokolenia.png`, `out/e2_strojenie_budzet.png`)

Stroję **las losowy**, nawet jeśli w porównaniu wygrał inny model. Parametry: liść {10, 5, 20, 40},
`max_features` {sqrt, 0,02, 0,05, 0,2}, głębokość {brak, 4, 8, 16}, wagi klas, udział próby.
Imputacja zostaje medianą. Ocena = średni ROC AUC w 10 podziałach na 13 falach.

```
 GRID:   sprawdź wszystkie kombinacje siatki 4 × 4 (leaf × max_features) = 16 konfiguracji, 11,7 s
 OPTUNA: próba → wynik → model TPE szacuje, gdzie są dobre obszary → następna próba (60 prób × 3 ziarna)
 GA:
   pokolenie 0: 12 osobników, w tym las domyślny
        │
        ▼  ocena: fitness = średni ROC AUC w CV
   ┌─► turniej 3 osobników, krzyżowanie jednorodne 0,9
   │   mutacja parametru 0,25, w masce średnio 2 bity
   │   2 elity przechodzą bez zmian
   └── 6 kolejnych pokoleń po 8 dzieci; razem 60 ocen na ziarno
```

| Metoda | najlepsze CV | holdout | ocen |
|---|---|---|---|
| RF bez strojenia | 0,564 | 0,572 | 1 |
| grid | 0,575 | 0,552 | 16 |
| Optuna | 0,586 | 0,564 | 60 × 3 ziarna |
| GA bez maski | 0,580 | 0,556 | 60 × 3 |
| GA z maską | 0,601 | 0,563 | 60 × 3 |
| LR 22 | 0,604 | 0,586 | 1 |
| LR + ExtraTrees 45 | **0,608** | 0,578 | 1 |
| głosowanie soft | 0,575 | **0,599** | 1 |

* Mediana najlepszego CV: grid 0,575, Optuna 0,586, GA bez maski 0,580, GA z maską 0,596.
* Najlepsza maska zostawia 96 cech. Trzy najlepsze maski mają 69 wspólnych cech.
* GA z maską ma wyższe CV niż las, ale nie wygrywa z selekcją regresji.

---

## 10. Śledzenie eksperymentów

```
 out/eksperymenty/
 ├─ porownanie_modeli.csv      11 modeli + powtórzenia ziaren
 ├─ selekcja_cech.csv          model × metoda × k
 ├─ zespoly.csv
 ├─ grid.csv / optuna.csv / ga_rf.csv / ga.csv   każda konfiguracja (GA: pokolenie, maska cech)
 ├─ strojenie_podsumowanie.csv       zwycięzcy: CV i holdout
 └─ test_koncowy.csv                 ocena zamrożonych wariantów na teście
 out/przebiegi/etap2_v2/          ten sam przebieg strojenia, z którego czyta notatnik 6
 wiersz = kiedy | co (parametry, maska) | wynik (średnia, std w foldach) | czas
```

* **Przed i po strojeniu lasu:** CV 0,564 → 0,575–0,601, ale kontrola 0,572 → 0,552–0,564, a test 0,592 → 0,581–0,606. Zysk nie jest stabilny.
* **Uwaga o GA:** najlepszy wynik 0,601 (ziarno 42) był już w pierwszej, losowej populacji. Dla ziaren 43 i 44 ewolucja dodała 0,012 i 0,009.

Odtworzenie wyboru: posortuj `ga.csv` po `ROC AUC mean` → zwycięska konfiguracja i maska.

---

## 11. Wynik końcowy i wnioski (wykres `out/e2_test_koncowy.png`, tabela `raport/tab_test.tex`)

**Reguła:** kandydat ma najwyższe średnie CV. Jeśli na holdoucie przegrywa z lasem bez strojenia, zostaje las. Holdout nie wybiera trzeciego modelu.
Kandydat: **LR + ExtraTrees 45** (CV 0,608, holdout 0,578 ≥ 0,572). Zostaje ten wariant.

| Test (888 par, 139 matchy) | ROC AUC | AP | P@10% |
|---|---|---|---|
| LR baseline | 0,575 | 0,206 | 0,213 |
| RF bez strojenia | 0,592 | 0,223 | 0,292 |
| **LR + ExtraTrees 45** | **0,571** | **0,205** | **0,247** |
| LR 22 | 0,628 | 0,233 | 0,281 |
| GA bez maski | 0,606 | 0,245 | 0,292 |

* Przedział AUC wybranego wariantu: 0,472–0,654. Różnica do baseline: od −0,073 do 0,027, czyli obejmuje zero.
  Bootstrap losuje tylko 5 fal, więc sam przedział jest mało dokładny.
* **Wewnątrz fal** średnie AUC wynosi tylko **0,438** (fala 16: 0,303, fala 18: 0,162; mają 48 i 36 par). Przydatności na pojedynczym wydarzeniu nie wykazałem.
* Na teście najwyższe AUC ma LR 22. Wyboru nie zmieniam po teście.
* Próg 0,5 wskazuje 355 par i trafia 70 matchy. Próg z CV (0,405) wskazuje 509 par i trafia 89.
  Dla baseline'u próg z maksymalnego F1 to 0,048: wskazuje 856 z 888 par, więc ta reguła nie pasuje do ograniczonej liczby miejsc.
* Wspólne top 10%: 22 trafienia na 89 par. Osobno na falach: 18 trafień.
* **Wniosek:** z ankiet sprzed spotkania sympatię pary da się przewidzieć tylko słabo.

---

## 12. 20 pytań prowadzącego – krótkie odpowiedzi

1. **Dlaczego jednostką jest spotkanie, a nie osoba?** Match to cecha pary – powstaje, gdy obie osoby powiedzą „tak”. Łączę wiersz K i M w jeden (4184 spotkania).
2. **Dlaczego podział po falach?** Ta sama osoba ma 5–22 rozmowy w jednej fali; losowy podział wierszy dałby te same osoby w train i test → przeciek i zawyżony wynik.
3. **Czym jest przeciek i jak go unikasz?** Informacja z walidacji/testu trafia do uczenia. Podział po falach, cechy tylko sprzed rozmowy, wszystkie uczone kroki w `Pipeline`, test użyty raz.
4. **Dlaczego ROC AUC, a nie accuracy?** Klasa match ma ~16%; model „zawsze nie” ma accuracy 0,843. ROC AUC ocenia ranking niezależnie od progu.
5. **Co to precision@10% i co wyszło?** Udział matchy wśród 10% najwyżej ocenionych par. W CV prowadzi LR 22 (0,278). Na teście wybrany wariant ma 0,247, baseline 0,213.
6. **Który model jest najlepszy w CV i o ile?** LR 22: 0,604 ± 0,061 wobec baseline 0,542 ± 0,027. W tych samych podziałach +0,062, lepszy w 8/10. Potem selekcja daje 0,608. Uwaga: baseline z C=0,001 ma 0,599, więc przewaga to głównie skutek silniejszej kary.
7. **Czemu LR 22 ma F1 równe 0?** Jej wyniki rzadko przekraczają 0,5. Ranking może być dobry, a próg 0,5 nic nie wskazuje.
8. **Czy wynik zależy od ziarna?** Największe odchylenie między ziarnami ma MLP (0,012). Więcej zmienia podział fal.
9. **Czy modele popełniają te same błędy?** Częściowo. Q = 0,92 wygląda na dużo, ale losowe listy dałyby 0,84, bo limit miejsc wymusza wspólne pominięcia. Kappa 0,27 (losowo 0) pokazuje umiarkowane podobieństwo list.
10. **W jakich grupach model jest słabszy?** Między falami AUC LR 22 wynosi 0,416–0,749. Na fali 20 baseline ma 0,724, a LR 22 0,416.
11. **Jak robisz selekcję cech bez przecieku?** Selekcja jest krokiem `Pipeline` i w każdym podziale wybiera cechy tylko na części uczącej.
12. **Co dała selekcja?** Regresji: 0,542 → 0,608 przy 45 cechach z ExtraTrees. Lasowi mniej: najlepszy wariant 0,578.
13. **Co to stacking?** Meta-model uczy się na przewidywaniach składników z wewnętrznych foldów. Tu ma AUC 0,556.
14. **Który zespół najlepszy i czy warto?** Głosowanie miękkie 0,575. Jest słabsze od LR 22. W top 10% na falę trafia więcej matchy niż las.
15. **Czym różni się grid search od Optuny?** Grid sprawdza 16 punktów siatki. Optuna wybiera kolejne próby na podstawie poprzednich wyników, 60 ocen na ziarno.
16. **Jak działa twój algorytm genetyczny?** Chromosom = 5 parametrów i maska 123 cech. Fitness = średnie AUC w CV. Populacja 12, potem 6 pokoleń, turniej 3, elitaryzm 2, razem 60 ocen.
17. **Po co holdout, skoro jest CV?** CV zwycięzcy jest zawyżone: 0,608 wobec 0,579 w zagnieżdżonej CV. Holdout tylko sprawdza kandydata względem lasu. Nie wybiera modelu z najwyższym holdoutem.
18. **Jak wybrałeś model do testu?** Najwyższe CV: LR + ExtraTrees 45. Holdout 0,578 nie jest gorszy od lasu 0,572, więc ten wariant zostaje.
19. **Jaki jest wynik końcowy?** Test: wybrany wariant 0,571, baseline 0,575. Przedział różnicy obejmuje zero. LR 22 ma na teście 0,628, ale nie został wybrany regułą.
20. **Dlaczego wynik jest tak słaby i co dalej?** Sympatii konkretnej pary prawie nie da się przewidzieć z ankiet (Joel i in. 2017). Jest tylko 21 fal. Dalej: ranking osobno na fali i ostrożniejsza reguła, która nie wybiera wariantu przegrywającego później z prostszym modelem.
