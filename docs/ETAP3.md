# Etap 3: rzadka klasa i koszt poznania wyniku pary

W tych danych prostsze rozwiązania są mocnymi punktami odniesienia. **Obniżenie progu** nieważonej regresji logistycznej dało prawie taki sam recall jak ważenie klas. **Losowy wybór par** przy połowie budżetu osiągnął wyższe średnie AP niż obie strategie aktywne. To wyniki walidacji na nowych falach, nie ocena końcowa.

## Jak odtworzyć eksperymenty

Potrzebne są dane przygotowane przez notatniki 1–3, środowisko projektu oraz `imbalanced-learn==0.14.2`. Pomiary wykonano sekwencyjnie w `.venv` (scikit-learn 1.9.1). Po aktywacji środowiska, w katalogu głównym:

```bash
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 7_etap3_niezbalansowanie.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 8_etap3_active_learning.ipynb
python -m unittest discover -s tests -p test_stage3.py -v
```

Notatniki nadpisują własne wyniki. Czas zależy od obciążenia komputera. [Sekcja raportu](../raport/etap3_sekcje.tex) zawiera wartości z przedstawionego przebiegu, nie aktualizuje się automatycznie. Można ją dołączyć przez `\input{etap3_sekcje.tex}` przy kompilacji z katalogu `raport/`.

## Co pozostaje stałe

Z `development_data(load_data())` bierzemy wyłącznie `X_train`, `y_train` i `groups_train`. To 2270 par z 13 fal, w tym 360 matchy (15,86%). `group_splits` dwa razy dzieli fale na pięć części. W każdym powtórzeniu każda fala jest dokładnie raz w walidacji. Nie wybieramy konfiguracji na holdoucie ani na teście. Równe wagi foldów dają średnio 16,49% matchy w walidacji; różnica względem 15,86% wynika z różnej liczby par w falach.

W obu notatnikach uczymy regresję logistyczną (LR, L2, `C=1`, `max_iter=5000`). Lista 19 cech jest ustalona przed eksperymentem, bez selekcji według etykiet:

- `age_woman`, `age_man` i `int_corr_woman`: wiek obojga oraz jedna wspólna korelacja zainteresowań;
- dwa bloki `*1_1`: po sześć udziałów opisujących, czego dana osoba szuka u partnera;
- `race` i `goal` dla obojga: nominalne kody pochodzenia i celu udziału, bez porządku liczbowego. Pochodzenie jest cechą wrażliwą; eksperyment nie uzasadnia użycia takich prognoz do decyzji o ludziach.

Nie wykorzystujemy `order`, identyfikatorów ani ocen po rozmowie. Znaczenie pól opisuje [słownik](../znaczenie_cech.md). Uzupełniamy liczby medianą, kategorie dominantą, przywracamy sumę 100 w każdym bloku preferencji i standaryzujemy liczby. Parametry uczymy od nowa na dostępnej części treningowej. Nieznany w walidacji kod dostaje w danym bloku one-hot same zera.

AP (*average precision*) ocenia ranking przy różnych progach, a P@10% odpowiada na pytanie, jaki odsetek najlepszych 10% par to matche. ROC AUC mierzy rozróżnianie klas. Recall to odsetek wykrytych matchy przy progu 0,5, chyba że zaznaczono inaczej. Brier to średni kwadrat błędu prawdopodobieństwa, więc niższy wynik jest lepszy. Raportujemy średnią i odchylenie standardowe po dziesięciu foldach. Fale powtarzają się, więc odchylenie nie jest przedziałem ufności.

## 7. Równoważenie zmienia przede wszystkim liczbę wskazań

[Notatnik 7](../7_etap3_niezbalansowanie.ipynb) i [kod](../src/imbalance.py) porównują brak korekty, `class_weight="balanced"`, losowe nadpróbkowanie (ROS), losowe podpróbkowanie (RUS) i SMOTENC. Trzy ostatnie warianty wyrównują klasy do 1:1, z ziarnem `42 + numer foldu` od zera. Próbkowanie odbywa się **tylko w treningu, po imputacji i standaryzacji, przed kodowaniem one-hot dla LR**. SMOTENC dostaje cztery jawnie nazwane kategorie i pięciu sąsiadów. Ani walidacji zewnętrznej, ani wewnętrznej nie równoważymy.

**Próg.** Bez korekty przy 0,5 model wskazuje tylko 0,38% par i wykrywa 1,3% matchy. Z wagami wskazuje 40,9% par i wykrywa 46,7% matchy. Po obniżeniu progu nieważonej LR do udziału matchy w treningu danego foldu uzyskujemy 40,7% wskazań i 45,6% wykrytych matchy. Sam próg nie zmienia rankingu ani prognoz prawdopodobieństwa.

**Ranking.** AP wynosi 0,207 ± 0,056 bez korekty, 0,206 ± 0,057 z wagami, 0,208 ± 0,049 dla ROS, 0,196 ± 0,063 dla RUS i 0,202 ± 0,054 dla SMOTENC. Wyróżnia się P@10% dla SMOTENC (0,205 ± 0,086 wobec 0,174 ± 0,075 bez korekty), ale AUC spada z 0,555 do 0,525. Nie ma jednego zwycięzcy dla obu celów.

**Kalibracja.** Wewnątrz każdego treningu tworzymy trzy rozłączne grupowo foldy. Na każdy wewnętrzny fold przewidujemy logity modelem dopasowanym od zera na dwóch pozostałych. Z tych logitów i oryginalnych etykiet uczymy sigmoidę bez wag. Stosujemy ją do logitów modelu wytrenowanego na całym treningu zewnętrznym. Dla LR z wagami średnia prognoza spada z 46,4% do 15,9%, Brier z 0,242 ± 0,018 do 0,138 ± 0,022. Wszystkie metody po kalibracji mają Brier około 0,138 i recall 0 przy progu 0,5. Jeśli musimy wskazać dokładnie 10% par, praktyczniejszą miarą jest P@10%.

**Czy te pary mogły istnieć?** W dziesięciu głównych treningach SMOTENC powstało 12 400 dodatkowych wierszy. Po cofnięciu skalowania nie wykryliśmy przekroczeń zakresów uzupełnionego treningu, obcych kodów ani naruszeń sumy 100 punktów. Jednak 11 403 wiersze (92,0%) mają niecałkowity wiek przynajmniej jednej osoby. W 109 (0,9%) zestaw czterech kodów nie wystąpił w tym treningu. Nowa kombinacja nie musi być błędna, ale poprawność oddzielnych kolumn nie odtwarza wspólnej fali, profilów zainteresowań ani rzeczywistych decyzji.

![Recall, odsetek wskazań i Brier przed i po kalibracji](../out/e3_niezbalansowanie.png)

## 8. Czy warto pytać o najbardziej niepewne pary?

[Notatnik 8](../8_etap3_active_learning.ipynb) i [kod](../src/active_learning.py) symulują ukrywanie wyników par. Jedna etykieta to jeden wynik wspólnej decyzji, nie pojedyncza ankieta. W obrębie foldu dla każdego ziarna (42, 43, 44) strategie dostają ten sam losowy start 10%, bez stratyfikacji. Zwiększamy budżet po 10 punktów procentowych do 90%. Wielkość partii wynika z zaokrąglenia docelowej liczby etykiet. Pełny nadzór to oddzielne dopasowanie na 100% treningu raz na fold.

`query` otrzymuje model i cechy nieodsłoniętych par, nigdy ich etykiety. `trajectory` pyta o etykiety dopiero po ustaleniu partii. Wszystkie przekształcenia i nieważoną LR dopasowujemy od nowa tylko na odsłoniętych parach. Gdy znana jest jedna klasa, nadal losujemy i prognozujemy jej dotychczasową częstość. Wyniki walidacji nie sterują wyborem ani zatrzymaniem.

- **Losowanie:** równomierny wybór bez zwracania.
- **Niepewność:** prognozy najbliższe 0,5.
- **Niepewność z różnorodnością:** spośród maksymalnie trzykrotności rozmiaru partii najpierw bierzemy najbardziej niepewną parę. Następnie maksymalizujemy odległość do najbliższej już wybranej pary w nowej partii. Liczymy odległość euklidesową w przestrzeni liczb po standaryzacji i kategorii po one-hot.

Najpierw uśredniamy ziarna w foldzie. Przy 50% budżetu, czyli średnio 908 etykietach, AP wynosi 0,216 ± 0,079 dla losowania, 0,208 ± 0,063 dla niepewności i 0,209 ± 0,064 po dodaniu różnorodności. Sparowane różnice względem losowania to −0,0079 ± 0,0198 i −0,0072 ± 0,0247. Niepewność zwiększa udział matchy w ujawnionej próbie z 15,8% do 18,5%, ale pogarsza Brier na innych falach z 0,143 do 0,148.

Przy 30% różnorodność nieznacznie wyprzedza losowanie w AP (0,210 wobec 0,209), ale nie utrzymuje przewagi. Pełny nadzór kosztuje średnio 1816 etykiet i daje AP 0,207 ± 0,056, tak jak wariant bez korekty w notatniku 7. Porównanie wielu budżetów na tych samych falach nie dowodzi, że połowa etykiet zawsze wystarczy. Mniej pytań nie oznacza też mniej obliczeń: dojście do połowy budżetu wymaga pięciu dopasowań, pełny nadzór tylko jednego.

![AP i P@10% w zależności od liczby odsłoniętych etykiet](../out/e3_active_learning.png)

## Gdzie sprawdzić liczby

W `out/eksperymenty/` znajdują się:

- `e3_niezbalansowanie.csv` — 50 wierszy (metoda × fold), rozmiary, częstości, progi, kalibracja i metryki. `czas_ms` obejmuje dopasowanie i kontrolę SMOTENC, `kalibracja_ms` osobno mierzy wewnętrzne dopasowania i sigmoidę.
- `e3_smotenc.csv` — kontrola dodatkowych wierszy w każdym z dziesięciu głównych treningów.
- `e3_active_learning.csv` — 810 ocen strategii i 10 ocen pełnego nadzoru. `nowe_indeksy` to pozycje nowej partii w części rozwojowej (numeracja od zera); nie dotyczą walidacji ani pełnego nadzoru. `czas_ms` obejmuje narastająco wybór partii i uczenie, bez oceny i bez oczekiwania na odpowiedzi.
- `e3_niezbalansowanie_podsumowanie.csv` i `e3_active_learning_podsumowanie.csv` — wszystkie średnie (`_mean`) i odchylenia (`_std`), również dla budżetów pominiętych w skróconej tabeli raportu.
