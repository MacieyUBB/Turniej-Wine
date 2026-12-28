# Turniej Wine — porównanie klasyfikatorów

Projekt odtwarza turniej klasyfikatorów na `sklearn.datasets.load_wine`, zgodnie z instrukcją
projektu. Pełne wyniki i raport powstają wyłącznie z uruchomionego kodu — nie są wpisane ręcznie.

## Wymagania

- Python 3.14 (zweryfikowany) lub kompatybilny Python 3.12+
- wersje bibliotek z `requirements.txt` (w szczególności scikit-learn 1.8.0)

## Uruchomienie w Windows

W PowerShell, z bieżącym katalogiem ustawionym na `Turniej_Wine`:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe benchmark.py --jobs 4
$publicationCommit = git rev-parse HEAD
.\.venv\Scripts\python.exe create_report.py --publication-commit $publicationCommit
```

Pełny benchmark wykonuje zewnętrzną CV 5-fold × 2 powtórzenia, zagnieżdżone strojenie
3-fold dla 42 konfiguracji i 160 kandydatów. Wybrana konfiguracja jest zapisywana do
`results/frozen_winner.json` przed finalnym dopasowaniem i jednokrotną oceną na teście.
Domyślne dane autora, numer indeksu, prowadzącego i adres repozytorium są już ustawione
w `create_report.py`. Jeśli generujesz raport dla innej osoby, możesz nadpisać je argumentami
`--author`, `--index`, `--instructor` i `--repository`.
Generator tworzy `raport/Grochowski_Maciej - Turniej_Wine_Raport.docx`. Aby utworzyć PDF,
otwórz ten DOCX w Microsoft Word i wybierz
**Plik > Eksportuj > Utwórz dokument PDF/XPS**. Zapisz go w katalogu `raport/` jako
`Grochowski_Maciej - Turniej_Wine_Raport.pdf`.

Środowisko wzorcowe z instrukcji wskazuje Python 3.12 i pandas 2.2.3. Na tej maszynie
benchmark uruchomiono na Pythonie 3.14 i pandas 3.1.0, ponieważ pandas 2.2.3 nie udostępnia
koła instalacyjnego dla Pythona 3.14. scikit-learn 1.8.0 i NumPy 2.3.5 pozostały zgodne
z wersjami wymaganymi do rejestru; użyte wersje są przypięte w tym pliku i zapisane w raporcie.

Szybki test instalacji używa wyłącznie części development:

```powershell
.\.venv\Scripts\python.exe benchmark.py --smoke --out smoke_results
```

## Protokół

- Podział 80/20: `stratify=y`, `random_state=42`; indeksy zapisane w `results/splits.csv`.
- Wszystkie EDA i transformacje są dopasowywane wyłącznie na development; preprocessing
  znajduje się w `Pipeline`.
- Zewnętrzna walidacja: `RepeatedStratifiedKFold(5, 2, random_state=2026)`.
- Wewnętrzna walidacja: 3-fold `StratifiedKFold` z przemieszaniem, seedem 2026
  i `f1_macro`; finalne strojenie: 5-fold na 142 próbkach development.
- Ranking: średnie F1 macro, następnie accuracy, następnie nazwa konfiguracji.
- Test służy wyłącznie do jednorazowej oceny zamrożonego modelu.

## Wyniki i artefakty

`benchmark.py` zapisuje rejestr 44 klas, 42 konfiguracje, 420 wierszy foldów, ranking,
zamrożony wybór, wyniki i predykcje, statystyki, indeksy podziału, ostrzeżenia oraz eksperyment
skalowania w `results/`. `create_report.py` generuje dziewięć wykresów PNG i raport DOCX
`raport/Grochowski_Maciej - Turniej_Wine_Raport.docx` oraz odpowiadający mu PDF. Raport zawiera
komplet 7 sekcji, rejestr klas i fragment
wyników per fold; pełne dane wynikowe pozostają w plikach CSV.

Wyniki są przypisane do wersji bibliotek zapisanej w `results/run_metadata.json`. Jeśli
zmienisz wersje, ponownie uruchom cały benchmark i raport — nie łącz wyników pochodzących
z różnych środowisk.
