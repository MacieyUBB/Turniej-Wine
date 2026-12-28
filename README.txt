TURNIEJ WINE — PORÓWNANIE KLASYFIKATORÓW

Projekt odtwarza turniej klasyfikatorów na sklearn.datasets.load_wine, zgodnie z instrukcją
projektu. Pełne wyniki i raport powstają wyłącznie z uruchomionego kodu.

WYMAGANIA

- Python 3.14 (zweryfikowany) lub kompatybilny Python 3.12+
- Wersje bibliotek z requirements.txt, w szczególności scikit-learn 1.8.0

URUCHOMIENIE W WINDOWS

Otwórz PowerShell i ustaw bieżący katalog na Turniej_Wine. Aktywacja środowiska nie jest
wymagana. Utwórz venv i zainstaluj zależności:

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

Uruchom pełny benchmark i wygeneruj raport:

    .\.venv\Scripts\python.exe benchmark.py --jobs 4
    .\.venv\Scripts\python.exe create_report.py --author "Imię Nazwisko" --index "123456" --instructor "Prowadzący" `
      --repository "URL repozytorium" --archive "Turniej_Wine.zip"

Pełny benchmark wykonuje zewnętrzną CV 5-fold x 2 powtórzenia, zagnieżdżone strojenie
3-fold dla 42 konfiguracji i 160 kandydatów. Wybrana konfiguracja jest zapisywana do
results/frozen_winner.json przed finalnym dopasowaniem i jednokrotną oceną na teście.

Domyślne argumenty create_report.py pozostawiają jawne pola do uzupełnienia na stronie
tytułowej. Podaj swoje dane w poleceniu, aby wygenerować gotową stronę tytułową.
Generator tworzy:

    raport/Grochowski_Maciej - Turniej_Wine_Raport.docx

Aby utworzyć PDF, otwórz DOCX w Microsoft Word i wybierz:

    Plik > Eksportuj > Utwórz dokument PDF/XPS

Zapisz plik w katalogu raport/ jako:

    Grochowski_Maciej - Turniej_Wine_Raport.pdf

Środowisko wzorcowe z instrukcji wskazuje Python 3.12 i pandas 2.2.3. Na tej maszynie
benchmark uruchomiono na Pythonie 3.14 i pandas 3.1.0, ponieważ pandas 2.2.3 nie udostępnia
koła instalacyjnego dla Pythona 3.14. scikit-learn 1.8.0 i NumPy 2.3.5 pozostały zgodne
z wersjami wymaganymi do rejestru. Użyte wersje są przypięte w requirements.txt i zapisane
w raporcie.

SZYBKI TEST INSTALACJI

Test korzysta tylko z części development i nie wykonuje pełnego benchmarku:

    .\.venv\Scripts\python.exe benchmark.py --smoke --out smoke_results

PROTOKÓŁ

- Podział 80/20: stratify=y, random_state=42; indeksy zapisane w results/splits.csv.
- EDA i transformacje dopasowywane są wyłącznie na development; preprocessing znajduje się
  w Pipeline.
- Zewnętrzna walidacja: RepeatedStratifiedKFold(5, 2, random_state=2026).
- Wewnętrzna walidacja: 3-fold StratifiedKFold z shuffle=True, seedem 2026 i f1_macro.
- Finalne strojenie: 5-fold na 142 próbkach development.
- Ranking: średnie F1 macro, następnie accuracy, następnie nazwa konfiguracji.
- Test służy do jednorazowej oceny zamrożonego modelu.

WYNIKI I ARTEFAKTY

benchmark.py zapisuje rejestr 44 klas, 42 konfiguracje, 420 wierszy foldów, ranking,
zamrożony wybór, wyniki i predykcje, statystyki, indeksy podziału, ostrzeżenia oraz
eksperyment skalowania w results/.

create_report.py generuje dziewięć wykresów PNG i raport DOCX
raport/Grochowski_Maciej - Turniej_Wine_Raport.docx. Raport zawiera siedem sekcji, rejestr
klas i fragment wyników per fold; pełne dane wynikowe pozostają w plikach CSV.

Wyniki są przypisane do wersji bibliotek zapisanej w results/run_metadata.json. Jeśli
zmienisz wersje bibliotek, uruchom ponownie cały benchmark i raport. Nie łącz wyników
pochodzących z różnych środowisk.
