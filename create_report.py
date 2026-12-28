"""Build the Polish project report and figures from benchmark artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


CLASS_LABELS = ["0", "1", "2"]
FIGURE_NAMES = {
    "01_classes.png": "Rozkład klas w części development i w zbiorze testowym.",
    "02_correlation.png": "Macierz korelacji cech wyliczona wyłącznie dla development.",
    "03_pca.png": "PCA 2D na standaryzowanych danych development; projekcja wyłącznie do wizualizacji.",
    "04_feature_distributions.png": "Rozkłady standaryzowanych cech w development.",
    "05_cv_ranking.png": "Ranking konfiguracji według zewnętrznego F1 macro; słupki błędów oznaczają +/-1 SD.",
    "06_test_metrics.png": "Jednorazowa ocena zamrożonego modelu na wydzielonych 36 próbkach testowych.",
    "07_scaling.png": "Wpływ standaryzacji na KNN i SVC RBF na tych samych foldach.",
    "08_oof_confusion.png": "Macierz pomyłek OOF wybranego modelu: 284 predykcje, 142 próbki development.",
    "09_test_confusion.png": "Macierz pomyłek wybranego modelu na 36 próbkach testowych.",
}


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing benchmark output: {path}")
    return pd.read_csv(path)


def _save_figures(results: Path, figures: Path) -> None:
    figures.mkdir(parents=True, exist_ok=True)
    wine = load_wine(as_frame=True)
    X, y = wine.data, wine.target.to_numpy()
    dev_ids, _ = train_test_split(
        np.arange(len(y)), test_size=0.2, stratify=y, random_state=42
    )
    X_dev = X.iloc[dev_ids]
    y_dev = y[dev_ids]
    splits = _load_csv(results / "splits.csv")
    winner = json.loads((results / "frozen_winner.json").read_text(encoding="utf-8"))["winner"]
    ranking = _load_csv(results / "ranking.csv")
    test_results = _load_csv(results / "test_results.csv")
    scaling = _load_csv(results / "scaling.csv")
    predictions = _load_csv(results / "predictions.csv")
    oof = predictions[predictions["partition"] == "OOF"]
    test = predictions[predictions["partition"] == "test"]

    counts = splits.groupby(["partition", "class"]).size().unstack(fill_value=0)
    counts = counts.reindex(index=["development", "test"], columns=[0, 1, 2], fill_value=0)
    ax = counts.plot(kind="bar", figsize=(7.5, 4.5), color=["#4472C4", "#ED7D31", "#70AD47"])
    ax.set_title("Liczebność klas")
    ax.set_xlabel("Część danych")
    ax.set_ylabel("Liczba próbek")
    ax.set_xticklabels(["Development", "Test"], rotation=0)
    ax.legend(title="Klasa")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(figures / "01_classes.png", dpi=180)
    plt.close()

    corr = X_dev.corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=75, ha="right", fontsize=8)
    ax.set_yticks(range(len(corr.columns)), corr.columns, fontsize=8)
    ax.set_title("Korelacje cech (development)")
    fig.colorbar(image, ax=ax, label="Współczynnik korelacji Pearsona")
    fig.tight_layout()
    fig.savefig(figures / "02_correlation.png", dpi=180)
    plt.close(fig)

    scaled_dev = StandardScaler().fit_transform(X_dev)
    pca = PCA(n_components=2, random_state=42)
    projection = pca.fit_transform(scaled_dev)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for label in range(3):
        mask = y_dev == label
        ax.scatter(projection[mask, 0], projection[mask, 1], label=f"Klasa {label}", alpha=0.8)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% wariancji)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% wariancji)")
    ax.set_title("PCA na próbkach development")
    ax.legend(title="Etykieta")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(figures / "03_pca.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(4, 4, figsize=(12, 10))
    standardized = pd.DataFrame(scaled_dev, columns=X.columns)
    for index, ax in enumerate(axes.flat):
        if index < len(standardized.columns):
            name = standardized.columns[index]
            ax.boxplot(standardized[name], orientation="vertical", showfliers=True)
            ax.set_title(name, fontsize=8)
            ax.set_ylabel("Wartość z-score", fontsize=7)
            ax.tick_params(axis="both", labelsize=7)
        else:
            ax.axis("off")
    fig.suptitle("Rozkłady cech development po standaryzacji (tylko wizualizacja)", y=1.01)
    fig.tight_layout()
    fig.savefig(figures / "04_feature_distributions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    top = ranking.head(15).sort_values("f1_macro_mean")
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(top["configuration"], top["f1_macro_mean"] * 100,
            xerr=top["f1_macro_sd_pp"], color="#4472C4", capsize=3)
    ax.set_xlabel("F1 macro CV [%]")
    ax.set_ylabel("Konfiguracja")
    ax.set_title("Top 15: średnie F1 macro i +/-1 SD")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures / "05_cv_ranking.png", dpi=180)
    plt.close(fig)

    metrics = test_results.iloc[0]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar(["Accuracy", "F1 macro"], [metrics["accuracy"] * 100, metrics["f1_macro"] * 100],
           color=["#4472C4", "#ED7D31"])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Wynik na teście [%]")
    ax.set_title(f"Zamrożony model: {winner}")
    ax.grid(axis="y", alpha=0.25)
    for index, value in enumerate([metrics["accuracy"], metrics["f1_macro"]]):
        ax.text(index, value * 100 + 1, f"{value * 100:.1f}%", ha="center")
    fig.tight_layout()
    fig.savefig(figures / "06_test_metrics.png", dpi=180)
    plt.close(fig)

    scale_summary = scaling.groupby(["model", "label", "scaled"], as_index=False)["f1_macro"].mean()
    model_order = list(dict.fromkeys(scale_summary["label"]))
    x = np.arange(len(model_order))
    width = 0.34
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for offset, scaled in enumerate((False, True)):
        values = [
            scale_summary.loc[
                (scale_summary["label"] == label) & (scale_summary["scaled"] == scaled),
                "f1_macro",
            ].iloc[0] * 100
            for label in model_order
        ]
        ax.bar(x + (offset - 0.5) * width, values, width,
               label="Ze skalowaniem" if scaled else "Bez skalowania")
    ax.set_xticks(x, model_order)
    ax.set_ylabel("Średnie F1 macro CV [%]")
    ax.set_title("Te same konfiguracje i foldy")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures / "07_scaling.png", dpi=180)
    plt.close(fig)

    cm_oof = confusion_matrix(oof["y_true"], oof["y_pred"], labels=[0, 1, 2])
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    image = ax.imshow(cm_oof, cmap="Blues")
    ax.set_xticks(range(3), CLASS_LABELS)
    ax.set_yticks(range(3), CLASS_LABELS)
    ax.set_xlabel("Klasa przewidziana")
    ax.set_ylabel("Klasa prawdziwa")
    ax.set_title("Macierz pomyłek OOF (n=284)")
    for (row, col), count in np.ndenumerate(cm_oof):
        ax.text(col, row, str(count), ha="center", va="center")
    fig.colorbar(image, ax=ax, label="Liczba predykcji")
    fig.tight_layout()
    fig.savefig(figures / "08_oof_confusion.png", dpi=180)
    plt.close(fig)

    cm_test = confusion_matrix(test["y_true"], test["y_pred"], labels=[0, 1, 2])
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    image = ax.imshow(cm_test, cmap="Oranges")
    ax.set_xticks(range(3), CLASS_LABELS)
    ax.set_yticks(range(3), CLASS_LABELS)
    ax.set_xlabel("Klasa przewidziana")
    ax.set_ylabel("Klasa prawdziwa")
    ax.set_title("Macierz pomyłek test (n=36)")
    for (row, col), count in np.ndenumerate(cm_test):
        ax.text(col, row, str(count), ha="center", va="center")
    fig.colorbar(image, ax=ax, label="Liczba probek")
    fig.tight_layout()
    fig.savefig(figures / "09_test_confusion.png", dpi=180)
    plt.close(fig)


def _format(value, digits: int = 3) -> str:
    if pd.isna(value):
        return "-"
    if isinstance(value, (float, np.floating)):
        return f"{value:.{digits}f}"
    return str(value)


def _grid_display(value: str) -> str:
    candidates = json.loads(value)
    return " | ".join(
        ", ".join(f"{key.removeprefix('model__')}={item}" for key, item in candidate.items())
        for candidate in candidates
    )


def _add_table(document, headers, rows, caption, font_size=8):
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Light Shading Accent 1"
    for index, text in enumerate(headers):
        table.rows[0].cells[index].text = str(text)
    for row in rows:
        cells = table.add_row().cells
        for index, value in enumerate(row):
            cells[index].text = str(value)
    for row in table.rows:
        for cell in row.cells:
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for paragraph in cell.paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(font_size)
    document.add_paragraph(f"Tabela {len(document.tables)}. {caption}", style="Caption")
    return table


def _add_figure(document, figures: Path, filename: str, number: int | None = None):
    document.add_picture(str(figures / filename), width=Inches(6.2))
    document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption = FIGURE_NAMES[filename]
    if number is not None:
        document.add_paragraph(f"Rysunek {number}. {caption}")


def _add_bullet(document, text: str):
    document.add_paragraph(text, style="List Bullet")


def build_report(
    results: Path,
    report_path: Path,
    author: str,
    index_no: str,
    instructor: str,
    repository: str,
    archive: str,
    publication_commit: str,
) -> Path:
    _save_figures(results, results / "figures")
    stats = _load_csv(results / "data_stats.csv")
    ranking = _load_csv(results / "ranking.csv")
    folds = _load_csv(results / "folds.csv")
    sd = folds.groupby("configuration")[
        ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    ].std(ddof=1).add_suffix("_sd").reset_index()
    ranking = ranking.drop(
        columns=[
            "accuracy_sd", "precision_macro_sd", "recall_macro_sd",
            "f1_macro_sd", "f1_macro_sd_pp",
        ],
        errors="ignore",
    ).merge(sd, on="configuration", validate="one_to_one")
    ranking["f1_macro_sd_pp"] = ranking["f1_macro_sd"] * 100
    ranking.to_csv(results / "ranking.csv", index=False)
    scaling = _load_csv(results / "scaling.csv")
    test_results = _load_csv(results / "test_results.csv")
    predictions = _load_csv(results / "predictions.csv")
    oof_predictions = predictions[predictions["partition"] == "OOF"].copy()
    configs = _load_csv(results / "configurations.csv")
    registry = _load_csv(results / "classifier_registry.csv")
    splits = _load_csv(results / "splits.csv")
    metadata = json.loads((results / "run_metadata.json").read_text(encoding="utf-8"))
    frozen = json.loads((results / "frozen_winner.json").read_text(encoding="utf-8"))
    winner = str(frozen["winner"])
    final = test_results.iloc[0]
    features = stats[stats["category"] == "feature"].copy()
    feature_rows = [
        [row.feature, *[_format(getattr(row, col)) for col in
                        ("mean", "std", "min", "max", "q1", "median", "q3")]]
        for row in features.itertuples(index=False)
    ]
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)
    doc.styles["Normal"].font.name = "Arial"
    doc.styles["Normal"].font.size = Pt(9)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("Turniej algorytmów uczenia maszynowego\nWine — porównanie klasyfikatorów")
    run.bold = True
    run.font.size = Pt(20)
    doc.add_paragraph()
    subtitle = doc.add_paragraph("Raport projektowy")
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.runs[0].font.size = Pt(16)
    doc.add_paragraph()
    for line in (
        f"Autor: {author}",
        f"Numer indeksu: {index_no}",
        f"Repozytorium: {repository}\nArchiwum: {archive}",
        f"Prowadzący: {instructor}",
        f"Data: {pd.Timestamp.now().date().isoformat()}",
    ):
        paragraph = doc.add_paragraph(line)
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()

    doc.add_heading("1. Dane i analiza wstępna", level=1)
    doc.add_paragraph(
        "Użyto zbioru sklearn.datasets.load_wine: 178 próbek, 13 numerycznych cech i 3 klasy "
        "(59, 71 i 48 obserwacji w całym zbiorze). Podział wykonano jeden raz przez "
        "train_test_split(test_size=0.2, stratify=y, random_state=42); development zawiera 142 "
        "próbki, a test 36. Statystyki, korelacje i PCA poniżej dotyczą wyłącznie development."
    )
    _add_table(
        doc,
        ["Cecha", "Średnia", "SD", "Min", "Max", "Q1", "Mediana", "Q3"],
        feature_rows,
        "Statystyki opisowe i kwartyle cech w części development.",
        font_size=7,
    )
    dev_counts = splits[splits["partition"] == "development"]["class"].value_counts().sort_index()
    test_counts = splits[splits["partition"] == "test"]["class"].value_counts().sort_index()
    _add_table(doc, ["Klasa", "Development", "Test"], [
        [label, int(dev_counts.get(label, 0)), int(test_counts.get(label, 0))]
        for label in range(3)
    ], "Liczebność klas w podziale development/test.")
    quality = stats[stats["category"] == "quality_development"].set_index("feature")["count"]
    doc.add_paragraph(
        f"Na development wykryto {int(quality['missing_values'])} braków oraz "
        f"{int(quality['duplicate_feature_rows'])} identycznych wierszy cech. Nie imputowano ani "
        "nie usuwano obserwacji, bo audyt development nie wykazał braków ani duplikatów; "
        "nie selekcjonowano cech, aby każdy model korzystał z tych samych 13 zmiennych."
    )
    doc.add_paragraph(
        "Cechy mają różne skale (np. proline ma wartości rzędu setek), co może dominować "
        "odległości. Modele wrażliwe na skalę otrzymują transformację wewnątrz Pipeline; drzewa "
        "jej nie wymagają. PCA służy tylko wizualizacji, nie jest wejściem klasyfikatorów."
    )
    _add_figure(doc, results / "figures", "01_classes.png", 1)
    doc.add_paragraph("Rysunek 1 pokazuje oczekiwane liczebności po stratyfikowanym podziale.")
    _add_figure(doc, results / "figures", "02_correlation.png", 2)
    doc.add_paragraph(
        "Rysunek 2 przedstawia korelacje cech, które wskazują współzmienność, "
        "ale nie dowodzą związków przyczynowych; "
        "silne korelacje motywują ostrożność w interpretacji wkładów pojedynczych cech."
    )
    _add_figure(doc, results / "figures", "03_pca.png", 3)
    doc.add_paragraph(
        "Rysunek 3 pokazuje projekcję dwóch składowych po standaryzacji development. "
        "Widoczne skupienia "
        "są ilustracją, a nie oceną modelu ani redukcją cech w protokole klasyfikacji."
    )

    doc.add_heading("2. Wizualizacje", level=1)
    visual_notes = [
        ("04_feature_distributions.png", 4,
         "Boxploty przedstawiają rozkłady po standaryzacji dla czytelnego wspólnego zakresu; "
         "pojedyncze punkty odstające nie uzasadniają automatycznego usuwania obserwacji."),
        ("05_cv_ranking.png", 5,
         "Średnie F1 macro z 10 zewnętrznych foldów uporządkowano malejąco; belki to +/-1 SD, "
         "a nie przedziały ufności ani test istotności."),
        ("06_test_metrics.png", 6,
         "Wykres przedstawia jednorazową ocenę zamrożonego przed testem modelu, bez użycia "
         "wyniku do zmiany rankingu."),
        ("07_scaling.png", 7,
         "Te same foldy i parametry porównują KNN k=5 oraz SVC RBF C=1 z gamma=scale; "
         "różnica obrazuje wrażliwość tych modeli na skalę cech."),
    ]
    for filename, number, explanation in visual_notes:
        _add_figure(doc, results / "figures", filename, number)
        doc.add_paragraph(
            f"Jak pokazuje rysunek {number}, {explanation[0].lower()}{explanation[1:]}"
        )

    doc.add_heading("3. Klasyfikatory i protokół", level=1)
    doc.add_paragraph(
        f"Zarejestrowano {len(registry)} klas API z all_estimators(): "
        f"{int((registry['status'] == 'Przetestowana').sum())} testowanych i "
        f"{int((registry['status'] == 'Poza rankingiem').sum())} wykluczonych z uzasadnieniem. "
        f"Uruchomiono {len(configs)} konfiguracji oraz {int(configs['candidate_count'].sum())} "
        "kandydatów w GridSearchCV."
    )
    doc.add_paragraph(
        "Wyłączono ClassifierChain i MultiOutputClassifier (wiele etykiet/zmiennych docelowych), "
        "FixedThresholdClassifier i TunedThresholdClassifierCV (progi binarne), a także "
        "LogisticRegressionCV i RidgeClassifierCV (wewnętrzny dobór hiperparametru dublowałby "
        "zewnętrzny GridSearchCV)."
    )
    config_rows = [
        [row.configuration, row.api_class, row.preprocessing, _grid_display(row.parameter_grid),
         int(row.candidate_count), str(row.rationale)]
        for row in configs.itertuples(index=False)
    ]
    _add_table(
        doc,
        ["Konfiguracja", "API", "Preprocessing", "Siatka parametrów", "N", "Uzasadnienie"],
        config_rows,
        "Konfiguracje klasyfikatorów i przeszukiwane siatki parametrów.",
        font_size=6,
    )
    doc.add_paragraph(
        "Protokół: development/test 80/20 ze stratyfikacją i seed=42; zewnętrzna "
        "RepeatedStratifiedKFold 5-fold x 2, seed=2026 (10 podziałów, trening 113/114, walidacja "
        "28/29); wewnętrzna StratifiedKFold 3-fold, shuffle=True, seed=2026, scoring=f1_macro. "
        "Ranking: średnie F1 macro malejąco, następnie accuracy malejąco, następnie nazwa "
        "alfabetycznie. Wybór zamrożono przed dotknięciem etykiet testowych."
    )
    doc.add_paragraph(
        f"Zamrożony wybór: {winner}. Czas zamrożenia: {frozen['frozen_at']}; commit Git: "
        f"{frozen['git_commit']}; SHA-256 pliku benchmark.py z chwili eksperymentu: "
        f"{frozen['benchmark_sha256']}. "
        "Następnie wykonano 5-fold GridSearchCV na 142 próbkach development, refit na całym "
        "development i jedną ocenę na 36 próbkach testowych. W preprocessing wszystkie skalery "
        "oraz dyskretyzacja są dopasowywane w Pipeline wewnątrz foldów; modele stacking/calibration "
        "mają pipeline'y wewnętrzne."
    )
    doc.add_paragraph(
        f"Commit publikacji kodu: {publication_commit}. Repozytorium Git utworzono po "
        "zamrożeniu wyboru i ocenie testowej, więc ten commit identyfikuje opublikowany stan "
        "projektu, a nie stan repozytorium w chwili zamrożenia."
    )
    doc.add_paragraph(
        f"Środowisko wykonania: Python {metadata['python']}, scikit-learn "
        f"{metadata['scikit_learn']}, NumPy {metadata['numpy']}, pandas {metadata['pandas']} "
        f"i matplotlib {metadata['matplotlib']}. scikit-learn 1.8.0 jest zgodny z rejestrem "
        "44 klas; lokalne wersje Pythona i pandas różnią się od środowiska wzorcowego "
        "(Python 3.12 / pandas 2.2.3), co zapisano jawnie i przypięto w requirements.txt."
    )

    doc.add_heading("4. Porównanie wyników", level=1)
    cv_rows = [
        [int(row["rank"]), row["configuration"], *[
            _format(row[col], 4) for col in
            ("accuracy_mean", "precision_macro_mean", "recall_macro_mean", "f1_macro_mean")
        ], _format(row["f1_macro_sd_pp"], 2)]
        for row in ranking.to_dict(orient="records")
    ]
    _add_table(
        doc,
        ["#", "Model", "Acc.", "Prec. macro", "Recall macro", "F1 macro", "SD F1 [pp]"],
        cv_rows,
        "Wyniki zewnętrznej walidacji krzyżowej: średnie z 10 foldów i SD z ddof=1.",
        font_size=7,
    )
    _add_table(doc, ["Model zamrożony przed testem", "Accuracy test", "Precision macro",
                     "Recall macro", "F1 macro", "N test"], [[
        winner, _format(final["accuracy"], 4), _format(final["precision_macro"], 4),
        _format(final["recall_macro"], 4), _format(final["f1_macro"], 4), int(final["test_samples"])
    ]], "Jednorazowy wynik zamrożonego modelu na zbiorze testowym.")
    doc.add_paragraph(
        "Accuracy to odsetek trafnych odpowiedzi; precision i recall macro są średnimi "
        "odpowiednich metryk klas z równymi wagami. F1 macro najpierw liczy F1 osobno dla każdej "
        "klasy, a potem je uśrednia, dlatego na ogół nie jest średnią harmoniczną precision macro "
        "i recall macro. Test ma tylko 36 próbek: jeden błąd zmienia accuracy o 2,78 pp. Foldy "
        "są współdzielone, a wybór maksimum z 42 konfiguracji powoduje selection bias; nie "
        "wyciągamy wniosków o istotności statystycznej."
    )

    doc.add_heading("5. Strojenie i wpływ skalowania", level=1)
    base_rows = [
        [row.configuration, _format(row.base_f1_macro_mean, 4),
         _format(row.f1_macro_mean, 4), _format(row.tuned_minus_base_pp, 2)]
        for row in ranking.itertuples(index=False)
    ]
    _add_table(
        doc,
        ["Konfiguracja", "Bazowe F1 CV", "Strojone F1 CV", "Zmiana [pp]"],
        base_rows,
        "Porównanie modeli bazowych i strojonych na tych samych foldach.",
        font_size=7,
    )
    scale_summary = scaling.groupby(["label", "scaled"])["f1_macro"].mean().unstack()
    scale_rows = []
    for model, row in scale_summary.iterrows():
        unscaled = row[False]
        scaled = row[True]
        scale_rows.append([model, _format(unscaled, 4), _format(scaled, 4),
                           _format((scaled - unscaled) * 100, 2)])
    _add_table(doc, ["Model", "Bez skalowania", "Ze skalowaniem", "Zmiana [pp]"],
               scale_rows, "Wpływ standaryzacji na KNN i SVC RBF przy tych samych foldach.")
    params = json.loads(str(final["best_params"]))
    _add_table(doc, ["Model", "Parametry końcowe", "Search + refit [s]", "Predykcja test [ms]"], [[
        winner, json.dumps(params, ensure_ascii=False), _format(final["final_search_seconds"], 2),
        _format(final["test_predict_ms"], 3)
    ]], "Końcowe parametry zwycięskiej konfiguracji i orientacyjne czasy.")
    doc.add_paragraph(
        "Strojenie nie gwarantuje poprawy: wewnętrzna walidacja na małych próbach jest zmienna, "
        "a ograniczona siatka może nie obejmować korzystnych ustawień. gamma='scale' w SVC "
        "zależy od wariancji cech wejściowych (wartości odwrotnej do liczby cech i wariancji "
        "danych); skalowanie zmienia te wariancje i zatem efektywną szerokość jądra. Czasy są "
        "orientacyjne i zależne od sprzętu; kolumna search+refit obejmuje strojenie finalne."
    )

    doc.add_heading("6. Przeuczenie i błędy", level=1)
    gap = folds.groupby("configuration", as_index=False).agg(
        train_f1=("train_f1_macro", "mean"),
        validation_f1=("f1_macro", "mean"),
    )
    gap["gap_pp"] = (gap["train_f1"] - gap["validation_f1"]) * 100
    gap = gap.sort_values("gap_pp", ascending=False)
    _add_table(doc, ["Model", "F1 trening", "F1 walidacja", "Luka [pp]"], [
        [r.configuration, _format(r.train_f1, 4), _format(r.validation_f1, 4), _format(r.gap_pp, 2)]
        for r in gap.itertuples(index=False)
    ], "Średnie F1 treningowe, walidacyjne i luka dla każdej konfiguracji.", font_size=7)
    _add_figure(doc, results / "figures", "08_oof_confusion.png", 8)
    doc.add_paragraph(
        "Rysunek 8 przedstawia macierz OOF. OOF składa się z 284 predykcji, "
        "bo każda z 142 próbek development trafia do walidacji "
        "dwukrotnie; obserwacje nie są niezależne. Liczebność per klasa w poniższej tabeli "
        "obejmuje oba przebiegi walidacji."
    )
    oof_precision, oof_recall, oof_f1, oof_support = precision_recall_fscore_support(
        oof_predictions["y_true"],
        oof_predictions["y_pred"],
        labels=[0, 1, 2],
        zero_division=0,
    )
    _add_table(doc, ["Klasa", "Precision OOF", "Recall OOF", "F1 OOF", "Liczba OOF"], [
        [label, _format(oof_precision[label], 4), _format(oof_recall[label], 4),
         _format(oof_f1[label], 4), int(oof_support[label])]
        for label in range(3)
    ], "Metryki per klasa dla 284 predykcji OOF z dwóch powtórzeń CV.")
    _add_figure(doc, results / "figures", "09_test_confusion.png", 9)
    doc.add_paragraph(
        "Rysunek 9 przedstawia macierz pomyłek na teście. Luka trening-walidacja "
        "jest jednym z sygnałów, a nie dowodem przeuczenia; wynik 100% "
        "na treningu sam w sobie nie przesądza o jakości. Pojedyncza pomyłka nie wskazuje "
        "przyczyny ani nie dowodzi błędnej etykiety."
    )
    test_mask = predictions["partition"] == "test"
    test_predictions = predictions[test_mask].copy()
    precision, recall, f1, support = precision_recall_fscore_support(
        test_predictions["y_true"], test_predictions["y_pred"], labels=[0, 1, 2], zero_division=0
    )
    _add_table(doc, ["Klasa", "Precision", "Recall", "F1", "Liczba testowa"], [
        [label, _format(precision[label], 4), _format(recall[label], 4),
         _format(f1[label], 4), int(support[label])]
        for label in range(3)
    ], "Metryki per klasa na zbiorze testowym.")
    errors = test_predictions[test_predictions["y_true"] != test_predictions["y_pred"]]
    _add_table(doc, ["sample_id", "Klasa prawdziwa", "Klasa przewidziana"], [
        [int(row.sample_id), int(row.y_true), int(row.y_pred)]
        for row in errors.itertuples(index=False)
    ] or [["Brak błędnych predykcji", "-", "-"]],
        "Błędne predykcje modelu na zbiorze testowym.")

    doc.add_heading("7. Wnioski i sprawozdanie", level=1)
    best = ranking.iloc[0]
    dummy = ranking[ranking["configuration"] == "Dummy"].iloc[0]
    knn = scale_summary.loc["KNN k=5, uniform"]
    svc = scale_summary.loc["SVC RBF C=1, gamma=scale"]
    winner_gap = gap[gap["configuration"] == winner].iloc[0]
    conclusions = [
        f"W przyjętym protokole najwyższe średnie CV F1 macro uzyskała konfiguracja {winner} "
        f"(F1={best['f1_macro_mean']:.3f}, SD={best['f1_macro_sd']:.3f}); jest to lider tego "
        "rankingu, nie globalny zwycięzca dla innych danych.",
        f"Dummy uzyskał F1 macro={dummy['f1_macro_mean']:.3f} i accuracy={dummy['accuracy_mean']:.3f}; "
        "accuracy może być mylące przy nierównych klasach, dlatego metryką główną jest macro F1.",
        f"Dla KNN zmiana standaryzacji wyniosła {(knn[True]-knn[False])*100:.2f} pp, "
        f"a dla SVC RBF {(svc[True]-svc[False])*100:.2f} pp; modele odległościowe i jądrowe "
        "wymagają jawnej kontroli skali.",
        f"Wybrana konfiguracja ma średnią lukę trening-walidacja "
        f"{winner_gap['gap_pp']:.2f} pp; należy ją interpretować razem ze zmiennością foldów "
        "i niezależnym wynikiem, nie jako samodzielny dowód przeuczenia.",
        "42 konfiguracje nie są 42 niezależnymi rodzinami algorytmów: warianty SVC, wrappery "
        "i wspólne foldy ograniczają niezależność porównań.",
        f"Test obejmuje 36 próbek i był oceniony raz po zamrożeniu wyboru; jedna pomyłka to "
        "2,78 pp accuracy. Ograniczenia obejmują jeden zbiór, jeden podział/seed, małe siatki, "
        "mały test i brak testów istotności.",
    ]
    for text in conclusions:
        _add_bullet(doc, text)
    _add_table(doc, ["Element", "Wartość"], [
        ["Python", metadata["python"]],
        ["scikit-learn", metadata["scikit_learn"]],
        ["NumPy", metadata["numpy"]],
        ["pandas", metadata["pandas"]],
        ["matplotlib", metadata["matplotlib"]],
        ["Procesor", "AMD Ryzen 5 3600, 6 rdzeni / 12 wątków"],
        ["Polecenia", ".\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt; "
         ".\\.venv\\Scripts\\python.exe benchmark.py --jobs 4; "
         ".\\.venv\\Scripts\\python.exe create_report.py"],
        ["Zamrożenie", frozen["frozen_at"]],
        ["Kod", frozen["benchmark_sha256"]],
    ], "Środowisko, sprzęt i komendy odtworzenia.")
    _add_table(doc, ["Plik / katalog", "Zawartość"], [
        ["benchmark.py", "Rejestr modeli, walidacja krzyżowa, strojenie i zapis wyników."],
        ["create_report.py", "Tabele, wykresy i generowanie raportu DOCX."],
        ["requirements.txt", "Przypięte wersje bibliotek Pythona."],
        ["results/*.csv", "Podziały, statystyki, konfiguracje, ranking, foldy, predykcje, skalowanie i wyniki testu."],
        ["results/*.json", "Metadane uruchomienia oraz zamrożony wybór zwycięzcy."],
        ["results/warnings.txt", "Ostrzeżenia z wykonania benchmarku."],
        ["results/figures/*.png", "Dziewięć wykresów wygenerowanych do raportu."],
        ["raport/Grochowski_Maciej - Turniej_Wine_Raport.docx", "Końcowy raport projektowy."],
    ], "Spis najważniejszych plików i artefaktów projektu.")
    doc.add_paragraph(
        "Struktura katalogów: w katalogu głównym Turniej_Wine/ znajdują się skrypty "
        "benchmark.py i create_report.py oraz README.md i requirements.txt. Katalog results/ "
        "zawiera CSV z podziałem, statystykami, rankingiem, wynikami foldów, predykcjami i "
        "ostrzeżeniami; results/figures/ przechowuje wygenerowane wykresy PNG. Katalog raport/ "
        "zawiera końcowy raport DOCX."
    )
    doc.add_paragraph(
        "Bibliografia: scikit-learn User Guide, Cross-validation: "
        "https://scikit-learn.org/stable/modules/cross_validation.html; "
        "Nested versus non-nested cross-validation: "
        "https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html; "
        "Pipeline: https://scikit-learn.org/stable/modules/compose.html#pipeline."
    )

    doc.add_heading(    "Aneks A. Pełny rejestr 44 klas API", level=1)
    _add_table(doc, ["Klasa API", "Status", "Konfiguracje", "Uzasadnienie"], [
        [r.api_class, r.status, int(r.configurations), r.justification]
        for r in registry.itertuples(index=False)
    ], "Pełny rejestr 44 klas API wraz ze statusem i uzasadnieniami.", font_size=6)
    doc.add_heading("Aneks B. Wyniki foldów", level=1)
    doc.add_paragraph(
        f"Kompletny plik results/folds.csv zawiera {len(folds)} wierszy "
        "(42 konfiguracje x 10 foldów), wybrane parametry oraz metryki. Poniżej przykład "
        "pierwszych trzech konfiguracji."
    )
    fold_excerpt = folds[folds["configuration"].isin(ranking.head(3)["configuration"])].head(12)
    _add_table(doc, ["Konfiguracja", "Powt.", "Fold", "F1 macro", "F1 trening", "Parametry"], [
        [r.configuration, int(r.repeat), int(r.fold), _format(r.f1_macro, 4),
         _format(r.train_f1_macro, 4), r.best_params]
        for r in fold_excerpt.itertuples(index=False)
    ], "Przykładowe wyniki per fold; pełne 420 wierszy znajdują się w results/folds.csv.",
        font_size=6)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(report_path)
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("raport/Grochowski_Maciej - Turniej_Wine_Raport.docx"),
    )
    parser.add_argument("--author", default="[uzupełnij: imię i nazwisko]")
    parser.add_argument("--index", default="[uzupełnij: numer indeksu]")
    parser.add_argument("--instructor", default="[uzupełnij: prowadzący]")
    parser.add_argument("--repository", default="[uzupełnij: link do repozytorium]")
    parser.add_argument("--archive", default="Turniej_Wine.zip")
    parser.add_argument("--publication-commit", default="[nie podano]")
    args = parser.parse_args()
    output = build_report(
        args.results,
        args.out,
        args.author,
        args.index,
        args.instructor,
        args.repository,
        args.archive,
        args.publication_commit,
    )
    print(f"Report written to {output.resolve()}")


if __name__ == "__main__":
    main()
