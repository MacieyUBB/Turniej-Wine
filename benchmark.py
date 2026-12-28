"""Reproducible nested-CV benchmark for the scikit-learn Wine dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
import warnings
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_wine
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import Matern, RBF
from sklearn.linear_model import (
    LogisticRegression,
    PassiveAggressiveClassifier,
    Perceptron,
    RidgeClassifier,
    SGDClassifier,
)
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    train_test_split,
)
from sklearn.naive_bayes import BernoulliNB, CategoricalNB, ComplementNB, GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid, RadiusNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, MinMaxScaler, StandardScaler
from sklearn.semi_supervised import LabelPropagation, LabelSpreading, SelfTrainingClassifier
from sklearn.svm import LinearSVC, NuSVC, SVC
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier, OutputCodeClassifier
from sklearn.utils import all_estimators


SEED = 2026
SPLIT_SEED = 42
EXPECTED_CONFIGURATIONS = 42
EXPECTED_CANDIDATES = 160
EXPECTED_TESTED_APIS = 38
EXPECTED_API_CLASSES = 44
EXCLUDED_REASONS = {
    "ClassifierChain": "Klasyfikacja wieloetykietowa; Wine ma jedna etykiete.",
    "FixedThresholdClassifier": "Prog klasyfikacji binarnej; zbior Wine ma trzy klasy.",
    "LogisticRegressionCV": "Wewnetrzny dobor C; odpowiednik realizuje Pipeline z GridSearchCV.",
    "MultiOutputClassifier": "Wiele zmiennych docelowych; Wine ma jedna.",
    "RidgeClassifierCV": "Wewnetrzny dobor alpha; odpowiednik realizuje Pipeline z GridSearchCV.",
    "TunedThresholdClassifierCV": "Optymalizacja progu binarnego; zbior Wine ma trzy klasy.",
}


@dataclass(frozen=True)
class Config:
    name: str
    api: str
    preprocessing: str
    rationale: str
    grid: tuple[dict, ...]


def _grid(param: str, values: tuple) -> tuple[dict, ...]:
    return tuple({param: value} for value in values)


def _grid_pairs(param_a: str, values_a: tuple, param_b: str, values_b: tuple) -> tuple[dict, ...]:
    return tuple(
        {param_a: value_a, param_b: value_b}
        for value_a in values_a
        for value_b in values_b
    )


def _as_param_grid(candidates: tuple[dict, ...]) -> list[dict]:
    return [{name: [value] for name, value in candidate.items()} for candidate in candidates]


def _specs() -> list[Config]:
    return [
        Config("AdaBoost", "AdaBoostClassifier", "none", "Drzewo wzmacniane; porownanie zespolu z pojedynczym drzewem.",
              _grid("model__n_estimators", (25, 50, 100, 200))),
        Config("Bagging", "BaggingClassifier", "none", "Bootstrapowe zespoly estymatorow; seed ustalony.",
              _grid("model__n_estimators", (10, 25, 50, 100))),
        Config("BernoulliNB", "BernoulliNB", "standard", "Dydaktyczny wariant binarny; standaryzacja ustala prog binarizacji.",
              _grid("model__alpha", (0.1, 0.5, 1.0, 2.0))),
        Config("CalibratedLinearSVC", "CalibratedClassifierCV", "pipeline wewnetrzny", "Kalibracja LinearSVC; skalowanie jest wewnatrz estymatora kalibrujacego.",
              _grid("model__estimator__classifier__C", (0.01, 0.1, 1.0, 10.0))),
        Config("CategoricalNB", "CategoricalNB", "KBinsDiscretizer(5)", "Dyskretyzacja kwantylowa wewnatrz Pipeline; dydaktyczne zalozenie kategorii.",
              _grid("model__alpha", (0.1, 0.5, 1.0, 2.0))),
        Config("ComplementNB", "ComplementNB", "MinMaxScaler(clip=True)", "Nieujemne cechy; wariant Bayesa dla danych zliczeniowych.",
              _grid("model__alpha", (0.1, 0.5, 1.0, 2.0))),
        Config("DecisionTree", "DecisionTreeClassifier", "none", "Punkt odniesienia dla modeli drzewiastych; jawny seed.",
              _grid_pairs("model__max_depth", (2, 4, None), "model__min_samples_leaf", (1, 3))),
        Config("Dummy", "DummyClassifier", "none", "Punkt odniesienia bez uczenia relacji cecha-etykieta.",
              _grid("model__strategy", ("most_frequent", "prior", "uniform"))),
        Config("ExtraTree", "ExtraTreeClassifier", "none", "Pojedyncze drzewo z losowymi podzialami; jawny seed.",
              _grid("model__max_depth", (2, 4, None))),
        Config("ExtraTrees", "ExtraTreesClassifier", "none", "Zespol losowych drzew; liczba drzew ustalona.",
              _grid("model__max_features", ("sqrt", "log2", None, 0.8))),
        Config("GaussianNB", "GaussianNB", "standard", "GaussianNB na standaryzowanych cechach; warianty gladzenia.",
              _grid("model__var_smoothing", (1e-11, 1e-9, 1e-7, 1e-5))),
        Config("GaussianProcess", "GaussianProcessClassifier", "standard", "Jadro bez optymalizacji; porownanie trzech jader RBF/Matern.",
              _grid("model__kernel", (1.0 * RBF(0.5), 1.0 * RBF(1.0), 1.0 * Matern(1.0, nu=1.5)))),
        Config("GradientBoosting", "GradientBoostingClassifier", "none", "Boosting drzew; stala liczba iteracji, strojone tempo uczenia.",
              _grid("model__learning_rate", (0.03, 0.05, 0.1, 0.2))),
        Config("HistGradientBoosting", "HistGradientBoostingClassifier", "none", "Histogramowy boosting; porownanie tempa uczenia.",
              _grid("model__learning_rate", (0.03, 0.05, 0.1, 0.2))),
        Config("KNN", "KNeighborsClassifier", "standard", "Model odleglosciowy; siatka liczby sasiadow i wag.",
              _grid_pairs("model__n_neighbors", (3, 5, 9), "model__weights", ("uniform", "distance"))),
        Config("LabelPropagation", "LabelPropagation", "standard", "Model polnadzorowany na w pelni oznaczonych foldach; strojone gamma.",
              _grid("model__gamma", (5, 10, 20))),
        Config("LabelSpreading", "LabelSpreading", "standard", "Model polnadzorowany na w pelni oznaczonych foldach; strojone alpha.",
              _grid("model__alpha", (0.1, 0.2, 0.4))),
        Config("LDA", "LinearDiscriminantAnalysis", "standard", "Analiza dyskryminacyjna; ograniczone, poprawne kombinacje solvera i shrinkage.",
               (
                   {"model__solver": "svd"},
                   {"model__solver": "lsqr", "model__shrinkage": None},
                   {"model__solver": "lsqr", "model__shrinkage": "auto"},
                   {"model__solver": "lsqr", "model__shrinkage": 0.2},
               )),
        Config("LinearSVC", "LinearSVC", "standard", "Liniowa granica decyzyjna; regularizacja C.",
              _grid("model__C", (0.01, 0.1, 1.0, 10.0))),
        Config("LogisticRegression", "LogisticRegression", "standard", "Prosty, interpretowalny punkt odniesienia; regularizacja L2.",
              _grid("model__C", (0.01, 0.1, 1.0, 10.0))),
        Config("MLP", "MLPClassifier", "standard", "Wielowarstwowy perceptron z solverem lbfgs; architektura stala.",
              _grid("model__alpha", (1e-5, 1e-4, 1e-3, 1e-2))),
        Config("MultinomialNB", "MultinomialNB", "MinMaxScaler(clip=True)", "Nieujemne cechy w [0,1]; wariant dydaktyczny modelu zliczeniowego.",
              _grid("model__alpha", (0.1, 0.5, 1.0, 2.0))),
        Config("NearestCentroid", "NearestCentroid", "standard", "Klasyfikacja wedlug centroidow; opcjonalne progowanie cech.",
              _grid("model__shrink_threshold", (None, 0.1, 0.25))),
        Config("NuSVC_RBF", "NuSVC", "standard", "SVM RBF; wariant nu; wszystkie wartosci wykonalne dla foldow.",
              _grid("model__nu", (0.1, 0.25, 0.5, 0.75))),
        Config("OneVsOne", "OneVsOneClassifier", "pipeline w estymatorze bazowym", "Strategia jeden-na-jeden z liniowym SVM; preprocessing w bazowym Pipeline.",
              _grid("model__estimator__classifier__C", (0.01, 0.1, 1.0, 10.0))),
        Config("OneVsRest", "OneVsRestClassifier", "pipeline w estymatorze bazowym", "Strategia jeden-na-reszte z liniowym SVM; preprocessing w bazowym Pipeline.",
              _grid("model__estimator__classifier__C", (0.01, 0.1, 1.0, 10.0))),
        Config("OutputCode", "OutputCodeClassifier", "pipeline w estymatorze bazowym", "Kodowanie wyjsc z liniowym SVM; rozmiar kodu strojony.",
              _grid("model__code_size", (1.0, 1.5, 2.0))),
        Config("PassiveAggressive", "PassiveAggressiveClassifier", "standard", "Model online zachowany dla kompletnosci; ostrzezenie deprecation raportowane.",
              _grid("model__C", (0.01, 0.1, 1.0, 10.0))),
        Config("Perceptron", "Perceptron", "standard", "Liniowy model bazowy; sila regularyzacji alpha.",
              _grid("model__alpha", (1e-4, 1e-3, 1e-2))),
        Config("QDA", "QuadraticDiscriminantAnalysis", "standard", "Granice kwadratowe; reg_param ogranicza niestabilnosc kowariancji.",
              _grid("model__reg_param", (0.0, 0.1, 0.3))),
        Config("RadiusNeighbors", "RadiusNeighborsClassifier", "standard", "Model zasiegu; brak sasiadow obsluguje etykieta najczestsza z treningu.",
              _grid("model__radius", (1.0, 2.0, 3.0, 5.0))),
        Config("RandomForest", "RandomForestClassifier", "none", "Las losowy bez skalowania; strojenie glebokosci i lisci.",
              _grid_pairs("model__max_depth", (None, 5), "model__min_samples_leaf", (1, 3))),
        Config("RidgeClassifier", "RidgeClassifier", "standard", "Liniowy punkt odniesienia; regularizacja alpha.",
              _grid("model__alpha", (0.1, 1.0, 10.0, 100.0))),
        Config("SGD", "SGDClassifier", "standard", "Stochastyczny klasyfikator liniowy; funkcja straty ustalona.",
              _grid("model__alpha", (1e-5, 1e-4, 1e-3, 1e-2))),
        Config("SVC_RBF", "SVC", "standard", "SVM RBF; wspolna siatka C i gamma.",
              _grid_pairs("model__C", (0.1, 1.0, 10.0), "model__gamma", ("scale", 0.01))),
        Config("SelfTraining", "SelfTrainingClassifier", "pipeline w estymatorze bazowym", "Wszystkie etykiety sa dostepne; demonstracja API bez korzysci z danych nieetykietowanych.",
              _grid("model__threshold", (0.65, 0.75, 0.85))),
        Config("Stacking", "StackingClassifier", "pipeline w modelach bazowych", "Stacking z pipeline'ami bazowymi i logistycznym meta-estymatorem.",
              _grid("model__final_estimator__C", (0.01, 0.1, 1.0, 10.0))),
        Config("Voting", "VotingClassifier", "pipeline w modelach skladowych", "Glosowanie twarde/miekkie; skladowe maja pipeline.",
              (
                  {"model__voting": "hard", "model__weights": None},
                  {"model__voting": "hard", "model__weights": [2, 1]},
                  {"model__voting": "soft", "model__weights": None},
                  {"model__voting": "soft", "model__weights": [2, 1]},
              )),
        Config("SVC_linear", "SVC", "standard", "Wariant liniowego jadra SVC; osobna konfiguracja API SVC.",
              _grid("model__C", (0.1, 1.0, 10.0))),
        Config("SVC_poly", "SVC", "standard", "Wariant wielomianowego jadra SVC; stopien wielomianu.",
              _grid("model__degree", (2, 3, 4))),
        Config("SVC_sigmoid", "SVC", "standard", "Wariant sigmoidalnego jadra SVC; parametr C.",
              _grid("model__C", (0.1, 1.0, 10.0))),
        Config("NuSVC_linear", "NuSVC", "standard", "Wariant liniowego jadra NuSVC; parametr nu.",
              _grid("model__nu", (0.1, 0.3, 0.5))),
    ]


CONFIGS = _specs()


def _linear_base():
    return Pipeline([
        ("scale", StandardScaler()),
        ("classifier", LinearSVC(C=1.0, random_state=SEED, dual="auto", max_iter=5000)),
    ])


def _model(config: Config):
    key = config.name
    if key == "AdaBoost":
        return AdaBoostClassifier(n_estimators=50, learning_rate=1.0, random_state=SEED)
    if key == "Bagging":
        return BaggingClassifier(n_estimators=50, random_state=SEED, n_jobs=1)
    if key == "BernoulliNB":
        return BernoulliNB(alpha=1.0, binarize=0.0)
    if key == "CalibratedLinearSVC":
        return CalibratedClassifierCV(estimator=_linear_base(), method="sigmoid", cv=3)
    if key == "CategoricalNB":
        return CategoricalNB(alpha=1.0, min_categories=5)
    if key == "ComplementNB":
        return ComplementNB(alpha=1.0)
    if key == "DecisionTree":
        return DecisionTreeClassifier(random_state=SEED)
    if key == "Dummy":
        return DummyClassifier(strategy="prior", random_state=SEED)
    if key == "ExtraTree":
        return ExtraTreeClassifier(random_state=SEED)
    if key == "ExtraTrees":
        return ExtraTreesClassifier(n_estimators=200, random_state=SEED, n_jobs=1)
    if key == "GaussianNB":
        return GaussianNB()
    if key == "GaussianProcess":
        return GaussianProcessClassifier(kernel=1.0 * RBF(1.0), optimizer=None, random_state=SEED)
    if key == "GradientBoosting":
        return GradientBoostingClassifier(n_estimators=100, random_state=SEED)
    if key == "HistGradientBoosting":
        return HistGradientBoostingClassifier(max_iter=100, random_state=SEED)
    if key == "KNN":
        return KNeighborsClassifier(n_neighbors=5)
    if key == "LabelPropagation":
        return LabelPropagation(kernel="rbf", gamma=20)
    if key == "LabelSpreading":
        return LabelSpreading(kernel="rbf", gamma=20, alpha=0.2)
    if key == "LDA":
        return LinearDiscriminantAnalysis(solver="svd")
    if key == "LinearSVC":
        return LinearSVC(C=1.0, random_state=SEED, dual="auto", max_iter=5000)
    if key == "LogisticRegression":
        return LogisticRegression(C=1.0, max_iter=3000, random_state=SEED)
    if key == "MLP":
        return MLPClassifier(solver="lbfgs", hidden_layer_sizes=(50,), alpha=1e-4,
                             max_iter=1000, random_state=SEED)
    if key == "MultinomialNB":
        return MultinomialNB(alpha=1.0)
    if key == "NearestCentroid":
        return NearestCentroid()
    if key in ("NuSVC_RBF", "NuSVC_linear"):
        return NuSVC(nu=0.5, kernel="rbf" if key == "NuSVC_RBF" else "linear")
    if key == "OneVsOne":
        return OneVsOneClassifier(estimator=_linear_base(), n_jobs=1)
    if key == "OneVsRest":
        return OneVsRestClassifier(estimator=_linear_base(), n_jobs=1)
    if key == "OutputCode":
        return OutputCodeClassifier(estimator=_linear_base(), code_size=2.0, random_state=SEED)
    if key == "PassiveAggressive":
        return PassiveAggressiveClassifier(C=1.0, max_iter=2000, random_state=SEED, tol=1e-3)
    if key == "Perceptron":
        return Perceptron(alpha=1e-4, max_iter=2000, random_state=SEED, tol=1e-3)
    if key == "QDA":
        return QuadraticDiscriminantAnalysis()
    if key == "RadiusNeighbors":
        return RadiusNeighborsClassifier(radius=2.0, outlier_label="most_frequent")
    if key == "RandomForest":
        return RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1)
    if key == "RidgeClassifier":
        return RidgeClassifier(alpha=1.0)
    if key == "SGD":
        return SGDClassifier(loss="hinge", alpha=1e-4, max_iter=3000,
                             random_state=SEED, tol=1e-3)
    if key.startswith("SVC_"):
        kernel = {"SVC_RBF": "rbf", "SVC_linear": "linear",
                  "SVC_poly": "poly", "SVC_sigmoid": "sigmoid"}[key]
        return SVC(C=1.0, kernel=kernel, gamma="scale")
    if key == "SelfTraining":
        return SelfTrainingClassifier(
            estimator=Pipeline([
                ("scale", StandardScaler()),
                ("classifier", LogisticRegression(C=1.0, max_iter=3000, random_state=SEED)),
            ]),
            threshold=0.75,
        )
    if key == "Stacking":
        return StackingClassifier(
            estimators=[
                ("lr", Pipeline([("scale", StandardScaler()),
                                 ("classifier", LogisticRegression(max_iter=3000, random_state=SEED))])),
                ("svc", Pipeline([("scale", StandardScaler()),
                                 ("classifier", SVC(kernel="rbf", probability=True, random_state=SEED))])),
            ],
            final_estimator=LogisticRegression(max_iter=3000, random_state=SEED),
            cv=3,
            n_jobs=1,
        )
    if key == "Voting":
        return VotingClassifier(
            estimators=[
                ("lr", Pipeline([("scale", StandardScaler()),
                                 ("classifier", LogisticRegression(max_iter=3000, random_state=SEED))])),
                ("tree", DecisionTreeClassifier(max_depth=4, random_state=SEED)),
            ],
            voting="hard",
            n_jobs=1,
        )
    raise ValueError("No estimator factory for configuration: " + key)


def _preprocessor(name: str):
    if name == "standard":
        return StandardScaler()
    if name == "minmax":
        return MinMaxScaler(clip=True)
    if name.startswith("KBinsDiscretizer"):
        return KBinsDiscretizer(
            n_bins=5, encode="ordinal", strategy="quantile", subsample=None, random_state=SEED
        )
    return "passthrough"


def _pipeline(config: Config) -> Pipeline:
    prep = _preprocessor(config.preprocessing)
    return Pipeline([("prep", prep), ("model", _model(config))])


def _metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def _api_registry() -> pd.DataFrame:
    found = {name for name, _ in all_estimators(type_filter="classifier")}
    if len(found) != EXPECTED_API_CLASSES:
        raise RuntimeError(
            f"Expected {EXPECTED_API_CLASSES} classifier APIs; found {len(found)} "
            f"in scikit-learn {sklearn.__version__}."
        )
    tested_apis = {spec.api for spec in CONFIGS}
    if len(tested_apis) != EXPECTED_TESTED_APIS:
        raise RuntimeError(f"Expected {EXPECTED_TESTED_APIS} tested APIs; found {len(tested_apis)}.")
    if found != tested_apis | set(EXCLUDED_REASONS):
        raise RuntimeError("The installed classifier API list differs from the configured 44-class registry.")
    config_counts = Counter(spec.api for spec in CONFIGS)
    rows = []
    for name in sorted(found):
        if name in EXCLUDED_REASONS:
            status = "Poza rankingiem"
            reason = EXCLUDED_REASONS[name]
        else:
            status = "Przetestowana"
            matching = [spec.rationale for spec in CONFIGS if spec.api == name]
            reason = "; ".join(dict.fromkeys(matching)) or "--"
        rows.append({
            "api_class": name,
            "status": status,
            "configurations": config_counts.get(name, 0),
            "justification": reason,
        })
    return pd.DataFrame(rows)


def _validate_configs() -> None:
    names = [spec.name for spec in CONFIGS]
    if len(names) != EXPECTED_CONFIGURATIONS or len(set(names)) != EXPECTED_CONFIGURATIONS:
        raise RuntimeError(f"Expected {EXPECTED_CONFIGURATIONS} uniquely named configurations.")
    if sum(len(spec.grid) for spec in CONFIGS) != EXPECTED_CANDIDATES:
        raise RuntimeError(f"Expected {EXPECTED_CANDIDATES} total grid candidates.")


def _feature_stats(X_dev: pd.DataFrame, y_dev: np.ndarray, train_ids: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    stats = X_dev.describe(percentiles=[0.25, 0.5, 0.75]).T
    stats = stats.rename(columns={"mean": "mean", "std": "std", "min": "min", "max": "max",
                                  "25%": "q1", "50%": "median", "75%": "q3"})
    stats = stats[["mean", "std", "min", "max", "q1", "median", "q3"]]
    feature_stats = stats.reset_index(names="feature")
    records = []
    for row in feature_stats.to_dict(orient="records"):
        records.append({"category": "feature", **row})
    for label, count in zip(*np.unique(y_dev, return_counts=True)):
        records.append({"category": "development_class", "feature": str(int(label)), "count": int(count)})
    records.extend([
        {"category": "dataset", "feature": "development_samples", "count": int(len(y_dev))},
        {"category": "dataset", "feature": "development_features", "count": int(X_dev.shape[1])},
        {"category": "dataset", "feature": "classes", "count": int(len(np.unique(y_dev)))},
        {"category": "quality_development", "feature": "missing_values", "count": int(X_dev.isna().sum().sum())},
        {"category": "quality_development", "feature": "duplicate_feature_rows", "count": int(X_dev.duplicated().sum())},
    ])
    split_rows = pd.DataFrame({"sample_id": train_ids, "partition": "development"})
    return pd.DataFrame(records), split_rows


def _write_config_table(out: Path) -> None:
    pd.DataFrame([{
        "configuration": spec.name,
        "api_class": spec.api,
        "preprocessing": spec.preprocessing,
        "candidate_count": len(spec.grid),
        "parameter_grid": json.dumps(list(spec.grid), default=str, ensure_ascii=False),
        "rationale": spec.rationale,
    } for spec in CONFIGS]).to_csv(out / "configurations.csv", index=False)


def _smoke(out: Path, X_dev: pd.DataFrame, y_dev: np.ndarray) -> None:
    out.mkdir(parents=True, exist_ok=True)
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_dev, y_dev, test_size=0.2, stratify=y_dev, random_state=SEED
    )
    rows = []
    for spec in CONFIGS[:3]:
        estimator = _pipeline(spec)
        estimator.fit(X_train, y_train)
        prediction = estimator.predict(X_valid)
        rows.append({"configuration": spec.name, **_metrics(y_valid, prediction)})
    pd.DataFrame(rows).to_csv(out / "smoke_summary.csv", index=False)
    (out / "smoke.txt").write_text(
        f"Smoke test completed without using the held-out project test split.\n"
        f"Development-only split: {len(y_train)} train / {len(y_valid)} validation.\n",
        encoding="utf-8",
    )


def _scaling_experiment(X_dev, y_dev, outer_splits) -> pd.DataFrame:
    rows = []
    for key, label, model in (
        ("knn", "KNN k=5, uniform", KNeighborsClassifier(n_neighbors=5, weights="uniform")),
        ("svc_rbf", "SVC RBF C=1, gamma=scale", SVC(C=1.0, kernel="rbf", gamma="scale")),
    ):
        for fold_id, (train_idx, valid_idx) in enumerate(outer_splits, start=1):
            for scaled in (False, True):
                estimator = Pipeline([
                    ("prep", StandardScaler() if scaled else "passthrough"),
                    ("model", clone(model)),
                ])
                estimator.fit(X_dev.iloc[train_idx], y_dev[train_idx])
                prediction = estimator.predict(X_dev.iloc[valid_idx])
                rows.append({
                    "model": key,
                    "label": label,
                    "fold": fold_id,
                    "repeat": (fold_id - 1) // 5 + 1,
                    "scaled": scaled,
                    "f1_macro": f1_score(y_dev[valid_idx], prediction, average="macro"),
                })
    return pd.DataFrame(rows)


def _git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            check=False,
            encoding="utf-8",
        )
    except FileNotFoundError:
        return "not available: Git executable not found"
    if result.returncode != 0:
        if "not a git repository" in result.stderr.lower():
            return "not available: the workspace is not a Git repository"
        return f"not available: git rev-parse failed ({result.stderr.strip()})"
    commit = result.stdout.strip()
    if not commit:
        raise RuntimeError("git rev-parse HEAD returned an empty commit identifier.")
    return commit


def run(out: Path, jobs: int = 1, smoke: bool = False) -> None:
    _validate_configs()
    registry = _api_registry()
    dataset = load_wine(as_frame=True)
    X_all = dataset.data
    y_all = dataset.target.to_numpy()
    original_ids = np.arange(len(y_all))
    dev_ids, test_ids = train_test_split(
        original_ids, test_size=0.2, stratify=y_all, random_state=SPLIT_SEED
    )
    X_dev = X_all.iloc[dev_ids].reset_index(drop=True)
    y_dev = y_all[dev_ids]
    X_test = X_all.iloc[test_ids].reset_index(drop=True)
    y_test = y_all[test_ids]

    if smoke:
        _smoke(out, X_dev, y_dev)
        return

    out.mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    registry.to_csv(out / "classifier_registry.csv", index=False)
    _write_config_table(out)
    data_stats, split_frame = _feature_stats(X_dev, y_dev, dev_ids)
    data_stats.to_csv(out / "data_stats.csv", index=False)
    split_frame.to_csv(out / "splits.csv", index=False)

    outer_cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)
    outer_splits = list(outer_cv.split(X_dev, y_dev))
    if len(outer_splits) != 10:
        raise RuntimeError("The external CV must contain exactly 10 splits.")
    for train_idx, valid_idx in outer_splits:
        if len(train_idx) not in (113, 114) or len(valid_idx) not in (28, 29):
            raise RuntimeError("Unexpected external fold sizes.")

    folds = []
    oof_by_config: dict[str, list[dict]] = {spec.name: [] for spec in CONFIGS}
    warning_counts: Counter[tuple[str, str]] = Counter()
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for spec in CONFIGS:
            print(f"Benchmarking {spec.name} ({len(spec.grid)} candidates)", flush=True)
            for fold_index, (train_idx, valid_idx) in enumerate(outer_splits):
                X_train, X_valid = X_dev.iloc[train_idx], X_dev.iloc[valid_idx]
                y_train, y_valid = y_dev[train_idx], y_dev[valid_idx]
                baseline = clone(_pipeline(spec))
                baseline.fit(X_train, y_train)
                baseline_prediction = baseline.predict(X_valid)
                baseline_f1 = f1_score(y_valid, baseline_prediction, average="macro")

                search = GridSearchCV(
                    estimator=_pipeline(spec),
                    param_grid=_as_param_grid(spec.grid),
                    scoring="f1_macro",
                    cv=inner_cv,
                    n_jobs=jobs,
                    refit=True,
                    error_score="raise",
                    return_train_score=False,
                )
                search.fit(X_train, y_train)
                prediction = search.predict(X_valid)
                metrics = _metrics(y_valid, prediction)
                train_prediction = search.best_estimator_.predict(X_train)
                train_f1 = f1_score(y_train, train_prediction, average="macro")
                fold_num = fold_index % 5 + 1
                repeat_num = fold_index // 5 + 1
                row = {
                    "configuration": spec.name,
                    "api_class": spec.api,
                    "repeat": repeat_num,
                    "fold": fold_num,
                    "n_train": len(train_idx),
                    "n_validation": len(valid_idx),
                    "train_f1_macro": float(train_f1),
                    "base_f1_macro": float(baseline_f1),
                    "best_params": json.dumps(search.best_params_, default=str, ensure_ascii=False),
                    **metrics,
                }
                folds.append(row)
                for local_idx, true_label, predicted_label in zip(valid_idx, y_valid, prediction):
                    oof_by_config[spec.name].append({
                        "sample_id": int(dev_ids[local_idx]),
                        "partition": "OOF",
                        "repeat": repeat_num,
                        "fold": fold_num,
                        "y_true": int(true_label),
                        "y_pred": int(predicted_label),
                        "configuration": spec.name,
                    })
        for item in caught:
            warning_counts[(item.category.__name__, str(item.message))] += 1

    folds_df = pd.DataFrame(folds)
    if len(folds_df) != EXPECTED_CONFIGURATIONS * 10:
        raise RuntimeError(f"Expected 420 fold rows, found {len(folds_df)}.")
    folds_df.to_csv(out / "folds.csv", index=False)
    ranking = folds_df.groupby(["configuration", "api_class"], as_index=False).agg(
        accuracy_mean=("accuracy", "mean"),
        precision_macro_mean=("precision_macro", "mean"),
        recall_macro_mean=("recall_macro", "mean"),
        f1_macro_mean=("f1_macro", "mean"),
        f1_macro_sd=("f1_macro", "std"),
        base_f1_macro_mean=("base_f1_macro", "mean"),
        train_f1_macro_mean=("train_f1_macro", "mean"),
    )
    ranking["f1_macro_sd_pp"] = ranking["f1_macro_sd"] * 100
    ranking["tuned_minus_base_pp"] = (ranking["f1_macro_mean"] - ranking["base_f1_macro_mean"]) * 100
    ranking = ranking.sort_values(
        ["f1_macro_mean", "accuracy_mean", "configuration"],
        ascending=[False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
    ranking.to_csv(out / "ranking.csv", index=False)

    scaling = _scaling_experiment(X_dev, y_dev, outer_splits)
    scaling.to_csv(out / "scaling.csv", index=False)

    winner_name = str(ranking.iloc[0]["configuration"])
    winner = next(spec for spec in CONFIGS if spec.name == winner_name)
    benchmark_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    frozen = {
        "frozen_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "winner": winner_name,
        "ranking_rule": "mean external F1_macro descending, then mean accuracy descending, then configuration name ascending",
        "selection_data": "development only; 5-fold x 2 repeats, random_state=2026",
        "test_evaluation_started_after_freeze": True,
        "git_commit": _git_commit(),
        "benchmark_sha256": benchmark_hash,
        "scikit_learn": sklearn.__version__,
    }
    (out / "frozen_winner.json").write_text(
        json.dumps(frozen, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    winner_oof = oof_by_config[winner_name]
    if len(winner_oof) != 284 or len({row["sample_id"] for row in winner_oof}) != 142:
        raise RuntimeError("The selected model must have 284 OOF predictions for 142 development samples.")

    final_search = GridSearchCV(
        estimator=_pipeline(winner),
        param_grid=_as_param_grid(winner.grid),
        scoring="f1_macro",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
        n_jobs=jobs,
        refit=True,
        error_score="raise",
    )
    final_search_start = time.perf_counter()
    with warnings.catch_warnings(record=True) as final_warnings:
        warnings.simplefilter("always")
        final_search.fit(X_dev, y_dev)
    final_search_seconds = time.perf_counter() - final_search_start
    for item in final_warnings:
        warning_counts[(item.category.__name__, str(item.message))] += 1
    fitted_model = final_search.best_estimator_
    prediction_start = time.perf_counter()
    test_prediction = fitted_model.predict(X_test)
    prediction_ms = (time.perf_counter() - prediction_start) * 1000
    test_metrics = _metrics(y_test, test_prediction)
    final_row = {
        "configuration": winner_name,
        "rank": 1,
        **test_metrics,
        "best_params": json.dumps(final_search.best_params_, default=str, ensure_ascii=False),
        "development_samples": len(y_dev),
        "test_samples": len(y_test),
        "final_search_seconds": final_search_seconds,
        "test_predict_ms": prediction_ms,
        "test_evaluations": 1,
    }
    pd.DataFrame([final_row]).to_csv(out / "test_results.csv", index=False)

    report_predictions = list(winner_oof)
    for sample_id, true_label, predicted_label in zip(test_ids, y_test, test_prediction):
        report_predictions.append({
            "sample_id": int(sample_id),
            "partition": "test",
            "repeat": "",
            "fold": "",
            "y_true": int(true_label),
            "y_pred": int(predicted_label),
            "configuration": winner_name,
        })
    pd.DataFrame(report_predictions).to_csv(out / "predictions.csv", index=False)

    split_labels = pd.DataFrame({
        "sample_id": np.concatenate([dev_ids, test_ids]),
        "partition": ["development"] * len(dev_ids) + ["test"] * len(test_ids),
        "class": np.concatenate([y_dev, y_test]).astype(int),
    }).sort_values("sample_id")
    split_labels.to_csv(out / "splits.csv", index=False)
    for label, count in zip(*np.unique(y_test, return_counts=True)):
        data_stats.loc[len(data_stats)] = {
            "category": "test_class",
            "feature": str(int(label)),
            "count": int(count),
        }
    data_stats.loc[len(data_stats)] = {
        "category": "dataset",
        "feature": "test_samples",
        "count": int(len(y_test)),
    }
    data_stats.to_csv(out / "data_stats.csv", index=False)

    run_metadata = {
        **frozen,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "matplotlib": __import__("matplotlib").__version__,
        "development_samples": len(y_dev),
        "test_samples": len(y_test),
        "api_class_count": len(registry),
        "tested_api_count": int((registry["status"] == "Przetestowana").sum()),
        "configuration_count": len(CONFIGS),
        "candidate_count": sum(len(spec.grid) for spec in CONFIGS),
        "outer_cv": "RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=2026)",
        "inner_cv": "StratifiedKFold(n_splits=3, shuffle=True, random_state=2026)",
        "final_cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)",
        "jobs": jobs,
        "test_metrics": test_metrics,
    }
    (out / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    warning_lines = [
        f"{category}: {message} (occurrences: {count})"
        for (category, message), count in sorted(warning_counts.items())
    ]
    (out / "warnings.txt").write_text(
        "\n".join(warning_lines) + ("\n" if warning_lines else "No warnings recorded.\n"),
        encoding="utf-8",
    )
    print(f"Winner frozen before test: {winner_name}", flush=True)
    print(f"Test metrics: {test_metrics}", flush=True)
    print(f"Results saved to {out.resolve()}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1, help="Parallel GridSearchCV workers.")
    parser.add_argument("--out", type=Path, default=Path("results"), help="Output directory.")
    parser.add_argument("--smoke", action="store_true", help="Run three quick development-only fits.")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1.")
    run(args.out, args.jobs, args.smoke)


if __name__ == "__main__":
    main()
