"""Model tanımları ve hiperparametre arama uzayları.

Team Inertia - ENG345 dönem projesi (Modelleme paketi).
Tüm modellerde tekrarlanabilirlik için random_state=42 sabittir.
"""
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RANDOM_STATE = 42

# Hiperparametre arama uzayları (nested GroupKFold tuning için süre-verimli uzaylar)
PARAM_GRIDS = {
    "LogReg": {
        "clf__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0],
        "clf__class_weight": [None, "balanced"],
    },
    "RandomForest": {
        "n_estimators": [150, 300],
        "max_depth": [None, 12, 24],
        "min_samples_leaf": [1, 2, 5],
        "max_features": ["sqrt", "log2", 0.2],
    },
    "SVM": {
        "clf__C": [0.5, 1.0, 5.0, 10.0],
        "clf__gamma": ["scale", 0.01, 0.005],
        "clf__class_weight": [None, "balanced"],
    },
}


def build_model(name, **kwargs):
    """Verilen isim için standart (default) modeli oluşturur."""
    key = name.strip()
    if key == "Dummy":
        return DummyClassifier(strategy="most_frequent", **kwargs)
    if key == "LogReg":
        params = {"max_iter": 2000, "random_state": RANDOM_STATE}
        params.update(kwargs)
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(**params)),
        ])
    if key == "RandomForest":
        params = {
            "n_estimators": 300,
            "class_weight": "balanced",
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        }
        params.update(kwargs)
        return RandomForestClassifier(**params)
    if key in ("SVM", "SVC"):
        params = {
            "kernel": "rbf",
            "class_weight": "balanced",
            "random_state": RANDOM_STATE,
        }
        params.update(kwargs)
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(**params)),
        ])
    raise ValueError(f"Bilinmeyen model adı: {name!r}")


def get_param_grid(name):
    """Verilen model için hiperparametre arama uzayını döndürür."""
    key = "SVM" if name.strip() == "SVC" else name.strip()
    if key not in PARAM_GRIDS:
        raise ValueError(f"Arama uzayı tanımlı değil: {name!r}")
    return PARAM_GRIDS[key]

