"""Grup tabanlı değerlendirme, nested CV hiperparametre arama ve görselleştirme.

Team Inertia - ENG345 dönem projesi (Modelleme paketi).
Veri sızıntısını önlemek için tüm değerlendirmeler GroupKFold(groups=group_id) ile yapılır.
"""
import time
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    RandomizedSearchCV,
    cross_val_predict,
)

from src.models import RANDOM_STATE, build_model, get_param_grid


def evaluate(model, X, y, groups, n_splits=5):
    """Modeli GroupKFold ile değerlendirir: (accuracy, macro_f1, tahminler)."""
    cv = GroupKFold(n_splits=n_splits)
    preds = cross_val_predict(clone(model), X, y, cv=cv, groups=groups)
    acc = accuracy_score(y, preds)
    macro_f1 = f1_score(y, preds, average="macro")
    return float(acc), float(macro_f1), preds


def _format_params(params):
    """Pipeline ön eklerini (clf__) temizleyerek okunabilir parametre metni üretir."""
    cleaned = {k.replace("clf__", ""): v for k, v in params.items()}
    return ", ".join(f"{k}={v}" for k, v in cleaned.items())


def nested_tune_evaluate(
    model_name,
    X,
    y,
    groups,
    param_grid=None,
    outer_splits=5,
    inner_splits=3,
    search_type="grid",
    n_iter=30,
    scoring="f1_macro",
    random_state=RANDOM_STATE,
    n_jobs=-1,
):
    """Dış GroupKFold(5) + iç GroupKFold(3) ile yansız nested hiperparametre araması.

    Her dış katmanda yalnızca eğitim grupları üzerinde iç GroupKFold(3) ile en iyi
    hiperparametre seçilir ve görünmeyen dış test gruplarında tahmin yapılır.
    Ayrıca nihai model kaydı için tüm veri üzerinde GroupKFold(5) ile tek bir
    en iyi parametre seti ve eğitilmiş model döndürülür.
    """
    t0 = time.perf_counter()
    if param_grid is None:
        param_grid = get_param_grid(model_name)

    base_model = build_model(model_name)
    # RF kendi çoklu iş parçacığı (n_jobs=-1) ile çalıştığı için arama n_jobs=1 tutulur;
    # LogReg/SVM için threading backend kullanılır (loky/shm tıkanmasını önler).
    use_rf_threads = hasattr(base_model, "n_jobs")
    search_jobs = 1 if use_rf_threads else n_jobs

    X_arr = X.reset_index(drop=True) if hasattr(X, "reset_index") else X
    y_arr = np.asarray(y)
    g_arr = np.asarray(groups)

    outer_cv = GroupKFold(n_splits=outer_splits)
    oof_preds = np.empty(len(y_arr), dtype=object)
    fold_best_params = []
    fold_inner_scores = []

    from joblib import parallel_backend

    with parallel_backend("threading"):
        for fold_idx, (tr_idx, te_idx) in enumerate(outer_cv.split(X_arr, y_arr, g_arr), start=1):
            X_tr = X_arr.iloc[tr_idx] if hasattr(X_arr, "iloc") else X_arr[tr_idx]
            X_te = X_arr.iloc[te_idx] if hasattr(X_arr, "iloc") else X_arr[te_idx]
            y_tr, g_tr = y_arr[tr_idx], g_arr[tr_idx]

            inner_cv = GroupKFold(n_splits=inner_splits)
            if search_type == "random":
                search = RandomizedSearchCV(
                    estimator=clone(base_model),
                    param_distributions=param_grid,
                    n_iter=n_iter,
                    scoring=scoring,
                    cv=inner_cv,
                    n_jobs=search_jobs,
                    random_state=random_state + fold_idx,
                    refit=True,
                )
            else:
                search = GridSearchCV(
                    estimator=clone(base_model),
                    param_grid=param_grid,
                    scoring=scoring,
                    cv=inner_cv,
                    n_jobs=search_jobs,
                    refit=True,
                )

            search.fit(X_tr, y_tr, groups=g_tr)
            oof_preds[te_idx] = search.best_estimator_.predict(X_te)
            fold_best_params.append(search.best_params_)
            fold_inner_scores.append(float(search.best_score_))

        tuned_acc = float(accuracy_score(y_arr, oof_preds))
        tuned_f1 = float(f1_score(y_arr, oof_preds, average="macro"))

        # Nihai dağıtım modeli: tüm veri üzerinde GroupKFold(outer_splits) ile seçim + refit
        final_cv = GroupKFold(n_splits=outer_splits)
        if search_type == "random":
            final_search = RandomizedSearchCV(
                estimator=clone(base_model),
                param_distributions=param_grid,
                n_iter=n_iter,
                scoring=scoring,
                cv=final_cv,
                n_jobs=search_jobs,
                random_state=random_state,
                refit=True,
            )
        else:
            final_search = GridSearchCV(
                estimator=clone(base_model),
                param_grid=param_grid,
                scoring=scoring,
                cv=final_cv,
                n_jobs=search_jobs,
                refit=True,
            )
        final_search.fit(X_arr, y_arr, groups=g_arr)

    elapsed = time.perf_counter() - t0
    most_common_fold_params = Counter(
        tuple(sorted(p.items())) for p in fold_best_params
    ).most_common(1)[0][0]

    return {
        "model": model_name,
        "search_type": search_type,
        "searched_params": _format_params(param_grid),
        "selected_params": _format_params(final_search.best_params_),
        "final_best_params": final_search.best_params_,
        "most_common_fold_params": dict(most_common_fold_params),
        "fold_best_params": fold_best_params,
        "fold_inner_scores": fold_inner_scores,
        "tuned_accuracy": tuned_acc,
        "tuned_macro_f1": tuned_f1,
        "oof_preds": oof_preds,
        "best_estimator": final_search.best_estimator_,
        "elapsed_sec": elapsed,
    }


def plot_confusion_matrix(y_true, y_pred, title, save_path=None, figsize=(9, 8)):
    """Confusion matrix çizer ve isteğe bağlı olarak diske kaydeder."""
    fig, ax = plt.subplots(figsize=figsize)
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, xticks_rotation=45, ax=ax, colorbar=False
    )
    ax.set_title(title)
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=200)
    return fig, ax


def plot_feature_importance(
    importances,
    feature_names,
    top_n=15,
    title="Random Forest: Top 15 Feature Importances",
    save_path=None,
    figsize=(9, 6),
):
    """En yüksek öneme sahip ilk top_n özelliği yatay çubuk grafik olarak çizer."""
    importances = np.asarray(importances)
    idx = np.argsort(importances)[-top_n:]
    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.barh(np.asarray(feature_names)[idx], importances[idx], color="#2b6cb0")
    ax.set_xlabel("Gini Importance (Mean Decrease in Impurity)")
    ax.set_title(title)
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=8)
    ax.set_xlim(0, importances[idx].max() * 1.18)
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=200)
    return fig, ax

