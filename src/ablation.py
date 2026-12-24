
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, cross_val_predict

from features import ID_COLS, feature_group

ROOT = Path(__file__).resolve().parents[1]
data = pd.read_csv(ROOT / "data" / "processed" / "features.csv")
y, groups = data["surface"], data["group_id"]
cols = [c for c in data.columns if c not in ID_COLS]


def in_group(name):
    return [c for c in cols if feature_group(c) == name]


REMOVED = {
    "None (all features)": [],
    "Statistical": in_group("Statistical"),
    "Variation (jerk, zero-crossing)": in_group("Variation (jerk, zero-crossing)"),
    "Frequency (FFT)": in_group("Frequency (FFT)"),
    "Magnitude channels": [c for c in cols if "_mag__" in c],
    "Euler (roll/pitch variation)": in_group("Orientation variation"),
}


def score(features, cv):
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                random_state=42, n_jobs=-1)
    pred = cross_val_predict(rf, data[features], y, cv=cv, groups=groups)
    return accuracy_score(y, pred), f1_score(y, pred, average="macro")


rows, repeated = [], {}
for name, removed in REMOVED.items():
    keep = [c for c in cols if c not in removed]
    acc, f1 = score(keep, GroupKFold(n_splits=5))
    repeated[name] = np.array([score(keep, GroupKFold(5, shuffle=True, random_state=s))[1]
                               for s in range(10)])
    rows.append({"removed_group": name, "n_features": len(keep), "accuracy": acc, "macro_f1": f1})
    print(f"done: {name}", flush=True)

table = pd.DataFrame(rows)
table["delta_macro_f1"] = table["macro_f1"] - table["macro_f1"].iloc[0]
full = repeated["None (all features)"]
table["delta_10splits_mean"] = [(repeated[n] - full).mean() for n in REMOVED]
table["delta_10splits_std"] = [(repeated[n] - full).std(ddof=1) for n in REMOVED]
table = table.round(3)

out = ROOT / "reports" / "table5_ablation.csv"
table.to_csv(out, index=False)
print(table.to_string(index=False))
print("saved", out)
