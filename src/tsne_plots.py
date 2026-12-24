
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"
ID_COLS = ["series_id", "group_id", "surface"]

data = pd.read_csv(ROOT / "data" / "processed" / "features.csv")
Z = StandardScaler().fit_transform(data.drop(columns=ID_COLS))
xy = TSNE(n_components=2, perplexity=30, init="pca", random_state=42).fit_transform(Z)


def finish(fig, ax, name):
    ax.set(xlabel="t-SNE 1", ylabel="t-SNE 2")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=200)
    plt.close(fig)
    print("saved", FIG_DIR / name)


FIG_DIR.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(8, 5.5))
colors = plt.get_cmap("tab10")
for i, surface in enumerate(data["surface"].value_counts().index):
    m = (data["surface"] == surface).to_numpy()
    ax.scatter(xy[m, 0], xy[m, 1], s=5, color=colors(i), label=surface)
ax.legend(markerscale=2.5, fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
finish(fig, ax, "fig_tsne_surface.png")

fig, ax = plt.subplots(figsize=(6, 5.5))
codes = pd.factorize(data["group_id"])[0]
palette = np.array(plt.get_cmap("tab20").colors)
ax.scatter(xy[:, 0], xy[:, 1], s=5, color=palette[codes % 20])
finish(fig, ax, "fig_tsne_session.png")

from sklearn.neighbors import NearestNeighbors
for space, M in [("108 features", Z), ("t-SNE 2D", xy)]:
    nn = NearestNeighbors(n_neighbors=11).fit(M).kneighbors(M)[1][:, 1:]
    for col in ["group_id", "surface"]:
        v = data[col].to_numpy()
        share = (v[nn] == v[:, None]).mean()
        chance = (data[col].value_counts(normalize=True) ** 2).sum()
        print(f"{space}: neighbours with same {col}: {share:.1%} (chance {chance:.1%})")
