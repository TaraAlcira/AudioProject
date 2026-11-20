"""
Pairwise separability: Tara's 15-pair LightGBM matrix, with Sheylle's severity test and
age + sex baseline added.

For every pair of classes (CV speakers only, hold-out untouched):
  * AUC with all features                      -> how separable the two groups are
  * AUC with the severity axis removed         -> separable by TYPE, not just by how dysphonic
  * AUC of age + sex alone                     -> how much is demographics
  * top 5 TreeSHAP features of a model on all of that pair's speakers, with physiology group

Severity = PC1 of the normalised features, fitted on training speakers only; "removed" =
every feature residualised on it (Sheylle's step 5). Normalisation always uses the healthy
training speakers, also for patient-only pairs.

Usage:  python final/pairwise.py [--set Combined] [--repeats 3]
Outputs in final/outputs/pairwise/.
"""
import argparse
import warnings
from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from common import (CLASSES, HAVE_LGB, OUT, SEED, SHORT, SexNormaliser, cluster_representatives,  # noqa: E402
                    linear_shap, make_lgbm, phys_group, pretty, shap_values)
from final_model import feature_sets  # noqa: E402

warnings.filterwarnings("ignore")


class SeverityPrep:
    def fit(self, tr, ref, cols):
        self.cols = cols
        self.norm = SexNormaliser().fit(ref[cols], ref.sex)
        Z = self.norm.transform(tr[cols], tr.sex)
        self.med = Z.median().fillna(0)
        Z = Z.fillna(self.med)
        self.mu, self.sd = Z.mean(), Z.std().replace(0, 1).fillna(1)
        Z = (Z - self.mu) / self.sd
        self.pca = PCA(1).fit(Z.values)
        sev = self.pca.transform(Z.values)[:, 0]
        healthy = (tr.label == "healthy").values
        if healthy.any() and (~healthy).any():
            self.sign = 1.0 if sev[~healthy].mean() >= sev[healthy].mean() else -1.0
        else:   # patient-only pair: orient with the healthy reference
            href = self.pca.transform(((self.norm.transform(ref[cols], ref.sex).fillna(self.med)
                                        - self.mu) / self.sd).values)[:, 0]
            self.sign = 1.0 if sev.mean() >= href.mean() else -1.0
        sev = sev * self.sign
        self.sev_mean = sev.mean()
        sc = sev - self.sev_mean
        self.beta = (Z.values * sc[:, None]).sum(0) / (sc ** 2).sum()
        return self

    def transform(self, df):
        Z = ((self.norm.transform(df[self.cols], df.sex).fillna(self.med) - self.mu) / self.sd)
        sev = self.pca.transform(Z.values)[:, 0] * self.sign
        R = Z - np.outer(sev - self.sev_mean, self.beta)
        return Z, pd.DataFrame(R, index=Z.index, columns=Z.columns)


def auc(model, Xtr, ytr, Xte, yte, pos):
    model.fit(Xtr, ytr)
    p = model.predict_proba(Xte)[:, list(model.classes_).index(pos)]
    return roc_auc_score(yte == pos, p)


def heat(ax, M, names, title, vmin=0.5, vmax=0.9):
    im = ax.imshow(M, cmap="RdYlGn", vmin=vmin, vmax=vmax)
    n = len(names)
    for i in range(n):
        for j in range(n):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8.5)
    ax.set_xticks(range(n), names, rotation=40, ha="right", fontsize=9)
    ax.set_yticks(range(n), names, fontsize=9)
    ax.set_title(title, fontsize=10.5)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(OUT / "dataset.csv"))
    ap.add_argument("--out", default=str(OUT / "pairwise"))
    ap.add_argument("--set", default="Combined")
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data)
    cv = df[df.fold != 0].reset_index(drop=True)
    cols = feature_sets([c for c in df.columns if "__" in c])[args.set]
    healthy_all = cv[cv.label == "healthy"]
    print(f"Pairwise on '{args.set}' ({len(cols)} features), {len(cv)} CV speakers, "
          f"{args.repeats}x5-fold")

    rows = []
    for a, b in combinations(CLASSES, 2):
        d = cv[cv.label.isin([a, b])].reset_index(drop=True)
        res = {"full": [], "removed": [], "agesex": []}
        for r in range(args.repeats):
            sgkf = StratifiedGroupKFold(5, shuffle=True, random_state=SEED + r)
            for tr_i, te_i in sgkf.split(d, d.label + "_" + d.sex, groups=d.speaker_id):
                tr, te = d.iloc[tr_i], d.iloc[te_i]
                ref = healthy_all[~healthy_all.speaker_id.isin(te.speaker_id)]
                prep = SeverityPrep().fit(tr, ref, cols)
                Ztr, Rtr = prep.transform(tr)
                Zte, Rte = prep.transform(te)
                keep = cluster_representatives(Ztr, tr.label)[0]
                res["full"].append(auc(make_lgbm(), Ztr[keep], tr.label, Zte[keep], te.label, b))
                res["removed"].append(auc(make_lgbm(), Rtr[keep], tr.label, Rte[keep], te.label, b))
                A = lambda x: pd.DataFrame({"age": x.age.values, "m": (x.sex == "m").astype(int).values})  # noqa: E731
                res["agesex"].append(auc(make_lgbm(), A(tr), tr.label, A(te), te.label, b))

        # top features on all of this pair's speakers
        ref = healthy_all
        prep = SeverityPrep().fit(d, ref, cols)
        Z, _ = prep.transform(d)
        keep = cluster_representatives(Z, d.label)[0]
        m = make_lgbm().fit(Z[keep], d.label)
        sv = shap_values(m, Z[keep])[:, -1, :] if HAVE_LGB else linear_shap(Z[keep], d.label)[:, -1, :]
        imp = pd.Series(np.abs(sv).mean(0), index=keep).nlargest(5)
        rows.append({"class_a": a, "class_b": b, "n_a": int((d.label == a).sum()), "n_b": int((d.label == b).sum()),
                     "auc_full": np.mean(res["full"]), "auc_full_sd": np.std(res["full"]),
                     "auc_severity_removed": np.mean(res["removed"]), "auc_age_sex": np.mean(res["agesex"]),
                     "top_features": "; ".join(pretty(f) for f in imp.index),
                     "top_groups": "; ".join(phys_group(f) for f in imp.index)})
        r = rows[-1]
        print(f"  {SHORT[a]:13s} vs {SHORT[b]:13s} AUC {r['auc_full']:.3f}  severity removed "
              f"{r['auc_severity_removed']:.3f}  age+sex {r['auc_age_sex']:.3f}  | {pretty(imp.index[0])}")

    pw = pd.DataFrame(rows)
    pw["drop_without_severity"] = pw.auc_full - pw.auc_severity_removed
    pw["gain_over_age_sex"] = pw.auc_full - pw.auc_age_sex
    pw.round(3).to_csv(out / "pairwise_auc.csv", index=False)

    n = len(CLASSES)
    names = [SHORT[c] for c in CLASSES]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))
    for ax, col, ttl in zip(axes, ["auc_full", "auc_severity_removed", "auc_age_sex"],
                            ["All features", "Severity axis removed", "Age + sex only (baseline)"]):
        M = np.full((n, n), np.nan)
        for r in pw.itertuples():
            M[CLASSES.index(r.class_b), CLASSES.index(r.class_a)] = getattr(r, col)
        im = heat(ax, M, names, ttl)
    fig.colorbar(im, ax=axes, shrink=0.75, label="pairwise AUC (0.5 = indistinguishable)")
    fig.suptitle(f"Pairwise separability ({args.set}, LightGBM, speaker-grouped CV)", fontsize=12)
    fig.savefig(out / "pairwise_auc.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved in {out}")


if __name__ == "__main__":
    main()
