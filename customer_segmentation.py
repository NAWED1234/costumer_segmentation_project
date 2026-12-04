"""
IT-503 ML Assignment: Customer Segmentation (K-Means + Hierarchical)
Run:  python customer_segmentation.py
- Agar 'online_retail_II.csv' (ya .xlsx) isi folder me hai to real UCI data use hoga.
- Nahi hai to synthetic data khud ban jayega (taaki code hamesha chale).
Outputs: ./results/ folder me plots + CSV + metrics.txt
"""
import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score,
                             confusion_matrix, accuracy_score, precision_score,
                             recall_score, f1_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from scipy.cluster.hierarchy import linkage, dendrogram

warnings.filterwarnings("ignore")
SEED = 42
rng = np.random.default_rng(SEED)
os.makedirs("results", exist_ok=True)
LOG = open("results/metrics.txt", "w")

def say(*a):
    s = " ".join(str(x) for x in a)
    print(s); LOG.write(s + "\n")

# ------------------------------------------------------------------
# STEP 1: DATA LOADING (real UCI file ya synthetic fallback)
# ------------------------------------------------------------------
def load_real():
    for f in ["online_retail_II.csv", "online_retail_II.xlsx"]:
        if os.path.exists(f):
            if f.endswith(".csv"):
                df = pd.read_csv(f, encoding="ISO-8859-1")
            else:  # xlsx has 2 sheets (2009-10, 2010-11)
                df = pd.concat(pd.read_excel(f, sheet_name=None).values())
            df = df.rename(columns={"Invoice": "InvoiceNo", "Customer ID": "CustomerID"})
            df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
            return df
    return None

def make_synthetic(n_cust=1500):
    """4 hidden customer types -> transactions over 2 years."""
    start = pd.Timestamp("2010-01-01"); end = pd.Timestamp("2011-12-09")
    days = (end - start).days
    types = {  # (share, n_invoices mean, basket mean, recency bias)
        "champ": (0.15, 25, 400, 0.0),
        "loyal": (0.30, 10, 150, 0.2),
        "risk":  (0.25, 6, 120, 0.6),
        "lost":  (0.30, 1.5, 60, 0.9)}
    rows, inv = [], 100000
    cid = 12000
    for t, (share, nf, basket, rb) in types.items():
        for _ in range(int(n_cust * share)):
            cid += 1
            n_inv = max(1, int(rng.poisson(nf)))
            last_day = int(days * (1 - rb * rng.uniform(0.3, 1.0)))
            last_day = max(last_day, 10)
            for _ in range(n_inv):
                d = start + pd.Timedelta(days=int(rng.integers(0, last_day)))
                inv += 1
                for _ in range(rng.integers(1, 6)):
                    q = int(rng.integers(1, 12))
                    p = max(0.5, rng.lognormal(np.log(basket / 20), 0.5))
                    rows.append((f"{inv}", f"S{rng.integers(1,800)}", q, d, round(p, 2),
                                 cid, "United Kingdom" if rng.random() < 0.9 else "France"))
                if rng.random() < 0.03:  # cancelled invoice
                    inv += 1
                    rows.append((f"C{inv}", "S1", -1, d, 5.0, cid, "United Kingdom"))
    return pd.DataFrame(rows, columns=["InvoiceNo", "StockCode", "Quantity",
                                       "InvoiceDate", "Price", "CustomerID", "Country"])

df = load_real()
if df is None:
    say("[INFO] Real dataset nahi mila -> synthetic data use ho raha hai.")
    df = make_synthetic()
else:
    say("[INFO] Real UCI Online Retail II data load hua:", df.shape)
df["InvoiceNo"] = df["InvoiceNo"].astype(str)

# ------------------------------------------------------------------
# STEP 2: CLEANING  (Section 6, step 1)
# ------------------------------------------------------------------
say("Raw rows:", len(df), "| missing CustomerID:", df["CustomerID"].isna().sum())
df = df.dropna(subset=["CustomerID"]).drop_duplicates()
df = df[df["Price"] > 0]
df["CustomerID"] = df["CustomerID"].astype(int)
df["Cancelled"] = df["InvoiceNo"].str.startswith("C")
sales = df[(~df["Cancelled"]) & (df["Quantity"] > 0)].copy()
sales["Amount"] = sales["Quantity"] * sales["Price"]
cancels = df[df["Cancelled"]]
say("Clean sales rows:", len(sales))

# ------------------------------------------------------------------
# STEP 3: TIME-BASED CUTOFF (leakage se bachne ke liye) + RFM
#   Features: cutoff se pehle ka data. Label: cutoff ke baad 6 month ka spend.
# ------------------------------------------------------------------
last_date = sales["InvoiceDate"].max()
cutoff = last_date - pd.DateOffset(months=6)
past = sales[sales["InvoiceDate"] <= cutoff]
future = sales[sales["InvoiceDate"] > cutoff]
snapshot = cutoff + pd.Timedelta(days=1)

g = past.groupby("CustomerID")
feat = pd.DataFrame({
    "Recency": (snapshot - g["InvoiceDate"].max()).dt.days,
    "Frequency": g["InvoiceNo"].nunique(),
    "Monetary": g["Amount"].sum(),
    "Products": g["StockCode"].nunique(),
    "UK": g["Country"].agg(lambda s: int((s == "United Kingdom").mean() > 0.5)),
})
feat["Basket"] = feat["Monetary"] / feat["Frequency"]
canc_n = cancels[cancels["InvoiceDate"] <= cutoff].groupby("CustomerID")["InvoiceNo"].nunique()
feat["ReturnRate"] = (canc_n.reindex(feat.index).fillna(0) /
                      (feat["Frequency"] + canc_n.reindex(feat.index).fillna(0)))
feat = feat.fillna(0)
say("Customers (feature table):", len(feat))
feat.describe().T.to_csv("results/table1_data_profile.csv")

# future spend -> business label "High-Value" (top 20%)
fut_spend = future.groupby("CustomerID")["Amount"].sum().reindex(feat.index).fillna(0)
thr = fut_spend.quantile(0.80)
y_hv = (fut_spend > thr).astype(int)
say("High-value threshold (future spend):", round(thr, 2), "| positives:", y_hv.sum())

# ------------------------------------------------------------------
# STEP 4: TRANSFORM (log, winsorize), SPLIT 80/20, SCALE, PCA
# ------------------------------------------------------------------
cols = ["Recency", "Frequency", "Monetary", "Basket", "Products", "ReturnRate", "UK"]
X = feat[cols].copy()
for c in ["Recency", "Frequency", "Monetary", "Basket", "Products"]:
    X[c] = X[c].clip(upper=X[c].quantile(0.99))
    X[c] = np.log1p(X[c])

# correlation filter |r|>0.9
corr = X.corr().abs()
drop = set()
for i, a in enumerate(cols):
    for b in cols[i + 1:]:
        if corr.loc[a, b] > 0.9 and b not in drop and a not in drop:
            drop.add(b)
use = [c for c in cols if c not in drop]
say("Correlation filter dropped:", drop or "none")
X = X[use]

X_tr, X_te, y_tr, y_te = train_test_split(X, y_hv, test_size=0.2, random_state=SEED, stratify=y_hv)
scaler = StandardScaler().fit(X_tr)            # sirf TRAIN pe fit
Z_tr, Z_te = scaler.transform(X_tr), scaler.transform(X_te)

pca_full = PCA().fit(Z_tr)
cum = np.cumsum(pca_full.explained_variance_ratio_)
n_comp = int(np.argmax(cum >= 0.85) + 1)
pca = PCA(n_components=max(n_comp, 2), random_state=SEED).fit(Z_tr)
P_tr, P_te = pca.transform(Z_tr), pca.transform(Z_te)
say("PCA components kept:", pca.n_components_, "| variance:", round(pca.explained_variance_ratio_.sum(), 3))

# ------------------------------------------------------------------
# STEP 5: CHOOSE k  (elbow + silhouette)
# ------------------------------------------------------------------
ks = range(2, 9)
wcss, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=SEED).fit(P_tr)
    wcss.append(km.inertia_); sil.append(silhouette_score(P_tr, km.labels_))
best_k = list(ks)[int(np.argmax(sil))]
K = 4 if abs(sil[2] - max(sil)) < 0.05 else best_k   # assignment me k=4; data bole to best_k
say("WCSS:", [round(w, 1) for w in wcss])
say("Silhouette:", [round(s, 3) for s in sil], "| best k by silhouette =", best_k, "| using K =", K)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(list(ks), wcss, "o-"); ax[0].axvline(K, ls="--", c="r")
ax[0].set(title="Elbow (WCSS vs k)", xlabel="k", ylabel="WCSS")
ax[1].plot(list(ks), sil, "s-g"); ax[1].axvline(K, ls="--", c="r")
ax[1].set(title="Silhouette vs k", xlabel="k", ylabel="score")
plt.tight_layout(); plt.savefig("results/fig1_elbow_silhouette.png", dpi=150); plt.close()

# ------------------------------------------------------------------
# STEP 6: FINAL MODELS: K-Means (primary) + Hierarchical Ward (validation)
# ------------------------------------------------------------------
km = KMeans(n_clusters=K, init="k-means++", n_init=10, random_state=SEED).fit(P_tr)
lab_tr = km.labels_
lab_te = km.predict(P_te)                      # hold-out: sirf nearest centroid
say("\n--- Internal metrics (train) ---")
say("Silhouette:", round(silhouette_score(P_tr, lab_tr), 4))
say("Davies-Bouldin (lower better):", round(davies_bouldin_score(P_tr, lab_tr), 4))
say("Calinski-Harabasz (higher better):", round(calinski_harabasz_score(P_tr, lab_tr), 2))
say("Hold-out silhouette:", round(silhouette_score(P_te, lab_te), 4))

# hierarchical on sample of 2000
idx = rng.choice(len(P_tr), size=min(2000, len(P_tr)), replace=False)
agg = AgglomerativeClustering(n_clusters=K, linkage="ward").fit(P_tr[idx])
ari_hk = adjusted_rand_score(lab_tr[idx], agg.labels_)
say("ARI (K-Means vs Ward on sample):", round(ari_hk, 4))

Zl = linkage(P_tr[idx[:200]], method="ward")
plt.figure(figsize=(10, 4)); dendrogram(Zl, truncate_mode="lastp", p=20, no_labels=True)
plt.title("Dendrogram (Ward, 200-customer sample)"); plt.tight_layout()
plt.savefig("results/fig2_dendrogram.png", dpi=150); plt.close()

# bootstrap stability (ARI)
aris = []
for b in range(10):
    bi = rng.choice(len(P_tr), len(P_tr), replace=True)
    kb = KMeans(K, n_init=5, random_state=b).fit(P_tr[bi])
    aris.append(adjusted_rand_score(lab_tr, kb.predict(P_tr)))
say("Bootstrap stability ARI mean:", round(np.mean(aris), 4), "+/-", round(np.std(aris), 4))

# PCA scatter
plt.figure(figsize=(6, 5))
plt.scatter(P_tr[:, 0], P_tr[:, 1], c=lab_tr, s=8, cmap="tab10")
c = km.cluster_centers_; plt.scatter(c[:, 0], c[:, 1], c="k", marker="X", s=150)
plt.title(f"K-Means clusters (k={K}) on PCA"); plt.xlabel("PC1"); plt.ylabel("PC2")
plt.tight_layout(); plt.savefig("results/fig3_clusters_pca.png", dpi=150); plt.close()

# ------------------------------------------------------------------
# STEP 7: SEGMENT PROFILE + NAMES (Section 12 table)
# ------------------------------------------------------------------
feat_tr = feat.loc[X_tr.index].copy(); feat_tr["Segment"] = lab_tr
prof = feat_tr.groupby("Segment")[["Recency", "Frequency", "Monetary", "Basket"]].mean().round(1)
prof["Size"] = feat_tr.groupby("Segment").size()
prof["FutureSpend"] = fut_spend.loc[X_tr.index].groupby(lab_tr).mean().round(1)
# auto naming by rank
rk = prof["Monetary"].rank(ascending=False) + prof["Recency"].rank(ascending=True)
order = rk.sort_values().index.tolist()
names = {}
base = ["Champions", "Loyal Regulars", "At-Risk", "Lost / One-time"]
for i, s in enumerate(order):
    names[s] = base[i] if i < len(base) else f"Segment-{s}"
prof["Name"] = prof.index.map(names)
say("\n--- Segment profile ---\n", prof.to_string())
prof.to_csv("results/table_segment_profile.csv")

# ------------------------------------------------------------------
# STEP 8: CONFUSION MATRIX (Champions -> High-Value) on HOLD-OUT
# ------------------------------------------------------------------
champ_id = [s for s, n in names.items() if n == "Champions"][0]
pred = (lab_te == champ_id).astype(int)
tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
say("\n--- Confusion matrix (hold-out) ---")
say(f"TP={tp} FP={fp} TN={tn} FN={fn}  N={len(y_te)}")
say("Accuracy   :", round(accuracy_score(y_te, pred), 4))
say("Precision  :", round(precision_score(y_te, pred), 4))
say("Recall     :", round(recall_score(y_te, pred), 4))
say("Specificity:", round(tn / (tn + fp), 4))
say("F1         :", round(f1_score(y_te, pred), 4))
say("All-negative baseline accuracy:", round(1 - y_te.mean(), 4), "(accuracy misleading!)")

# ROC: score = -distance to Champions centroid
d = np.linalg.norm(P_te - km.cluster_centers_[champ_id], axis=1)
auc = roc_auc_score(y_te, -d); fpr, tpr, _ = roc_curve(y_te, -d)
say("ROC-AUC (distance to Champions centroid):", round(auc, 4))
plt.figure(figsize=(5, 5)); plt.plot(fpr, tpr, label=f"AUC={auc:.2f}")
plt.plot([0, 1], [0, 1], "--", c="gray")
plt.scatter([1 - tn / (tn + fp)], [tp / (tp + fn)], c="r", zorder=5, label="operating point")
plt.xlabel("FPR"); plt.ylabel("TPR"); plt.legend(); plt.title("ROC")
plt.tight_layout(); plt.savefig("results/fig4_roc.png", dpi=150); plt.close()

# ------------------------------------------------------------------
# STEP 9: ENSEMBLE SURROGATE (Random Forest) + explainability
# ------------------------------------------------------------------
rf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1).fit(Z_tr, lab_tr)
rf_acc = rf.score(Z_te, lab_te)
say("\nRandom Forest surrogate accuracy (predict segment, hold-out):", round(rf_acc, 4))
imp = pd.Series(rf.feature_importances_, index=use).sort_values(ascending=False)
say("Feature importance:\n", imp.round(3).to_string())
imp.plot.barh(title="Feature importance (RF surrogate)"); plt.gca().invert_yaxis()
plt.tight_layout(); plt.savefig("results/fig5_importance.png", dpi=150); plt.close()
try:  # optional SHAP: pip install shap
    import shap
    ex = shap.TreeExplainer(rf)
    sv = ex.shap_values(Z_te[:200])
    shap.summary_plot(sv, Z_te[:200], feature_names=use, show=False)
    plt.savefig("results/fig6_shap.png", dpi=150, bbox_inches="tight"); plt.close()
    say("SHAP plot saved.")
except Exception as e:
    say("SHAP skipped (pip install shap karo):", type(e).__name__)

# ------------------------------------------------------------------
# STEP 10: GRADIENT DESCENT demo (Section 9: x=[2,6], mu0=0, eta=0.5)
# ------------------------------------------------------------------
x = np.array([2., 6.]); mu, eta = 0.0, 0.5
say("\n--- Gradient descent (hand-calc check) ---")
for it in range(3):
    J = ((mu - x) ** 2).sum() / (2 * len(x)); gr = (mu - x).mean()
    say(f"iter {it}: mu={mu:.3f}  J={J:.3f}  grad={gr:.3f}")
    mu -= eta * gr

# ------------------------------------------------------------------
# STEP 11: DEPLOYMENT: pipeline save + new customer scoring + drift (PSI)
# ------------------------------------------------------------------
import pickle
pipe = {"cols": use, "scaler": scaler, "pca": pca, "kmeans": km, "names": names}
pickle.dump(pipe, open("results/segmentation_pipeline.pkl", "wb"))

def score_customer(r, f, m, products, basket, ret, uk, p=pipe):
    """New customer ke RAW values do -> segment name milega."""
    raw = {"Recency": r, "Frequency": f, "Monetary": m, "Products": products,
           "Basket": basket, "ReturnRate": ret, "UK": uk}
    v = [np.log1p(raw[c]) if c not in ("ReturnRate", "UK") else raw[c] for c in p["cols"]]
    z = p["pca"].transform(p["scaler"].transform([v]))
    return p["names"][int(p["kmeans"].predict(z)[0])]

say("\nDemo new customer (R=5, F=20, M=8000):",
    score_customer(5, 20, 8000, 60, 400, 0.02, 1))
say("Demo new customer (R=400, F=1, M=40):",
    score_customer(400, 1, 40, 2, 40, 0.0, 1))

def psi(a, b, bins=10):
    q = np.quantile(a, np.linspace(0, 1, bins + 1)); q[0], q[-1] = -np.inf, np.inf
    pa = np.histogram(a, q)[0] / len(a) + 1e-6
    pb = np.histogram(b, q)[0] / len(b) + 1e-6
    return float(((pa - pb) * np.log(pa / pb)).sum())
say("PSI train vs hold-out (Monetary): ", round(psi(X_tr[use[2]] if len(use) > 2 else X_tr.iloc[:, 0], 
    X_te[use[2]] if len(use) > 2 else X_te.iloc[:, 0]), 4), "(<0.1 = stable)")

say("\nDONE. Saari files ./results/ me hain.")
LOG.close()
