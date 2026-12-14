"""
Customer Churn Prediction - B.Tech AI & Data Science mini project
Pipeline: data -> EDA -> preprocessing -> model comparison -> tuning -> evaluation -> save model
Uses only pandas / numpy / scikit-learn / matplotlib / seaborn.

To use the real IBM Telco dataset, put 'WA_Fn-UseC_-Telco-Customer-Churn.csv'
next to this file and set USE_SYNTHETIC = False.
"""
import warnings, os, joblib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                             roc_curve, precision_recall_curve, f1_score, ConfusionMatrixDisplay)
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")
RNG = 42
USE_SYNTHETIC = True
OUT = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(OUT, "images")
os.makedirs(IMG, exist_ok=True)
sns.set_theme(style="whitegrid")

# ---------------------------------------------------------------- 1. DATA
def make_synthetic(n=7000, seed=RNG):
    r = np.random.default_rng(seed)
    contract = r.choice(["Month-to-month", "One year", "Two year"], n, p=[.55, .25, .20])
    internet = r.choice(["DSL", "Fiber optic", "No"], n, p=[.35, .45, .20])
    tenure = np.clip(r.gamma(2.2, 14, n).astype(int), 1, 72)
    tenure = np.where(contract == "Two year", np.clip(tenure + 12, 1, 72), tenure)
    monthly = np.round(20 + (internet == "DSL") * 25 + (internet == "Fiber optic") * 55
                       + r.normal(0, 8, n), 2).clip(18, 120)
    df = pd.DataFrame({
        "customerID": [f"C{i:05d}" for i in range(n)],
        "gender": r.choice(["Male", "Female"], n),
        "SeniorCitizen": r.choice([0, 1], n, p=[.84, .16]),
        "Partner": r.choice(["Yes", "No"], n),
        "Dependents": r.choice(["Yes", "No"], n, p=[.3, .7]),
        "tenure": tenure,
        "PhoneService": r.choice(["Yes", "No"], n, p=[.9, .1]),
        "InternetService": internet,
        "OnlineSecurity": r.choice(["Yes", "No"], n),
        "TechSupport": r.choice(["Yes", "No"], n),
        "StreamingTV": r.choice(["Yes", "No"], n),
        "Contract": contract,
        "PaperlessBilling": r.choice(["Yes", "No"], n, p=[.6, .4]),
        "PaymentMethod": r.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n),
        "MonthlyCharges": monthly,
    })
    df["TotalCharges"] = np.round(df.tenure * df.MonthlyCharges * r.uniform(.95, 1.05, n), 2)
    z = (-1.2 + 1.3 * (contract == "Month-to-month") - 1.0 * (contract == "Two year")
         + 0.7 * (internet == "Fiber optic") - 0.035 * tenure + 0.012 * (monthly - 65)
         + 0.5 * (df.OnlineSecurity == "No") + 0.4 * (df.TechSupport == "No")
         + 0.5 * (df.PaymentMethod == "Electronic check") + 0.3 * df.SeniorCitizen
         + 0.2 * (df.PaperlessBilling == "Yes") + r.normal(0, .6, n))
    df["Churn"] = np.where(r.random(n) < 1 / (1 + np.exp(-z)), "Yes", "No")
    # a few missing values like the real dataset
    df.loc[r.choice(n, 15, replace=False), "TotalCharges"] = np.nan
    return df

if USE_SYNTHETIC:
    df = make_synthetic()
else:
    df = pd.read_csv(os.path.join(OUT, "WA_Fn-UseC_-Telco-Customer-Churn.csv"))
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

print("Shape:", df.shape)
print("Churn rate: %.1f%%" % (100 * (df.Churn == "Yes").mean()))
print("Missing:\n", df.isna().sum()[df.isna().sum() > 0])

# ---------------------------------------------------------------- 2. EDA
fig, ax = plt.subplots(2, 3, figsize=(16, 9))
sns.countplot(data=df, x="Churn", ax=ax[0, 0]); ax[0, 0].set_title("Class balance")
sns.countplot(data=df, x="Contract", hue="Churn", ax=ax[0, 1]); ax[0, 1].set_title("Churn by contract")
sns.countplot(data=df, x="InternetService", hue="Churn", ax=ax[0, 2]); ax[0, 2].set_title("Churn by internet service")
sns.histplot(data=df, x="tenure", hue="Churn", bins=30, kde=True, ax=ax[1, 0]); ax[1, 0].set_title("Tenure")
sns.boxplot(data=df, x="Churn", y="MonthlyCharges", ax=ax[1, 1]); ax[1, 1].set_title("Monthly charges")
sns.heatmap(df.select_dtypes("number").corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax[1, 2])
ax[1, 2].set_title("Correlation")
plt.tight_layout(); plt.savefig(f"{IMG}/01_eda.png", dpi=130); plt.close()

# ---------------------------------------------------------------- 3. PREPROCESSING
y = (df["Churn"] == "Yes").astype(int)
X = df.drop(columns=["Churn", "customerID"])
num_cols = X.select_dtypes("number").columns.tolist()
cat_cols = X.select_dtypes("object").columns.tolist()

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RNG)

# ---------------------------------------------------------------- 4. MODEL COMPARISON
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=RNG, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(random_state=RNG),
}
cv = StratifiedKFold(5, shuffle=True, random_state=RNG)
rows = []
for name, m in models.items():
    pipe = Pipeline([("pre", pre), ("clf", m)])
    auc = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc")
    f1 = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="f1")
    rows.append({"Model": name, "CV ROC-AUC": auc.mean(), "CV F1": f1.mean()})
cmp = pd.DataFrame(rows).sort_values("CV ROC-AUC", ascending=False)
print("\n=== Model comparison (5-fold CV) ===\n", cmp.round(4).to_string(index=False))
cmp.round(4).to_csv(f"{OUT}/model_comparison.csv", index=False)

# ---------------------------------------------------------------- 5. TUNING
best_name = cmp.iloc[0]["Model"]
grids = {
    "Logistic Regression": {"clf__C": [0.1, 1, 10]},
    "Random Forest": {"clf__max_depth": [6, 10, None], "clf__min_samples_leaf": [1, 5]},
    "Gradient Boosting": {"clf__n_estimators": [100, 200], "clf__learning_rate": [0.05, 0.1],
                          "clf__max_depth": [2, 3]},
}
gs = GridSearchCV(Pipeline([("pre", pre), ("clf", models[best_name])]), grids[best_name],
                  cv=cv, scoring="roc_auc", n_jobs=-1)
gs.fit(X_tr, y_tr)
best = gs.best_estimator_
print(f"\nBest: {best_name} | params: {gs.best_params_} | CV AUC: {gs.best_score_:.4f}")

# ---------------------------------------------------------------- 6. EVALUATION
proba = best.predict_proba(X_te)[:, 1]
# threshold tuned for F1 on churn class (business: catching churners matters)
p, r, t = precision_recall_curve(y_te, proba)
f1s = 2 * p * r / (p + r + 1e-9)
thr = float(t[np.argmax(f1s[:-1])])
pred = (proba >= thr).astype(int)
print(f"Chosen threshold: {thr:.2f}")
print("Test ROC-AUC: %.4f | F1: %.4f" % (roc_auc_score(y_te, proba), f1_score(y_te, pred)))
print(classification_report(y_te, pred, target_names=["Stay", "Churn"]))

fig, ax = plt.subplots(1, 3, figsize=(17, 5))
ConfusionMatrixDisplay(confusion_matrix(y_te, pred), display_labels=["Stay", "Churn"]).plot(ax=ax[0], cmap="Blues", colorbar=False)
ax[0].set_title("Confusion matrix")
fpr, tpr, _ = roc_curve(y_te, proba)
ax[1].plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_te, proba):.3f}"); ax[1].plot([0, 1], [0, 1], "--", c="gray")
ax[1].set_xlabel("FPR"); ax[1].set_ylabel("TPR"); ax[1].set_title("ROC curve"); ax[1].legend()
ax[2].plot(r, p); ax[2].set_xlabel("Recall"); ax[2].set_ylabel("Precision"); ax[2].set_title("Precision-Recall")
plt.tight_layout(); plt.savefig(f"{IMG}/02_evaluation.png", dpi=130); plt.close()

# feature importance (model-agnostic permutation importance on raw columns)
pi = permutation_importance(best, X_te, y_te, scoring="roc_auc", n_repeats=8, random_state=RNG, n_jobs=-1)
imp = pd.Series(pi.importances_mean, index=X.columns).sort_values()
plt.figure(figsize=(8, 6)); imp.plot.barh(color="steelblue")
plt.title("Permutation feature importance (drop in AUC)"); plt.tight_layout()
plt.savefig(f"{IMG}/03_feature_importance.png", dpi=130); plt.close()
print("\nTop churn drivers:\n", imp.sort_values(ascending=False).head(5).round(4).to_string())

# ---------------------------------------------------------------- 7. SAVE + PREDICT DEMO
joblib.dump({"model": best, "threshold": thr, "columns": X.columns.tolist()}, f"{OUT}/churn_model.joblib")

def predict_customer(record: dict):
    bundle = joblib.load(f"{OUT}/churn_model.joblib")
    prob = bundle["model"].predict_proba(pd.DataFrame([record])[bundle["columns"]])[0, 1]
    return prob, ("Will CHURN" if prob >= bundle["threshold"] else "Will STAY")

demo = X_te.iloc[0].to_dict()
print("\nDemo prediction:", predict_customer(demo), "| actual:", "Churn" if y_te.iloc[0] else "Stay")
