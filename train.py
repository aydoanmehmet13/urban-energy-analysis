import os
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, RobustScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.svm import LinearSVR, SVR, LinearSVC, SVC
from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier,
    HistGradientBoostingRegressor,
    HistGradientBoostingClassifier,
)
from sklearn.metrics import (
    r2_score,
    root_mean_squared_error,
    mean_absolute_error,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    balanced_accuracy_score,
    confusion_matrix,
)

warnings.filterwarnings("ignore")

try:
    from lightgbm import LGBMRegressor, LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

# ==============================================================================
# CONSTANTS & DIRECTORIES
# ==============================================================================
DATA_PATH = "data/processed/nyc_chicago_clean.csv"
MODELS_DIR = "models"
TABLES_DIR = "reports/tables"
FIGURES_DIR = "reports/figures"

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

NUM_COLS = ["log_gfa_m2", "building_age", "is_campus"]
CAT_COLS = ["property_group"]
FEATURES = NUM_COLS + CAT_COLS
TARGET_REG = "site_eui_kwh_m2"
TARGET_CLF = "high_risk_eui_global"
SEED = 42


def make_preprocessor(scaler=None):
    num_step = scaler if scaler is not None else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("num", num_step, NUM_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ],
        remainder="drop",
    )


def get_feature_names(fitted_preprocessor):
    ohe = fitted_preprocessor.named_transformers_["cat"]
    cat_names = [f"Type: {c}" for c in ohe.categories_[0]]
    return NUM_COLS + cat_names


def eval_reg(y_true, y_pred):
    return {
        "R2": round(float(r2_score(y_true, y_pred)), 4),
        "RMSE_kWh_m2": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "MAE_kWh_m2": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "Bias_kWh_m2": round(float(np.mean(y_pred - y_true)), 2),
    }


def eval_clf(y_true, y_pred, y_score):
    return {
        "F1_Score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_true, y_score)), 4),
    }


def score_from_model(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def main():
    print("1/7 Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    splits = {}
    for city in ["NYC", "Chicago"]:
        sub = df[df["city"] == city].copy()
        y_clf = sub[TARGET_CLF]
        idx_tr, idx_te = train_test_split(
            sub.index, test_size=0.2, random_state=SEED, stratify=y_clf
        )
        splits[city] = {
            "X_tr": df.loc[idx_tr, FEATURES],
            "X_te": df.loc[idx_te, FEATURES],
            "y_reg_tr": df.loc[idx_tr, TARGET_REG],
            "y_reg_te": df.loc[idx_te, TARGET_REG],
            "y_clf_tr": df.loc[idx_tr, TARGET_CLF],
            "y_clf_te": df.loc[idx_te, TARGET_CLF],
        }

    # --------------------------------------------------------------------------
    # 1) SVM FEATURE SCALING IMPACT EXPERIMENT
    # --------------------------------------------------------------------------
    print("2/7 Running SVM scaling impact experiment...")
    scaling_rows = []
    scalers = [
        ("Unscaled (Raw)", None),
        ("StandardScaler", StandardScaler()),
        ("RobustScaler", RobustScaler()),
    ]
    for city in ["Chicago", "NYC"]:
        sp = splits[city]
        if len(sp["X_tr"]) > 10000:
            X_tr_s, _, y_tr_s, _ = train_test_split(
                sp["X_tr"], sp["y_clf_tr"], train_size=10000,
                random_state=SEED, stratify=sp["y_clf_tr"]
            )
        else:
            X_tr_s, y_tr_s = sp["X_tr"], sp["y_clf_tr"]

        for sc_name, sc_obj in scalers:
            for m_name, clf in [
                ("Linear SVC", LinearSVC(class_weight="balanced", random_state=SEED, max_iter=3000)),
                ("RBF SVC", SVC(kernel="rbf", class_weight="balanced", random_state=SEED)),
            ]:
                pipe = Pipeline([("prep", make_preprocessor(sc_obj)), ("clf", clf)])
                pipe.fit(X_tr_s, y_tr_s)
                preds = pipe.predict(sp["X_te"])
                scores = score_from_model(pipe, sp["X_te"])
                metrics = eval_clf(sp["y_clf_te"], preds, scores)
                scaling_rows.append({
                    "City": city,
                    "Model": m_name,
                    "Scaling": sc_name,
                    "F1_Score": metrics["F1_Score"],
                    "ROC_AUC": metrics["ROC_AUC"],
                })
    pd.DataFrame(scaling_rows).to_csv(
        os.path.join(TABLES_DIR, "01_scaling_impact_svm.csv"), index=False
    )

    # --------------------------------------------------------------------------
    # 2) WITHIN-CITY REGRESSION & CLASSIFICATION MODELS
    # --------------------------------------------------------------------------
    print("3/7 Training within-city regression and classification models...")
    reg_rows, clf_rows = [], []
    trained_reg, trained_clf = {"NYC": {}, "Chicago": {}}, {"NYC": {}, "Chicago": {}}

    for city in ["NYC", "Chicago"]:
        sp = splits[city]
        n_tr = len(sp["X_tr"])

        gbm_reg = (
            LGBMRegressor(n_estimators=250, learning_rate=0.05, num_leaves=31, random_state=SEED, verbose=-1)
            if HAS_LGBM
            else HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, random_state=SEED)
        )
        reg_models = [
            ("Median Baseline", DummyRegressor(strategy="median"), None, False),
            ("Ridge Regression", Ridge(alpha=1.0), StandardScaler(), False),
            ("Linear SVR", LinearSVR(C=1.0, random_state=SEED, max_iter=5000), StandardScaler(), False),
            ("RBF SVR", SVR(kernel="rbf", C=10.0, epsilon=5.0), StandardScaler(), n_tr > 10000),
            ("Random Forest", RandomForestRegressor(n_estimators=250, min_samples_leaf=5, n_jobs=-1, random_state=SEED), None, False),
            ("LightGBM" if HAS_LGBM else "HistGBM", gbm_reg, None, False),
        ]

        for m_name, est, sc, subsample in reg_models:
            t0 = time.time()
            if subsample:
                X_fit, _, y_fit, _ = train_test_split(sp["X_tr"], sp["y_reg_tr"], train_size=10000, random_state=SEED)
                set_label = "Subsample (10000)"
            else:
                X_fit, y_fit = sp["X_tr"], sp["y_reg_tr"]
                set_label = f"Full ({n_tr})"

            pipe = Pipeline([("prep", make_preprocessor(sc)), ("reg", est)])
            pipe.fit(X_fit, y_fit)
            elapsed = round(time.time() - t0, 2)
            preds = pipe.predict(sp["X_te"])
            m = eval_reg(sp["y_reg_te"], preds)
            reg_rows.append({
                "City": city,
                "Model": m_name,
                "Training_Set": set_label,
                "R2": m["R2"],
                "RMSE_kWh_m2": m["RMSE_kWh_m2"],
                "MAE_kWh_m2": m["MAE_kWh_m2"],
                "Time_sec": elapsed,
            })
            trained_reg[city][m_name] = pipe

        gbm_clf = (
            LGBMClassifier(n_estimators=250, learning_rate=0.05, class_weight="balanced", random_state=SEED, verbose=-1)
            if HAS_LGBM
            else HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, class_weight="balanced", random_state=SEED)
        )
        clf_models = [
            ("Logistic Regression", LogisticRegression(class_weight="balanced", max_iter=1000), StandardScaler(), False),
            ("Linear SVC", LinearSVC(class_weight="balanced", random_state=SEED, max_iter=3000), StandardScaler(), False),
            ("RBF SVC (Tuned)", SVC(kernel="rbf", C=2.0, gamma="scale", class_weight="balanced", probability=True, random_state=SEED), RobustScaler(), n_tr > 12000),
            ("Random Forest", RandomForestClassifier(n_estimators=250, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=SEED), None, False),
            ("LightGBM" if HAS_LGBM else "HistGBM", gbm_clf, None, False),
        ]

        for m_name, est, sc, subsample in clf_models:
            t0 = time.time()
            if subsample:
                X_fit, _, y_fit, _ = train_test_split(
                    sp["X_tr"], sp["y_clf_tr"], train_size=12000,
                    random_state=SEED, stratify=sp["y_clf_tr"]
                )
            else:
                X_fit, y_fit = sp["X_tr"], sp["y_clf_tr"]

            pipe = Pipeline([("prep", make_preprocessor(sc)), ("clf", est)])
            pipe.fit(X_fit, y_fit)
            elapsed = round(time.time() - t0, 2)
            preds = pipe.predict(sp["X_te"])
            scores = score_from_model(pipe, sp["X_te"])
            m = eval_clf(sp["y_clf_te"], preds, scores)
            clf_rows.append({
                "City": city,
                "Model": m_name,
                **m,
                "Time_sec": elapsed,
            })
            trained_clf[city][m_name] = pipe

    pd.DataFrame(reg_rows).to_csv(os.path.join(TABLES_DIR, "02_within_city_regression.csv"), index=False)
    pd.DataFrame(clf_rows).to_csv(os.path.join(TABLES_DIR, "03_within_city_classification.csv"), index=False)

    joblib.dump(trained_reg["NYC"]["Random Forest"], os.path.join(MODELS_DIR, "nyc_rf_reg.joblib"), compress=3)
    joblib.dump(trained_clf["NYC"]["Random Forest"], os.path.join(MODELS_DIR, "nyc_rf_clf.joblib"), compress=3)
    joblib.dump(trained_clf["NYC"]["RBF SVC (Tuned)"], os.path.join(MODELS_DIR, "nyc_rbf_svc.joblib"), compress=3)
    joblib.dump(trained_reg["Chicago"]["Random Forest"], os.path.join(MODELS_DIR, "chicago_rf_reg.joblib"), compress=3)
    joblib.dump(trained_clf["Chicago"]["Random Forest"], os.path.join(MODELS_DIR, "chicago_rf_clf.joblib"), compress=3)
    joblib.dump(trained_clf["Chicago"]["RBF SVC (Tuned)"], os.path.join(MODELS_DIR, "chicago_rbf_svc.joblib"), compress=3)

    # --------------------------------------------------------------------------
    # 3) CROSS-CITY TRANSFER MATRICES (NYC <-> CHICAGO)
    # --------------------------------------------------------------------------
    print("4/7 Computing cross-city transfer matrices...")
    tr_reg_rows, tr_clf_rows = [], []
    for train_city in ["NYC", "Chicago"]:
        for test_city in ["NYC", "Chicago"]:
            X_te = splits[test_city]["X_te"]
            y_reg_te = splits[test_city]["y_reg_te"]
            y_clf_te = splits[test_city]["y_clf_te"]

            for m_name in ["Ridge Regression", "Random Forest"]:
                model = trained_reg[train_city][m_name]
                m = eval_reg(y_reg_te, model.predict(X_te))
                tr_reg_rows.append({"Model": m_name, "Train": train_city, "Test": test_city, **m})

            for m_name in ["RBF SVC (Tuned)", "Random Forest"]:
                model = trained_clf[train_city][m_name]
                preds = model.predict(X_te)
                scores = score_from_model(model, X_te)
                m = eval_clf(y_clf_te, preds, scores)
                tr_clf_rows.append({"Model": m_name, "Train": train_city, "Test": test_city, **m})

    pd.DataFrame(tr_reg_rows).to_csv(os.path.join(TABLES_DIR, "04_cross_city_regression.csv"), index=False)
    pd.DataFrame(tr_clf_rows).to_csv(os.path.join(TABLES_DIR, "05_cross_city_classification.csv"), index=False)

    # --------------------------------------------------------------------------
    # 4) EQUAL SAMPLE SIZE CONTROL EXPERIMENT (NYC 1,984 vs. CHICAGO 1,984)
    # --------------------------------------------------------------------------
    print("5/7 Running equal sample size control experiment (NYC 1,984 vs. Chicago 1,984)...")
    chi_n_tr = len(splits["Chicago"]["X_tr"])
    X_nyc_eq, _, y_reg_nyc_eq, _, y_clf_nyc_eq, _ = train_test_split(
        splits["NYC"]["X_tr"],
        splits["NYC"]["y_reg_tr"],
        splits["NYC"]["y_clf_tr"],
        train_size=chi_n_tr,
        random_state=SEED,
        stratify=splits["NYC"]["y_clf_tr"],
    )

    nyc_eq_rf_reg = Pipeline([
        ("prep", make_preprocessor(None)),
        ("reg", RandomForestRegressor(n_estimators=250, min_samples_leaf=5, n_jobs=-1, random_state=SEED)),
    ]).fit(X_nyc_eq, y_reg_nyc_eq)

    nyc_eq_rf_clf = Pipeline([
        ("prep", make_preprocessor(None)),
        ("clf", RandomForestClassifier(n_estimators=250, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=SEED)),
    ]).fit(X_nyc_eq, y_clf_nyc_eq)

    nyc_eq_rbf_svc = Pipeline([
        ("prep", make_preprocessor(RobustScaler())),
        ("clf", SVC(kernel="rbf", C=2.0, gamma="scale", class_weight="balanced", probability=True, random_state=SEED)),
    ]).fit(X_nyc_eq, y_clf_nyc_eq)

    eq_groups = [
        ("NYC (Full)", len(splits["NYC"]["X_tr"]), trained_reg["NYC"]["Random Forest"], trained_clf["NYC"]["Random Forest"], trained_clf["NYC"]["RBF SVC (Tuned)"]),
        ("NYC (Matched)", chi_n_tr, nyc_eq_rf_reg, nyc_eq_rf_clf, nyc_eq_rbf_svc),
        ("Chicago (Full)", chi_n_tr, trained_reg["Chicago"]["Random Forest"], trained_clf["Chicago"]["Random Forest"], trained_clf["Chicago"]["RBF SVC (Tuned)"]),
    ]

    eq_rows = []
    for g_label, n_fit, m_reg, m_rf_clf, m_svc in eq_groups:
        for test_city in ["NYC", "Chicago"]:
            X_te = splits[test_city]["X_te"]
            y_reg_te = splits[test_city]["y_reg_te"]
            y_clf_te = splits[test_city]["y_clf_te"]

            r2_val = eval_reg(y_reg_te, m_reg.predict(X_te))["R2"]
            rf_auc = eval_clf(y_clf_te, m_rf_clf.predict(X_te), score_from_model(m_rf_clf, X_te))["ROC_AUC"]
            svc_auc = eval_clf(y_clf_te, m_svc.predict(X_te), score_from_model(m_svc, X_te))["ROC_AUC"]
            eq_rows.append({
                "Training Group": g_label,
                "Train N": n_fit,
                "Test City": test_city,
                "RF_R2": r2_val,
                "RF_ROC_AUC": rf_auc,
                "RBF_SVC_ROC_AUC": svc_auc,
            })

    eq_df = pd.DataFrame(eq_rows)
    eq_df.to_csv(os.path.join(TABLES_DIR, "08_equal_sample_control.csv"), index=False)

    # --------------------------------------------------------------------------
    # 5) SVM CITY FINGERPRINT ANALYSIS (IMBALANCED + 1:1 BALANCED CONTROL)
    # --------------------------------------------------------------------------
    print("6/7 Running SVM city fingerprint analysis...")
    y_city = (df["city"] == "Chicago").astype(int)
    idx_tr, idx_te = train_test_split(df.index, test_size=0.2, random_state=SEED, stratify=y_city)

    fp_rows = []
    scenarios = [
        ("A: Physical Only", NUM_COLS, False),
        ("B: Physical + Site EUI", NUM_COLS + [TARGET_REG], False),
        ("C: Balanced 1:1 (Physical + EUI)", NUM_COLS + [TARGET_REG], True),
    ]

    last_lin_pipe, last_rbf_preds, last_y_te = None, None, None

    for sc_label, num_cols_sc, balanced_under in scenarios:
        tr_sub = df.loc[idx_tr].copy()
        te_sub = df.loc[idx_te].copy()

        if balanced_under:
            chi_tr = tr_sub[tr_sub["city"] == "Chicago"]
            nyc_tr = tr_sub[tr_sub["city"] == "NYC"].sample(n=len(chi_tr), random_state=SEED)
            tr_sub = pd.concat([chi_tr, nyc_tr])
            chi_te = te_sub[te_sub["city"] == "Chicago"]
            nyc_te = te_sub[te_sub["city"] == "NYC"].sample(n=len(chi_te), random_state=SEED)
            te_sub = pd.concat([chi_te, nyc_te])

        X_tr_fp = tr_sub[num_cols_sc + CAT_COLS]
        y_tr_fp = (tr_sub["city"] == "Chicago").astype(int)
        X_te_fp = te_sub[num_cols_sc + CAT_COLS]
        y_te_fp = (te_sub["city"] == "Chicago").astype(int)

        prep_fp = ColumnTransformer([
            ("num", StandardScaler(), num_cols_sc),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
        ])

        lin_pipe = Pipeline([
            ("prep", prep_fp),
            ("clf", LinearSVC(class_weight="balanced", random_state=SEED, max_iter=4000)),
        ])
        lin_pipe.fit(X_tr_fp, y_tr_fp)
        p_lin = lin_pipe.predict(X_te_fp)
        s_lin = lin_pipe.decision_function(X_te_fp)
        fp_rows.append({
            "Scenario": sc_label,
            "Model": "Linear SVC",
            "Balanced_Acc": round(float(balanced_accuracy_score(y_te_fp, p_lin)), 4),
            "Chicago_F1": round(float(f1_score(y_te_fp, p_lin)), 4),
            "ROC_AUC": round(float(roc_auc_score(y_te_fp, s_lin)), 4),
        })

        if len(X_tr_fp) > 12000:
            X_tr_rbf, _, y_tr_rbf, _ = train_test_split(
                X_tr_fp, y_tr_fp, train_size=12000, random_state=SEED, stratify=y_tr_fp
            )
        else:
            X_tr_rbf, y_tr_rbf = X_tr_fp, y_tr_fp

        rbf_pipe = Pipeline([
            ("prep", prep_fp),
            ("clf", SVC(kernel="rbf", class_weight="balanced", random_state=SEED)),
        ])
        rbf_pipe.fit(X_tr_rbf, y_tr_rbf)
        p_rbf = rbf_pipe.predict(X_te_fp)
        s_rbf = rbf_pipe.decision_function(X_te_fp)
        fp_rows.append({
            "Scenario": sc_label,
            "Model": "RBF SVC",
            "Balanced_Acc": round(float(balanced_accuracy_score(y_te_fp, p_rbf)), 4),
            "Chicago_F1": round(float(f1_score(y_te_fp, p_rbf)), 4),
            "ROC_AUC": round(float(roc_auc_score(y_te_fp, s_rbf)), 4),
        })

        if sc_label.startswith("B:"):
            last_lin_pipe = lin_pipe
            last_rbf_preds = p_rbf
            last_y_te = y_te_fp

    pd.DataFrame(fp_rows).to_csv(os.path.join(TABLES_DIR, "06_svm_city_fingerprint.csv"), index=False)

    if last_lin_pipe is not None:
        ohe = last_lin_pipe.named_steps["prep"].named_transformers_["cat"]
        feat_names = NUM_COLS + [TARGET_REG] + [f"Type: {c}" for c in ohe.categories_[0]]
        coefs = last_lin_pipe.named_steps["clf"].coef_[0]
        coef_df = pd.DataFrame({"Feature": feat_names, "w": coefs}).sort_values("w")

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
        colors = ["#d62728" if v > 0 else "#1f77b4" for v in coef_df["w"]]
        ax1.barh(coef_df["Feature"], coef_df["w"], color=colors)
        ax1.axvline(0, color="black", linewidth=0.8)
        ax1.set_title("SVM City Fingerprint — Linear SVC Weights\n(Blue = NYC | Red = Chicago)")
        ax1.set_xlabel("Decision Boundary Coefficient (w)")
        ax1.grid(axis="x", alpha=0.3)

        cm = confusion_matrix(last_y_te, last_rbf_preds)
        ax2.imshow(cm, cmap="OrRd")
        ax2.set_xticks([0, 1])
        ax2.set_yticks([0, 1])
        ax2.set_xticklabels(["Predicted: NYC", "Predicted: Chicago"])
        ax2.set_yticklabels(["Actual: NYC", "Actual: Chicago"])
        ax2.set_title("RBF SVC City Fingerprint Confusion Matrix (Scenario B)")
        for i in range(2):
            for j in range(2):
                ax2.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                         color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)

        plt.tight_layout()
        plt.savefig(os.path.join(FIGURES_DIR, "13_svm_city_fingerprint.png"), dpi=150)
        plt.close(fig)

    # --------------------------------------------------------------------------
    # 6) SHAP EXPLAINABILITY (XAI)
    # --------------------------------------------------------------------------
    print("7/7 Computing SHAP explainability analyses...")
    if HAS_SHAP:
        shap_means = {}
        for city, fname in [("NYC", "14_shap_beeswarm_nyc.png"), ("Chicago", "14_shap_beeswarm_chicago.png")]:
            pipe = trained_reg[city]["Random Forest"]
            prep = pipe.named_steps["prep"]
            rf = pipe.named_steps["reg"]

            X_sample = splits[city]["X_te"].sample(
                n=min(400, len(splits[city]["X_te"])), random_state=SEED
            )
            X_trans = prep.transform(X_sample)
            f_names = get_feature_names(prep)

            explainer = shap.TreeExplainer(rf)
            shap_vals = explainer.shap_values(X_trans)
            shap_means[city] = pd.Series(np.abs(shap_vals).mean(axis=0), index=f_names)

            plt.figure(figsize=(8, 5))
            shap.summary_plot(shap_vals, X_trans, feature_names=f_names, show=False, max_display=10)
            plt.title(f"{city} — SHAP Feature Impacts (Predicted Site EUI kWh/m²)")
            plt.tight_layout()
            plt.savefig(os.path.join(FIGURES_DIR, fname), dpi=150, bbox_inches="tight")
            plt.close()

        shap_df = pd.DataFrame(shap_means).fillna(0.0).round(2)
        shap_df.to_csv(os.path.join(TABLES_DIR, "07_shap_importance_nyc_vs_chicago.csv"))

    print("\n--- EQUAL SAMPLE SIZE CONTROL EXPERIMENT RESULTS ---")
    print(eq_df.to_string(index=False))
    print("\nCOMPLETED!")


if __name__ == "__main__":
    main()