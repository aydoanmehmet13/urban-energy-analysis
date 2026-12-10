import os
import time
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.svm import LinearSVR, SVR, LinearSVC, SVC
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from lightgbm import LGBMRegressor, LGBMClassifier

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. AYARLAR VE SIZINTISIZ ÖZELLİK TANIMLARI
# ==============================================================================
DATA_PATH = "data/processed/nyc_chicago_clean.csv"
MODELS_DIR = "models"
TABLES_DIR = "reports/tables"

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)

NUM_FEATURES = ["log_gfa_m2", "building_age", "is_campus"]
CAT_FEATURES = ["property_group"]
FEATURE_COLS = NUM_FEATURES + CAT_FEATURES

TARGET_REG = "site_eui_kwh_m2"
TARGET_CLF = "high_risk_eui_global"

# GridSearchCV ile bulunan optimal RBF SVC hiperparametreleri
BEST_RBF_PARAMS = {
    "NYC": {"C": 10.0, "gamma": 0.1},
    "Chicago": {"C": 1.0, "gamma": "scale"},
}


def build_preprocessor():
    """Sayısal sütunları ölçekler, kategorik bina tipini One-Hot kodlar."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
        ]
    )


def train_and_evaluate():
    df = pd.read_csv(DATA_PATH)

    reg_rows = []
    clf_rows = []
    audit_rows = []

    for city in ["NYC", "Chicago"]:
        sub = df[df["city"] == city].copy()

        # Stratified %80 Eğitim / %20 Test bölmesi
        X_tr, X_te, y_reg_tr, y_reg_te, y_clf_tr, y_clf_te = train_test_split(
            sub[FEATURE_COLS],
            sub[TARGET_REG],
            sub[TARGET_CLF],
            test_size=0.20,
            random_state=42,
            stratify=sub[TARGET_CLF],
        )

        # ----------------------------------------------------------------------
        # 2. REGRESYON MODELLERİ (Site EUI kWh/m² Tahmini)
        # ----------------------------------------------------------------------
        reg_models = {
            "Medyan Baseline": DummyRegressor(strategy="median"),
            "Ridge Regresyon": Ridge(alpha=1.0),
            "Linear SVR": LinearSVR(
                C=10.0, epsilon=5.0, max_iter=5000, dual="auto", random_state=42
            ),
            "RBF SVR": SVR(
                kernel="rbf", C=50.0, gamma="scale", epsilon=5.0, cache_size=1000
            ),
            "Random Forest": RandomForestRegressor(
                n_estimators=250,
                max_depth=8,
                min_samples_leaf=20,
                max_features=0.8,
                n_jobs=-1,
                random_state=42,
            ),
            "LightGBM": LGBMRegressor(
                n_estimators=150,
                learning_rate=0.03,
                max_depth=4,
                num_leaves=10,
                min_child_samples=40,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_alpha=1.0,
                reg_lambda=5.0,
                random_state=42,
                verbose=-1,
            ),
        }

        for name, model in reg_models.items():
            t0 = time.time()
            pipe = Pipeline([("prep", build_preprocessor()), ("reg", model)])

            # RBF SVR için büyük NYC verisinde stratified 10.000 alt örnekleme
            if name == "RBF SVR" and len(X_tr) > 10000:
                X_fit, _, y_fit, _ = train_test_split(
                    X_tr, y_reg_tr, train_size=10000, random_state=42, stratify=y_clf_tr
                )
                note = "Subsample (10000)"
            else:
                X_fit, y_fit = X_tr, y_reg_tr
                note = f"Tam ({len(X_tr)})"

            pipe.fit(X_fit, y_fit)
            pred_tr = pipe.predict(X_fit)
            pred_te = pipe.predict(X_te)
            elapsed = time.time() - t0

            r2_tr = r2_score(y_fit, pred_tr)
            r2_te = r2_score(y_reg_te, pred_te)

            reg_rows.append(
                {
                    "Şehir": city,
                    "Model": name,
                    "Eğitim_Seti": note,
                    "R2": round(r2_te, 4),
                    "RMSE_kWh_m2": round(np.sqrt(mean_squared_error(y_reg_te, pred_te)), 2),
                    "MAE_kWh_m2": round(mean_absolute_error(y_reg_te, pred_te), 2),
                    "Süre_sn": round(elapsed, 2),
                }
            )

            if name in ["Ridge Regresyon", "Random Forest", "LightGBM"]:
                audit_rows.append(
                    {
                        "Görev": "Regresyon (R2)",
                        "Şehir": city,
                        "Model": name,
                        "Train": round(r2_tr, 4),
                        "Test": round(r2_te, 4),
                        "Gap": round(r2_tr - r2_te, 4),
                    }
                )

            if name == "Random Forest":
                joblib.dump(pipe, os.path.join(MODELS_DIR, f"{city.lower()}_rf_reg.joblib"))

        # ----------------------------------------------------------------------
        # 3. SINIFLANDIRMA MODELLERİ (Yüksek Risk: Site EUI >= 279.5 kWh/m²)
        # ----------------------------------------------------------------------
        clf_models = {
            "Lojistik Regresyon": LogisticRegression(
                class_weight="balanced", max_iter=1000, random_state=42
            ),
            "Linear SVC": LinearSVC(
                C=1.0, class_weight="balanced", max_iter=5000, dual="auto", random_state=42
            ),
            "RBF SVC (Tuned)": SVC(
                kernel="rbf",
                C=BEST_RBF_PARAMS[city]["C"],
                gamma=BEST_RBF_PARAMS[city]["gamma"],
                class_weight="balanced",
                probability=True,
                cache_size=1000,
                random_state=42,
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=250,
                max_depth=8,
                min_samples_leaf=20,
                max_features=0.8,
                class_weight="balanced",
                n_jobs=-1,
                random_state=42,
            ),
            "LightGBM": LGBMClassifier(
                n_estimators=150,
                learning_rate=0.03,
                max_depth=4,
                num_leaves=10,
                min_child_samples=40,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_alpha=1.0,
                reg_lambda=5.0,
                class_weight="balanced",
                random_state=42,
                verbose=-1,
            ),
        }

        for name, model in clf_models.items():
            t0 = time.time()
            pipe = Pipeline([("prep", build_preprocessor()), ("clf", model)])

            # RBF SVC için büyük NYC verisinde stratified 8.000 alt örnekleme
            if name == "RBF SVC (Tuned)" and len(X_tr) > 8000:
                X_fit, _, y_fit, _ = train_test_split(
                    X_tr, y_clf_tr, train_size=8000, random_state=42, stratify=y_clf_tr
                )
            else:
                X_fit, y_fit = X_tr, y_clf_tr

            pipe.fit(X_fit, y_fit)
            pred_te = pipe.predict(X_te)

            score_tr = (
                pipe.predict_proba(X_fit)[:, 1]
                if hasattr(pipe, "predict_proba")
                else pipe.decision_function(X_fit)
            )
            score_te = (
                pipe.predict_proba(X_te)[:, 1]
                if hasattr(pipe, "predict_proba")
                else pipe.decision_function(X_te)
            )
            elapsed = time.time() - t0

            auc_tr = roc_auc_score(y_fit, score_tr)
            auc_te = roc_auc_score(y_clf_te, score_te)

            clf_rows.append(
                {
                    "Şehir": city,
                    "Model": name,
                    "F1_Score": round(f1_score(y_clf_te, pred_te), 4),
                    "Precision": round(precision_score(y_clf_te, pred_te, zero_division=0), 4),
                    "Recall": round(recall_score(y_clf_te, pred_te, zero_division=0), 4),
                    "ROC_AUC": round(auc_te, 4),
                    "Süre_sn": round(elapsed, 2),
                }
            )

            if name in ["RBF SVC (Tuned)", "Random Forest", "LightGBM"]:
                audit_rows.append(
                    {
                        "Görev": "Sınıflandırma (AUC)",
                        "Şehir": city,
                        "Model": name,
                        "Train": round(auc_tr, 4),
                        "Test": round(auc_te, 4),
                        "Gap": round(auc_tr - auc_te, 4),
                    }
                )

            if name == "Random Forest":
                joblib.dump(pipe, os.path.join(MODELS_DIR, f"{city.lower()}_rf_clf.joblib"))
            elif name == "RBF SVC (Tuned)":
                joblib.dump(pipe, os.path.join(MODELS_DIR, f"{city.lower()}_rbf_svc.joblib"))

    # ==========================================================================
    # 4. SONUÇ TABLOLARINI KAYDETME
    # ==========================================================================
    reg_df = pd.DataFrame(reg_rows)
    clf_df = pd.DataFrame(clf_rows)
    audit_df = pd.DataFrame(audit_rows)

    reg_df.to_csv(os.path.join(TABLES_DIR, "02_within_city_regression.csv"), index=False)
    clf_df.to_csv(os.path.join(TABLES_DIR, "03_within_city_classification.csv"), index=False)
    audit_df.to_csv(os.path.join(TABLES_DIR, "08_overfitting_audit.csv"), index=False)

    print("=== REGRESYON SONUÇLARI ===")
    print(reg_df.to_string(index=False))
    print("\n=== SINIFLANDIRMA SONUÇLARI ===")
    print(clf_df.to_string(index=False))
    print("\n=== OVERFITTING DENETİMİ (TRAIN vs. TEST) ===")
    print(audit_df.to_string(index=False))
    print("\nTüm modeller -> models/ | Tablolar -> reports/tables/ klasörüne kaydedildi.")


if _name_ == "_main_":
    train_and_evaluate()