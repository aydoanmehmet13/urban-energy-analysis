# 🏙️ Cross-City Building Energy Efficiency & Carbon Risk Analysis (NYC vs. Chicago)

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)](https://nyc-chicago-energy.streamlit.app/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/XAI-SHAP-blueviolet)](https://shap.readthedocs.io/)
[![Type](https://img.shields.io/badge/Type-Academic%20Course%20Project-2ea44f)](#)

> 🔗 **Live Application (Streamlit Cloud):** [https://nyc-chicago-energy.streamlit.app/](https://nyc-chicago-energy.streamlit.app/)

This repository contains an **academic course project** developed in the scope of **urban data mining and machine learning**. Using official 2023 municipal building energy benchmarking datasets from **New York City (Local Law 84)** and **Chicago (Energy Benchmarking)**, the project predicts building **Site Energy Use Intensity (Site EUI, kWh/m²)** and high carbon-risk status via **leak-free, regularized physical models**, and investigates overfitting control, cross-city transfer learning (*Domain Shift*), SVM city fingerprinting, and SHAP explainable AI (XAI).

---

## 📊 Dataset & Methodology

* **Total Clean Buildings (2023):** `31,164` (`28,684` NYC | `2,480` Chicago)
* **High-Risk Threshold (Global Q75):** `279.5 kWh/m²`
* **Leak-Free Physical Features:** Post-consumption variables such as `energy_star_score` and `ghg_intensity` are strictly excluded; models rely solely on 4 core physical attributes:
  * `log_gfa_m2` — Log-transformed gross floor area
  * `building_age` — Building age (referenced to 2023)
  * `is_campus` — Multi-building / campus indicator
  * `property_group` — Standardized 9 property usage categories

---

## 🔬 Key Experimental Findings

### 1. Post-Regularization Within-City Benchmarks & Overfitting Audit
Tree and SVM hyperparameters were regularized to prevent memorization while maximizing out-of-sample performance:

| Task | City | Model | Train | Test | Gap |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **Regression ($R^2$)** | NYC | Ridge Regression | 0.0911 | 0.0905 | 0.0006 |
| **Regression ($R^2$)** | NYC | Random Forest | 0.1517 | **0.1349** | 0.0167 |
| **Regression ($R^2$)** | NYC | LightGBM | 0.1443 | **0.1380** | 0.0063 |
| **Classification (AUC)** | NYC | RBF SVC (Tuned) | 0.7001 | 0.6746 | 0.0255 |
| **Classification (AUC)** | NYC | Random Forest | 0.7207 | **0.7002** | 0.0204 |
| **Classification (AUC)** | NYC | LightGBM | 0.7132 | **0.7020** | 0.0112 |
| **Regression ($R^2$)** | Chicago | Ridge Regression | 0.2618 | 0.2473 | 0.0145 |
| **Regression ($R^2$)** | Chicago | Random Forest | 0.3391 | **0.2962** | 0.0430 |
| **Regression ($R^2$)** | Chicago | LightGBM | 0.2978 | 0.2404 | 0.0574 |
| **Classification (AUC)** | Chicago | RBF SVC (Tuned) | 0.7491 | 0.7187 | 0.0303 |
| **Classification (AUC)** | Chicago | Random Forest | 0.8021 | **0.7253** | 0.0768 |
| **Classification (AUC)** | Chicago | LightGBM | 0.7849 | **0.7263** | 0.0586 |

* **Finding:** Regularization boosted Random Forest test $R^2$ by over 50% in both cities (NYC: `0.1349`, Chicago: `0.2962`) and brought high-risk screening ROC-AUC to `0.700–0.726` while keeping Train–Test gaps tightly controlled.

### 2. Equal Sample Size Control Experiment (Domain Shift Asymmetry)
To isolate sample volume disparity (`28.6k` vs. `2.4k`) from structural diversity, the NYC training set was downsampled to match Chicago's exact training size (`N = 1,984`):

* **Finding:** Even under identical training sizes (`1,984` vs. `1,984`), **NYC → Chicago** transfer (`RF AUC: 0.660`) still substantially outperforms **Chicago → NYC** transfer (`0.568`). This confirms that transfer asymmetry is driven by NYC's broader building-stock diversity (notably, `Warehouse & Industrial` is absent from Chicago's 2023 dataset).

### 3. SVM City Fingerprint Analysis (NYC = 0 vs. Chicago = 1)
* **Finding:** Adding `Site EUI` to physical features raises RBF SVC city-classification `ROC-AUC` above `0.84`, confirming that NYC and Chicago are distinct both structurally and energetically.

---

## 🖥️ Web Application Features (`app.py`)

1. **🔮 Building Simulator:** Compares real-time Site EUI predictions, high-risk gauge charts, and estimated annual MWh differences for an identical physical building under regularized NYC vs. Chicago models.
2. **🗺️ Data Exploration & Dual Map (EDA):** Side-by-side interactive spatial maps with a shared `50–450 kWh/m²` color scale, category boxplots, construction-era trends, and CSV export.
3. **📊 Models, Overfitting & Transfer:** Displays SVM scaling experiments, within-city regression/classification benchmarks, the Train–Test Overfitting Audit table, 2×2 transfer heatmaps, equal-sample control results, and SVM city fingerprint outputs.
4. **🧠 SHAP & Policy Insights:** Presents city-specific SHAP feature importance, beeswarm plots, and data-driven municipal retrofit priorities.

---

## 👥 Project Team & Work Breakdown

| Team Member | GitHub | Responsibilities & Work Packages |
| :--- | :--- | :--- |
| **Mehmet Aydoğan** | [@aydoanmehmet13](https://github.com/aydoanmehmet13) | • Modeling architecture, training pipeline, and cross-city transfer experiments<br>• Equal-sample control, SVM city fingerprint, and SHAP explainability (XAI)<br>• Interactive Streamlit web interface (`app.py`) and cloud deployment |
| **Ali Eren Balıkçı** | [@alierenbalikci599-netizen](https://github.com/alierenbalikci599-netizen) | • NYC (LL84) and Chicago (2023) dataset cleaning, schema alignment, and EDA<br>• Model regularization, Train–Test overfitting audit, and dual-map comparison<br>• Statistical interpretation, urban energy policy insights, and academic reporting |

---

## 📁 Project Structure

```text
urban-energy-analysis/
├── app.py                  # 4-tab interactive Streamlit web application
├── requirements.txt        # Pinned dependencies (scikit-learn==1.6.1)
├── data/processed/         # Cleaned unified NYC & Chicago 2023 dataset
├── models/                 # 6 regularized pre-trained .joblib models (~9.1 MB total)
└── reports/
    ├── tables/             # Experimental benchmark, audit, and SHAP CSV tables
    └── figures/            # SVM fingerprint and SHAP beeswarm plots
```

---

## 🚀 Local Setup & Execution

```bash
git clone [https://github.com/aydoanmehmet13/urban-energy-analysis.git](https://github.com/aydoanmehmet13/urban-energy-analysis.git)
cd urban-energy-analysis
pip install -r requirements.txt
streamlit run app.py
```