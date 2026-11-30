# 🏙️ Cross-City Building Energy Efficiency & Carbon Risk Analysis (NYC vs. Chicago)

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)](https://nyc-chicago-energy.streamlit.app/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipeline-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/XAI-SHAP-blueviolet)](https://shap.readthedocs.io/)
[![Type](https://img.shields.io/badge/Type-Academic%20Course%20Project-2ea44f)](#)

> 🔗 **Live Application (Streamlit Cloud):** [https://nyc-chicago-energy.streamlit.app/](https://nyc-chicago-energy.streamlit.app/)

This repository contains an **academic course project** developed in the scope of **urban data mining and machine learning**. Using official 2023 municipal building energy benchmarking datasets from **New York City (Local Law 84)** and **Chicago (Energy Benchmarking)**, the project predicts building **Site Energy Use Intensity (Site EUI, kWh/m²)** and high carbon-risk status via **leak-free physical models**, and investigates cross-city transfer learning (*Domain Shift*), SVM city fingerprinting, and SHAP explainable AI (XAI).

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

### 1. Equal Sample Size Control Experiment (NYC vs. Chicago Domain Shift)
To isolate the effect of dataset size disparity (28.6k vs. 2.4k) on cross-city generalization, the NYC training set was downsampled to match Chicago's exact training size (`N = 1,984`):

| Training Group | Train (N) | Test City | RF $R^2$ | RF ROC-AUC | RBF SVC ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **NYC (Full)** | 22,947 | NYC | 0.0856 | 0.6859 | 0.6822 |
| **NYC (Full)** | 22,947 | Chicago | **0.1829** | **0.6938** | **0.7132** |
| **NYC (Matched)** | 1,984 | NYC | 0.0684 | 0.6624 | 0.6615 |
| **NYC (Matched)** | 1,984 | Chicago | **0.0358** | **0.6601** | **0.6511** |
| **Chicago (Full)** | 1,984 | NYC | -0.0387 | 0.5677 | 0.6032 |
| **Chicago (Full)** | 1,984 | Chicago | 0.1944 | 0.7138 | 0.7113 |

* **Finding:** While NYC's larger sample volume boosts generalization, **NYC → Chicago** transfer still substantially outperforms **Chicago → NYC** even under identical sample sizes (`1,984` vs. `1,984`). This asymmetry is driven not merely by row count, but by NYC's broader structural diversity (notably, the `Warehouse & Industrial` class is absent from the Chicago dataset).

### 2. SVM City Fingerprint Analysis (NYC = 0 vs. Chicago = 1)

| Scenario | Model | Balanced Acc | Chicago F1 | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: |
| A: Physical Only | Linear SVC | 0.7067 | 0.2837 | 0.7935 |
| A: Physical Only | RBF SVC | 0.7591 | 0.2968 | 0.8173 |
| B: Physical + Site EUI | Linear SVC | 0.7134 | 0.2888 | 0.7981 |
| B: Physical + Site EUI | RBF SVC | 0.7760 | 0.3222 | **0.8413** |
| C: Balanced 1:1 (Physical + EUI) | Linear SVC | 0.7097 | 0.7067 | 0.7980 |
| C: Balanced 1:1 (Physical + EUI) | RBF SVC | 0.7732 | **0.7899** | 0.8303 |

* **Finding:** Adding `Site EUI` to physical features increases RBF SVC `ROC-AUC` from `0.8173` to `0.8413`, confirming that the two cities are distinct energetically as well as structurally. In the 1:1 balanced control experiment (Scenario C), `Chicago F1` jumps from `0.3222` to `0.7899`, verifying that the low F1 in Scenario B was purely an artifact of class imbalance.

---

## 🖥️ Web Application Features (`app.py`)

1. **🔮 Building Simulator:** Compares real-time Site EUI predictions, high-risk gauge charts, and estimated annual MWh differences for an identical physical building under NYC vs. Chicago models.
2. **🗺️ Data Exploration & Map (EDA):** Interactive spatial map with city/category filters, distribution boxplots, construction-era trends, and CSV export of filtered subsets.
3. **📊 Models & Cross-City Transfer:** Displays SVM scaling experiments, within-city regression/classification benchmarks, 2×2 transfer heatmaps, equal-sample control results, and city fingerprint metrics.
4. **🧠 SHAP & Policy Insights:** Presents city-specific SHAP feature importance, beeswarm plots, and data-driven retrofit prioritization for municipal policymakers.

---

## 👥 Project Team & Work Breakdown

This academic project was developed collaboratively through the following work packages:

| Team Member | GitHub | Responsibilities & Work Packages |
| :--- | :--- | :--- |
| **Mehmet Aydoğan** | [@aydoanmehmet13](https://github.com/aydoanmehmet13) | • Modeling architecture and development of the `train.py` ML pipeline<br>• Cross-city transfer learning, equal-sample control, and SVM city fingerprint experiments<br>• SHAP explainability (XAI) analyses<br>• Interactive Streamlit web interface (`app.py`) and cloud deployment |
| **Ali Eren Balıkçı** | [@alierenbalikci599-netizen](https://github.com/alierenbalikci599-netizen) | • Acquisition, cleaning, and schema alignment of NYC (LL84) and Chicago (2023) raw datasets<br>• Exploratory data analysis (EDA), outlier handling, and property category standardization<br>• Statistical interpretation and urban energy policy implications<br>• Academic reporting, methodology validation, and presentation preparation |

---

## 📁 Project Structure

```text
urban-energy-analysis/
├── app.py                  # 4-tab interactive Streamlit web application
├── train.py                # 7-step model training, control experiments, and SHAP pipeline
├── requirements.txt        # Cloud and local environment dependencies
├── data/processed/         # Cleaned unified NYC & Chicago 2023 dataset
├── models/                 # 6 compressed pre-trained .joblib models
└── reports/
    ├── tables/             # 8 experimental result CSV tables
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

To reproduce all models and report tables from scratch:
```bash
python train.py
```