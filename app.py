import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# PAGE CONFIGURATION & CONSTANTS
# ==============================================================================
st.set_page_config(
    page_title="NYC vs. Chicago | Urban Building Energy & Carbon Analysis",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

DATA_PATH = "data/processed/nyc_chicago_clean.csv"
MODELS_DIR = "models"
TABLES_DIR = "reports/tables"
FIGURES_DIR = "reports/figures"

RISK_THRESHOLD = 279.5
REF_YEAR = 2023
CITY_COLORS = {"NYC": "#1f77b4", "Chicago": "#d62728"}

PROPERTY_GROUPS = [
    "Multifamily Housing",
    "Office",
    "K-12 School",
    "Retail & Food",
    "Hotel",
    "Higher Education",
    "Healthcare & Lab",
    "Warehouse & Industrial",
    "Other / Mixed"
]

# ==============================================================================
# CACHED DATA & MODEL LOADERS
# ==============================================================================
@st.cache_data
def load_clean_data():
    if not os.path.exists(DATA_PATH):
        return None
    return pd.read_csv(DATA_PATH)


def localize_table(df_in):
    """Normalizes Turkish column names and labels from precomputed CSVs to English."""
    if df_in is None:
        return None
    out = df_in.copy()

    col_map = {
        "Görev": "Task",
        "Şehir": "City",
        "Ölçekleme": "Scaling",
        "Eğitim": "Train",
        "Test": "Test",
        "Eğitim_Seti": "Training Set",
        "Eğitim_Grubu": "Training Group",
        "Eğitim_N": "Train N",
        "Test_Şehri": "Test City",
        "Senaryo": "Scenario",
        "Özellik": "Feature",
        "Bias_kWh_m2": "Bias (kWh/m²)",
        "Süre_sn": "Time (s)",
    }
    out = out.rename(columns={k: v for k, v in col_map.items() if k in out.columns})

    val_map = {
        "Regresyon (R2)": "Regression (R²)",
        "Sınıflandırma (AUC)": "Classification (AUC)",
        "Medyan Baseline": "Median Baseline",
        "Ridge Regresyon": "Ridge Regression",
        "Lojistik Regresyon": "Logistic Regression",
        "Ölçeksiz": "Unscaled",
        "Ölçeksiz (Ham)": "Unscaled (Raw)",
        "NYC (Tam)": "NYC (Full)",
        "NYC (Eşitlenmiş)": "NYC (Matched)",
        "Chicago (Tam)": "Chicago (Full)",
        "A: Yalnızca Fiziksel": "A: Physical Only",
        "B: Fiziksel + Site EUI": "B: Physical + Site EUI",
        "C: Dengeli 1:1 (Fiziksel + EUI)": "C: Balanced 1:1 (Physical + EUI)",
    }
    for col in out.select_dtypes(include="object").columns:
        out[col] = out[col].replace(val_map)
        out[col] = out[col].str.replace("Tip: ", "Type: ", regex=False)
        out[col] = out[col].str.replace("Tam (", "Full (", regex=False)

    return out


@st.cache_data
def load_table(filename):
    path = os.path.join(TABLES_DIR, filename)
    if not os.path.exists(path):
        return None
    return localize_table(pd.read_csv(path))


@st.cache_resource
def load_models():
    loaded = {}
    keys = [
        "nyc_rf_reg", "nyc_rf_clf", "nyc_rbf_svc",
        "chicago_rf_reg", "chicago_rf_clf", "chicago_rbf_svc"
    ]
    for k in keys:
        path = os.path.join(MODELS_DIR, f"{k}.joblib")
        if os.path.exists(path):
            loaded[k] = joblib.load(path)
    return loaded


def make_risk_gauge(prob, title):
    bar_color = "#FF4B4B" if prob >= 50 else ("#FFA500" if prob >= 25 else "#00CC96")
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob,
        number={"suffix": "%", "valueformat": ".1f"},
        title={"text": title, "font": {"size": 15}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar": {"color": bar_color},
            "bgcolor": "rgba(0,0,0,0)",
            "steps": [
                {"range": [0, 25], "color": "rgba(0, 204, 150, 0.20)"},
                {"range": [25, 50], "color": "rgba(255, 165, 0, 0.22)"},
                {"range": [50, 100], "color": "rgba(255, 75, 75, 0.22)"},
            ],
            "threshold": {
                "line": {"color": "#FF4B4B", "width": 3},
                "thickness": 0.75,
                "value": 50
            }
        }
    ))
    fig.update_layout(
        height=230,
        margin=dict(l=20, r=20, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)"
    )
    return fig


def plot_city_map(map_df, center_lat, center_lon, zoom=9.8):
    """Uses scatter_map or scatter_mapbox depending on the installed Plotly version."""
    common_kwargs = dict(
        data_frame=map_df,
        lat="latitude",
        lon="longitude",
        color="site_eui_kwh_m2",
        color_continuous_scale="YlOrRd",
        range_color=[50, 450],
        hover_name="property_group",
        hover_data={
            "city": True,
            "gfa_m2": ":.0f",
            "year_built": ":.0f",
            "site_eui_kwh_m2": ":.1f",
            "latitude": False,
            "longitude": False
        },
        zoom=zoom,
        center={"lat": center_lat, "lon": center_lon},
        height=450,
        labels={
            "site_eui_kwh_m2": "Site EUI (kWh/m²)",
            "city": "City",
            "gfa_m2": "Floor Area (m²)",
            "year_built": "Year Built"
        }
    )
    if hasattr(px, "scatter_map"):
        fig = px.scatter_map(**common_kwargs, map_style="open-street-map")
    else:
        fig = px.scatter_mapbox(**common_kwargs, mapbox_style="open-street-map")
    fig.update_layout(margin=dict(l=0, r=0, t=10, b=0))
    return fig


# ==============================================================================
# MAIN LOAD CHECK & SIDEBAR
# ==============================================================================
df = load_clean_data()
models = load_models()

st.title("🏙️ Cross-City Building Energy Efficiency & Carbon Risk Analysis")
st.caption(
    "NYC Local Law 84 & Chicago Energy Benchmarking (2023) | "
    "Leak-Free Physical Modeling, Regularized Tree & SVM Models, Cross-City Transfer & SHAP"
)

if df is None:
    st.error(f"Cleaned dataset not found: `{DATA_PATH}`. Please verify the `data/processed/` directory.")
    st.stop()

with st.sidebar:
    st.header("Project Summary")
    st.metric("Total Clean Buildings (2023)", f"{len(df):,}")
    c1, c2 = st.columns(2)
    c1.metric("NYC", f"{(df['city'] == 'NYC').sum():,}")
    c2.metric("Chicago", f"{(df['city'] == 'Chicago').sum():,}")
    st.metric("High-Risk Threshold (Q75)", f"{RISK_THRESHOLD} kWh/m²")
    st.divider()
    st.markdown(
        "**Active Model Files:** "
        f"`{len(models)} / 6` loaded.\n\n"
        "**Physical Features (Leak-Free):**\n"
        "- `log_gfa_m2` (Log Floor Area)\n"
        "- `building_age` (Building Age)\n"
        "- `is_campus` (Multi-Building / Campus)\n"
        "- `property_group` (Property Usage Type)"
    )

# ==============================================================================
# 4-TAB LAYOUT
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "🔮 1. Building Simulator",
    "🗺️ 2. Data Exploration & Dual Map (EDA)",
    "📊 3. Models, Overfitting & Transfer",
    "🧠 4. SHAP & Policy Insights"
])

# ------------------------------------------------------------------------------
# TAB 1: BUILDING ENERGY & CARBON RISK SIMULATOR
# ------------------------------------------------------------------------------
with tab1:
    st.subheader("Real-Time Site EUI and High-Risk Prediction from Physical Attributes")
    st.markdown(
        "Adjust the parameters below to compare how **the exact same physical building** "
        "yields different energy intensity and carbon risk predictions under New York vs. Chicago models."
    )

    if len(models) < 6:
        st.warning(
            f"Only {len(models)} of 6 model files were found in `models/`. "
            "Please ensure all 6 `.joblib` files are present."
        )
    else:
        col_in1, col_in2, col_in3, col_in4 = st.columns([1.4, 1.2, 1.2, 1.0])

        with col_in1:
            prop_type = st.selectbox("Property Usage Type", PROPERTY_GROUPS, index=1)
        with col_in2:
            gfa_m2 = st.number_input(
                "Gross Floor Area (m²)",
                min_value=250, max_value=200000, value=10000, step=500
            )
        with col_in3:
            year_built = st.slider("Year Built", min_value=1880, max_value=2023, value=1975)
        with col_in4:
            is_campus_bool = st.checkbox("Multi-Building / Campus", value=False)
            clf_choice = st.radio(
                "Risk Classifier",
                ["RBF SVC (SVM)", "Random Forest"],
                horizontal=False
            )

        building_age = REF_YEAR - year_built
        input_df = pd.DataFrame([{
            "log_gfa_m2": np.log1p(gfa_m2),
            "building_age": float(building_age),
            "is_campus": int(is_campus_bool),
            "property_group": prop_type
        }])

        if prop_type == "Warehouse & Industrial":
            st.info(
                "ℹ️ **Domain Shift Note:** The `Warehouse & Industrial` category is absent from the "
                "Chicago 2023 training dataset (0.0%). The Chicago model evaluates this input using its "
                "unseen-category fallback (`handle_unknown='ignore'`)."
            )

        nyc_eui = float(models["nyc_rf_reg"].predict(input_df)[0])
        chi_eui = float(models["chicago_rf_reg"].predict(input_df)[0])

        if clf_choice == "RBF SVC (SVM)":
            nyc_clf_model = models["nyc_rbf_svc"]
            chi_clf_model = models["chicago_rbf_svc"]
        else:
            nyc_clf_model = models["nyc_rf_clf"]
            chi_clf_model = models["chicago_rf_clf"]

        nyc_risk_prob = float(nyc_clf_model.predict_proba(input_df)[0, 1]) * 100
        chi_risk_prob = float(chi_clf_model.predict_proba(input_df)[0, 1]) * 100

        def render_risk_badge(prob, model_name):
            if prob >= 50.0:
                st.error(f"🔴 **High-Risk Building** ({model_name}: {prob:.1f}%)")
            elif prob >= 25.0:
                st.warning(f"🟠 **Moderate / Borderline Risk** ({model_name}: {prob:.1f}% | Base rate: 25%)")
            else:
                st.success(f"🟢 **Efficient / Low-Risk Building** ({model_name}: {prob:.1f}%)")

        diff_eui = chi_eui - nyc_eui

        st.divider()
        res_col1, res_col2, res_col3 = st.columns(3)

        with res_col1:
            st.markdown("#### 🗽 New York (NYC) Model")
            st.metric("Predicted Site EUI", f"{nyc_eui:.1f} kWh/m²", f"{nyc_eui - RISK_THRESHOLD:+.1f} vs. threshold")
            render_risk_badge(nyc_risk_prob, clf_choice)
            st.plotly_chart(make_risk_gauge(nyc_risk_prob, "NYC Risk Gauge"), use_container_width=True)

        with res_col2:
            st.markdown("#### 🌬️ Chicago Model")
            st.metric("Predicted Site EUI", f"{chi_eui:.1f} kWh/m²", f"{chi_eui - RISK_THRESHOLD:+.1f} vs. threshold")
            render_risk_badge(chi_risk_prob, clf_choice)
            st.plotly_chart(make_risk_gauge(chi_risk_prob, "Chicago Risk Gauge"), use_container_width=True)

        with res_col3:
            st.markdown("#### 🌍 Cross-City Climate & Stock Gap")
            st.metric("Chicago − NYC Difference", f"{diff_eui:+.1f} kWh/m²", f"Building Age: {building_age} yrs")
            est_nyc_mwh = (nyc_eui * gfa_m2) / 1000.0
            est_chi_mwh = (chi_eui * gfa_m2) / 1000.0
            st.info(
                f"**Estimated Annual Total Consumption**\n\n"
                f"- **NYC:** `{est_nyc_mwh:,.0f} MWh/yr`\n"
                f"- **Chicago:** `{est_chi_mwh:,.0f} MWh/yr`\n"
                f"- **Difference:** `{est_chi_mwh - est_nyc_mwh:+,.0f} MWh/yr`"
            )
            st.caption(
                "ℹ️ **Model Limitation:** This figure is a baseline physical reference estimate derived "
                "solely from 4 physical attributes (excluding HVAC, occupancy, and insulation data). "
                "The primary operational output is high-risk screening (ROC-AUC ≈ 0.70–0.73)."
            )

        # Comparison Bar Chart: Prediction vs. Actual Category Medians
        nyc_cat_med = df[(df["city"] == "NYC") & (df["property_group"] == prop_type)]["site_eui_kwh_m2"].median()
        chi_cat_med = df[(df["city"] == "Chicago") & (df["property_group"] == prop_type)]["site_eui_kwh_m2"].median()

        comp_rows = [
            {"Label": "NYC Model Prediction", "EUI": nyc_eui, "City": "NYC"},
            {"Label": "Chicago Model Prediction", "EUI": chi_eui, "City": "Chicago"},
        ]
        if pd.notna(nyc_cat_med):
            comp_rows.append({"Label": f"NYC {prop_type} Median", "EUI": nyc_cat_med, "City": "NYC"})
        if pd.notna(chi_cat_med):
            comp_rows.append({"Label": f"Chicago {prop_type} Median", "EUI": chi_cat_med, "City": "Chicago"})

        comp_df = pd.DataFrame(comp_rows)
        fig_sim = px.bar(
            comp_df, x="Label", y="EUI", color="City", text_auto=".1f",
            color_discrete_map=CITY_COLORS,
            title=f"Simulated Building ({gfa_m2:,} m², Built {year_built}) vs. City Category Medians"
        )
        fig_sim.add_hline(
            y=RISK_THRESHOLD, line_dash="dash", line_color="#FF4B4B",
            annotation_text=f"High-Risk Threshold ({RISK_THRESHOLD} kWh/m²)"
        )
        fig_sim.update_layout(yaxis_title="Site EUI (kWh/m²)", xaxis_title="", height=380)
        st.plotly_chart(fig_sim, use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 2: EXPLORATORY DATA ANALYSIS & SIDE-BY-SIDE DUAL MAP
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("Exploratory Data Analysis & Spatial Distribution")

    f1, f2 = st.columns([1, 2])
    with f1:
        selected_city = st.selectbox("Select City for Map & Summary", ["Both (NYC + Chicago)", "NYC", "Chicago"])
    with f2:
        selected_cats = st.multiselect(
            "Property Category Filter",
            options=PROPERTY_GROUPS,
            default=PROPERTY_GROUPS
        )

    sub_df = df[df["property_group"].isin(selected_cats)].copy()
    if selected_city != "Both (NYC + Chicago)":
        sub_df = sub_df[sub_df["city"] == selected_city]

    if sub_df.empty:
        st.warning("No buildings match the selected filters.")
    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Filtered Buildings", f"{len(sub_df):,}")
        k2.metric("Median Floor Area", f"{sub_df['gfa_m2'].median():,.0f} m²")
        k3.metric("Median Site EUI", f"{sub_df['site_eui_kwh_m2'].median():.1f} kWh/m²")
        k4.metric("High-Risk Share", f"{sub_df['high_risk_eui_global'].mean() * 100:.1f}%")

        st.markdown("#### 📍 Spatial Energy Intensity Map (Shared Color Scale: 50–450 kWh/m²)")

        def render_single_city_map(target_city, max_points=1800):
            geo_df = sub_df[sub_df["city"] == target_city].dropna(subset=["latitude", "longitude"]).copy()
            geo_df = geo_df[
                (geo_df["latitude"].between(40.0, 42.5)) &
                (geo_df["longitude"].between(-88.5, -73.0))
            ]
            if len(geo_df) == 0:
                st.info(f"No valid latitude/longitude coordinates found for {target_city} under current filters.")
                return
            sample_n = min(max_points, len(geo_df))
            geo_sample = geo_df.sample(n=sample_n, random_state=42)
            c_lat = 40.73 if target_city == "NYC" else 41.88
            c_lon = -73.94 if target_city == "NYC" else -87.63
            st.plotly_chart(
                plot_city_map(geo_sample, c_lat, c_lon, zoom=9.8),
                use_container_width=True,
                key=f"map_{target_city}"
            )
            pct = (sample_n / len(geo_df)) * 100
            st.caption(
                f"**{target_city}:** Displaying {sample_n:,} of {len(geo_df):,} geocoded buildings ({pct:.1f}%)."
            )

        if selected_city == "Both (NYC + Chicago)":
            map_col1, map_col2 = st.columns(2)
            with map_col1:
                st.markdown("**🗽 New York City (NYC)**")
                render_single_city_map("NYC", max_points=1800)
            with map_col2:
                st.markdown("**🌬️ Chicago**")
                render_single_city_map("Chicago", max_points=1800)
        else:
            render_single_city_map(selected_city, max_points=2500)

        # Category Boxplot & Construction Era Trend
        g_col1, g_col2 = st.columns(2)

        with g_col1:
            fig_box = px.box(
                sub_df, y="property_group", x="site_eui_kwh_m2", color="city",
                color_discrete_map=CITY_COLORS, points=False,
                title="Site EUI Distribution by Property Category",
                labels={"city": "City"}
            )
            fig_box.add_vline(x=RISK_THRESHOLD, line_dash="dash", line_color="#FF4B4B")
            fig_box.update_layout(xaxis_title="Site EUI (kWh/m²)", yaxis_title="", height=430)
            st.plotly_chart(fig_box, use_container_width=True)

        with g_col2:
            bins = [1800, 1930, 1960, 1980, 2000, 2010, 2025]
            labels = ["Pre-1930", "1930–1959", "1960–1979", "1980–1999", "2000–2009", "2010+"]
            sub_df["build_era"] = pd.cut(sub_df["year_built"], bins=bins, labels=labels, right=False)
            era_df = (
                sub_df.groupby(["build_era", "city"], observed=True)["site_eui_kwh_m2"]
                .median()
                .reset_index()
            )
            era_df["build_era"] = era_df["build_era"].astype(str)

            fig_era = px.line(
                era_df, x="build_era", y="site_eui_kwh_m2", color="city",
                markers=True, color_discrete_map=CITY_COLORS,
                category_orders={"build_era": labels},
                title="Median Site EUI Trend by Construction Era",
                labels={"city": "City"}
            )
            fig_era.update_xaxes(type="category", categoryorder="array", categoryarray=labels)
            fig_era.update_layout(xaxis_title="Construction Era", yaxis_title="Median Site EUI (kWh/m²)", height=430)
            st.plotly_chart(fig_era, use_container_width=True)

        st.download_button(
            label="📥 Download Filtered Dataset as CSV",
            data=sub_df.to_csv(index=False).encode("utf-8"),
            file_name="filtered_building_energy_data.csv",
            mime="text/csv"
        )

# ------------------------------------------------------------------------------
# TAB 3: MODEL PERFORMANCE, OVERFITTING AUDIT & CROSS-CITY TRANSFER
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("Feature Scaling, Overfitting Audit & Cross-City Transfer Matrix")

    t_scaling = load_table("01_scaling_impact_svm.csv")
    t_reg = load_table("02_within_city_regression.csv")
    t_clf = load_table("03_within_city_classification.csv")
    t_tr_reg = load_table("04_cross_city_regression.csv")
    t_tr_clf = load_table("05_cross_city_classification.csv")
    t_fp = load_table("06_svm_city_fingerprint.csv")
    t_audit = load_table("08_overfitting_audit.csv")
    t_eq = load_table("08_equal_sample_control.csv")

    # 1) Scaling Experiment
    st.markdown("#### 1. Effect of Feature Scaling on SVM Performance")
    if t_scaling is not None:
        sc_c1, sc_c2 = st.columns([1.4, 1])
        with sc_c1:
            fig_sc = px.bar(
                t_scaling, x="Model", y="ROC_AUC", color="Scaling", facet_col="City",
                barmode="group", text_auto=".3f",
                color_discrete_sequence=["#7f7f7f", "#1f77b4", "#2ca02c"],
                title="Impact of Scaling Method on SVM ROC-AUC Score"
            )
            fig_sc.update_yaxes(range=[0.45, 0.80])
            fig_sc.update_layout(height=380)
            st.plotly_chart(fig_sc, use_container_width=True)
        with sc_c2:
            st.dataframe(t_scaling, use_container_width=True, hide_index=True)

    st.divider()

    # 2) Within-City Benchmarks & Overfitting Audit
    st.markdown("#### 2. Within-City Model Benchmarks & Overfitting Audit (Train vs. Test)")
    g_m1, g_m2 = st.columns(2)
    with g_m1:
        if t_reg is not None:
            fig_reg_bar = px.bar(
                t_reg, x="Model", y="R2", color="City", barmode="group",
                text_auto=".3f", color_discrete_map=CITY_COLORS,
                title="Regression Models — R² Comparison"
            )
            fig_reg_bar.update_layout(height=340, xaxis_title="", yaxis_title="R² Score")
            st.plotly_chart(fig_reg_bar, use_container_width=True)
            st.dataframe(t_reg, use_container_width=True, hide_index=True)

    with g_m2:
        if t_clf is not None:
            fig_clf_bar = px.bar(
                t_clf, x="Model", y="ROC_AUC", color="City", barmode="group",
                text_auto=".3f", color_discrete_map=CITY_COLORS,
                title="Classification Models — ROC-AUC Comparison"
            )
            fig_clf_bar.update_yaxes(range=[0.50, 0.80])
            fig_clf_bar.update_layout(height=340, xaxis_title="", yaxis_title="ROC-AUC")
            st.plotly_chart(fig_clf_bar, use_container_width=True)
            st.dataframe(t_clf, use_container_width=True, hide_index=True)

    if t_audit is not None:
        with st.expander("✅ Post-Regularization Overfitting Audit (Train vs. Test Gap)", expanded=True):
            st.dataframe(t_audit, use_container_width=True, hide_index=True)
            st.caption(
                "After tree/SVM regularization, Train–Test generalization gaps remain tight across all models "
                "(NYC R² gap ≤ 0.017; NYC AUC gap ≤ 0.026; Chicago R² gap ≤ 0.057)."
            )

    st.divider()

    # 3) Cross-City Transfer Matrices (2x2 Heatmaps)
    st.markdown("#### 3. Cross-City Transfer Learning (NYC ↔ Chicago Domain Shift)")
    if t_tr_reg is not None and t_tr_clf is not None:
        hm1, hm2, hm3 = st.columns(3)

        p_rf_reg = t_tr_reg[t_tr_reg["Model"] == "Random Forest"].pivot(index="Train", columns="Test", values="R2")
        with hm1:
            fig_h1 = px.imshow(p_rf_reg, text_auto=".3f", color_continuous_scale="YlGnBu", zmin=-0.05, zmax=0.32)
            fig_h1.update_layout(title="RF Regression — R²", height=320)
            st.plotly_chart(fig_h1, use_container_width=True)

        p_svm_clf = t_tr_clf[t_tr_clf["Model"] == "RBF SVC (Tuned)"].pivot(index="Train", columns="Test", values="ROC_AUC")
        with hm2:
            fig_h2 = px.imshow(p_svm_clf, text_auto=".3f", color_continuous_scale="YlOrRd", zmin=0.50, zmax=0.75)
            fig_h2.update_layout(title="RBF SVC — ROC-AUC", height=320)
            st.plotly_chart(fig_h2, use_container_width=True)

        p_rf_clf = t_tr_clf[t_tr_clf["Model"] == "Random Forest"].pivot(index="Train", columns="Test", values="ROC_AUC")
        with hm3:
            fig_h3 = px.imshow(p_rf_clf, text_auto=".3f", color_continuous_scale="YlOrRd", zmin=0.50, zmax=0.75)
            fig_h3.update_layout(title="RF Classification — ROC-AUC", height=320)
            st.plotly_chart(fig_h3, use_container_width=True)

        with st.expander("Show Full Cross-City Transfer Tables & Systematic Climate Bias"):
            st.markdown("**Regression Transfer Matrix (Negative Bias = Underprediction, Positive Bias = Overprediction)**")
            st.dataframe(t_tr_reg, use_container_width=True, hide_index=True)
            st.markdown("**Classification Transfer Matrix**")
            st.dataframe(t_tr_clf, use_container_width=True, hide_index=True)

    st.divider()

    # 4) Equal Sample Size Control Experiment (NYC 1,984 vs. Chicago 1,984)
    if t_eq is not None:
        st.markdown("#### 4. Equal Sample Size Control Experiment (Data Volume vs. Structural Diversity)")
        eq_c1, eq_c2 = st.columns([1.3, 1])
        with eq_c1:
            fig_eq = px.bar(
                t_eq, x="Training Group", y="RF_ROC_AUC", color="Test City",
                barmode="group", text_auto=".3f", color_discrete_map=CITY_COLORS,
                title="Random Forest ROC-AUC Under Matched Training Sizes (N = 1,984)"
            )
            fig_eq.update_yaxes(range=[0.50, 0.78])
            fig_eq.update_layout(height=350, xaxis_title="", yaxis_title="ROC-AUC")
            st.plotly_chart(fig_eq, use_container_width=True)
        with eq_c2:
            st.dataframe(t_eq, use_container_width=True, hide_index=True)
            st.caption(
                "Even when the NYC training set is downsampled to match Chicago's exact size (N = 1,984), "
                "NYC → Chicago transfer still substantially outperforms Chicago → NYC transfer. This confirms "
                "that transfer asymmetry is driven by NYC's broader building-stock diversity, not just sample volume."
            )
        st.divider()

    # 5) SVM City Fingerprint Analysis
    sec_num = "5" if t_eq is not None else "4"
    st.markdown(f"#### {sec_num}. SVM City Fingerprint Analysis (NYC = 0 vs. Chicago = 1)")
    fp_c1, fp_c2 = st.columns([1, 1.5])
    with fp_c1:
        if t_fp is not None:
            st.dataframe(t_fp, use_container_width=True, hide_index=True)
            st.caption(
                "Adding Site EUI to physical attributes consistently improves RBF SVC ROC-AUC above 0.84, "
                "confirming that NYC and Chicago are separable both structurally and energetically."
            )
    with fp_c2:
        fp_img = os.path.join(FIGURES_DIR, "13_svm_city_fingerprint.png")
        if os.path.exists(fp_img):
            st.image(fp_img, use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 4: SHAP EXPLAINABILITY & MUNICIPAL POLICY INSIGHTS
# ------------------------------------------------------------------------------
with tab4:
    st.subheader("SHAP Explainable AI (XAI) & Municipal Retrofit Priorities")

    t_shap = load_table("07_shap_importance_nyc_vs_chicago.csv")
    shap_lookup = {}
    if t_shap is not None:
        t_shap = t_shap.rename(columns={t_shap.columns[0]: "Feature"})
        for _, r in t_shap.iterrows():
            shap_lookup[r["Feature"]] = (float(r["NYC"]), float(r["Chicago"]))

        t_shap["Average"] = t_shap[["NYC", "Chicago"]].mean(axis=1)
        t_shap_long = (
            t_shap.sort_values("Average", ascending=True)
            .tail(10)
            .melt(id_vars="Feature", value_vars=["NYC", "Chicago"], var_name="City", value_name="SHAP_kWh_m2")
        )

        fig_shap = px.bar(
            t_shap_long, y="Feature", x="SHAP_kWh_m2", color="City",
            barmode="group", orientation="h", color_discrete_map=CITY_COLORS,
            title="NYC vs. Chicago — Top Site EUI Drivers (Mean |SHAP| in kWh/m²)"
        )
        fig_shap.update_layout(xaxis_title="Mean |SHAP Value| (kWh/m²)", yaxis_title="", height=450)
        st.plotly_chart(fig_shap, use_container_width=True)

    # Beeswarm Plots
    st.markdown("#### City-Specific SHAP Beeswarm Distributions")
    b1, b2 = st.columns(2)
    nyc_bee = os.path.join(FIGURES_DIR, "14_shap_beeswarm_nyc.png")
    chi_bee = os.path.join(FIGURES_DIR, "14_shap_beeswarm_chicago.png")

    with b1:
        if os.path.exists(nyc_bee):
            st.image(nyc_bee, caption="NYC — Directional Impact of Features on Predicted Site EUI", use_container_width=True)
    with b2:
        if os.path.exists(chi_bee):
            st.image(chi_bee, caption="Chicago — Directional Impact of Features on Predicted Site EUI", use_container_width=True)

    st.divider()
    st.markdown("#### 🏛️ Data-Driven Urban Energy Policy Implications")

    def get_val(feat, city_idx):
        return shap_lookup.get(feat, (0.0, 0.0))[city_idx]

    p_col1, p_col2 = st.columns(2)
    with p_col1:
        st.info(
            "**🗽 New York City (NYC) Priorities**\n"
            f"- **Aging Residential Stock (`Multifamily Housing`):** Across NYC's dominant older building stock, "
            f"`building_age` ({get_val('building_age', 0):.2f} kWh/m²) and multifamily classification "
            f"({get_val('Type: Multifamily Housing', 0):.2f} kWh/m²) represent the highest-leverage targets.\n"
            f"- **Building Scale & Heating Envelope:** Given the impact of `log_gfa_m2` "
            f"({get_val('log_gfa_m2', 0):.2f} kWh/m²) and property mix, boiler modernization and envelope "
            "insulation offer the largest city-wide emissions reduction."
        )
    with p_col2:
        st.error(
            "**🌬️ Chicago Priorities**\n"
            f"- **Commercial Food & Healthcare Facilities:** `Retail & Food` ({get_val('Type: Retail & Food', 1):.2f} kWh/m²), "
            f"`Healthcare & Lab` ({get_val('Type: Healthcare & Lab', 1):.2f} kWh/m²), and `Hotel` "
            f"({get_val('Type: Hotel', 1):.2f} kWh/m²) dominate unit energy intensity risk.\n"
            f"- **Harsh Winter Climate & Mid-Century Large Stock (1960–1979):** Combining colder heating loads "
            f"with large floorplate sensitivity (`log_gfa_m2`: {get_val('log_gfa_m2', 1):.2f} kWh/m²), "
            "commercial HVAC optimization and waste-heat recovery should be prioritized."
        )

    if t_shap is not None:
        st.download_button(
            label="📥 Download SHAP Importance Table as CSV",
            data=t_shap.to_csv(index=False).encode("utf-8"),
            file_name="shap_importance_table.csv",
            mime="text/csv"
        )