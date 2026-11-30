import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# SAYFA AYARLARI VE SABİTLER
# ==============================================================================
st.set_page_config(
    page_title="NYC vs. Chicago | Kentsel Bina Enerji & Karbon Analizi",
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
# ÖNBELLEKLİ VERİ VE MODEL YÜKLEYİCİLER
# ==============================================================================
@st.cache_data
def load_clean_data():
    if not os.path.exists(DATA_PATH):
        return None
    return pd.read_csv(DATA_PATH)

@st.cache_data
def load_table(filename):
    path = os.path.join(TABLES_DIR, filename)
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)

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

def plot_city_map(map_df, center_lat, center_lon, zoom=10):
    """Plotly sürümüne göre scatter_map veya scatter_mapbox kullanır."""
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
        height=460,
        labels={"site_eui_kwh_m2": "Site EUI (kWh/m²)"}
    )
    if hasattr(px, "scatter_map"):
        fig = px.scatter_map(**common_kwargs, map_style="open-street-map")
    else:
        fig = px.scatter_mapbox(**common_kwargs, mapbox_style="open-street-map")
    fig.update_layout(margin=dict(l=0, r=0, t=10, b=0))
    return fig

# ==============================================================================
# ANA YÜKLEME KONTROLÜ
# ==============================================================================
df = load_clean_data()
models = load_models()

st.title("🏙️ Çapraz Şehir Bina Enerji Verimliliği & Karbon Risk Analizi")
st.caption(
    "NYC Local Law 84 & Chicago Energy Benchmarking (2023) | "
    "Sızıntısız Fiziksel Modelleme, SVM Sınıflandırma, Çapraz Aktarım ve SHAP"
)

if df is None:
    st.error(f"Temiz veri seti bulunamadı: `{DATA_PATH}`. Lütfen önce veri hazırlama adımını çalıştırın.")
    st.stop()

# Yan Menü Özeti
with st.sidebar:
    st.header("Proje Özeti")
    st.metric("Toplam Temiz Bina (2023)", f"{len(df):,}")
    c1, c2 = st.columns(2)
    c1.metric("NYC", f"{(df['city'] == 'NYC').sum():,}")
    c2.metric("Chicago", f"{(df['city'] == 'Chicago').sum():,}")
    st.metric("Yüksek Risk Eşiği (Q75)", f"{RISK_THRESHOLD} kWh/m²")
    st.divider()
    st.markdown(
        "**Aktif Model Dosyaları:** "
        f"`{len(models)} / 6` yüklendi.\n\n"
        "**Fiziksel Girdiler (Sızıntısız):**\n"
        "- `log_gfa_m2` (Kapalı Alan)\n"
        "- `building_age` (Bina Yaşı)\n"
        "- `is_campus` (Çoklu Bina)\n"
        "- `property_group` (Kullanım Tipi)"
    )

# ==============================================================================
# 4 SEKMELİ YAPI
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "🔮 1. Bina Simülatörü",
    "🗺️ 2. Veri Keşfi & Harita (EDA)",
    "📊 3. Modeller & Çapraz Transfer",
    "🧠 4. SHAP & Politika Önerileri"
])

# ------------------------------------------------------------------------------
# SEKME 1: BİNA ENERJİ VE KARBON RİSK SİMÜLATÖRÜ
# ------------------------------------------------------------------------------
with tab1:
    st.subheader("Fiziksel Özelliklerden Anlık Site EUI ve Yüksek Risk Tahmini")
    st.markdown(
        "Aşağıdaki parametreleri değiştirerek **aynı fiziksel binanın** New York ve Chicago "
        "modellerinde nasıl farklı enerji yoğunluğu ve karbon riski ürettiğini anlık kıyaslayın."
    )

    if len(models) < 6:
        st.warning(
            f"`models/` klasöründe 6 modelden yalnızca {len(models)} tanesi bulundu. "
            "Tüm simülasyonlar için `python train.py` komutunu çalıştırın."
        )
    else:
        col_in1, col_in2, col_in3, col_in4 = st.columns([1.4, 1.2, 1.2, 1.0])

        with col_in1:
            prop_type = st.selectbox("Bina Kullanım Tipi", PROPERTY_GROUPS, index=1)
        with col_in2:
            gfa_m2 = st.number_input(
                "Toplam Kapalı Alan (m²)",
                min_value=250, max_value=200000, value=10000, step=500
            )
        with col_in3:
            year_built = st.slider("Yapım Yılı", min_value=1880, max_value=2023, value=1975)
        with col_in4:
            is_campus_bool = st.checkbox("Çoklu Bina / Kampüs", value=False)
            clf_choice = st.radio(
                "Risk Sınıflandırıcısı",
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
                "ℹ️ **Domain Shift Notu:** Chicago 2023 eğitim verisinde `Warehouse & Industrial` "
                "kategorisi bulunmamaktadır (%0,0). Chicago modeli bu kategori için bilinmeyen "
                "sınıf varsayılanı (`handle_unknown='ignore'`) ile tahmin üretir."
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
                st.error(f"🔴 **Yüksek Riskli Bina** ({model_name}: %{prob:.1f})")
            elif prob >= 25.0:
                st.warning(f"🟠 **Orta / Sınırda Risk** ({model_name}: %{prob:.1f} | Taban oran: %25)")
            else:
                st.success(f"🟢 **Verimli / Düşük Riskli Bina** ({model_name}: %{prob:.1f})")

        diff_eui = chi_eui - nyc_eui

        st.divider()
        res_col1, res_col2, res_col3 = st.columns(3)

        with res_col1:
            st.markdown("#### 🗽 New York (NYC) Modeli")
            st.metric("Tahmini Site EUI", f"{nyc_eui:.1f} kWh/m²", f"{nyc_eui - RISK_THRESHOLD:+.1f} (eşiğe göre)")
            render_risk_badge(nyc_risk_prob, clf_choice)
            st.plotly_chart(make_risk_gauge(nyc_risk_prob, "NYC Risk İbresi"), use_container_width=True)

        with res_col2:
            st.markdown("#### 🌬️ Chicago Modeli")
            st.metric("Tahmini Site EUI", f"{chi_eui:.1f} kWh/m²", f"{chi_eui - RISK_THRESHOLD:+.1f} (eşiğe göre)")
            render_risk_badge(chi_risk_prob, clf_choice)
            st.plotly_chart(make_risk_gauge(chi_risk_prob, "Chicago Risk İbresi"), use_container_width=True)

        with res_col3:
            st.markdown("#### 🌍 Çapraz Şehir İklim & Stok Farkı")
            st.metric("Chicago − NYC Farkı", f"{diff_eui:+.1f} kWh/m²", f"Bina Yaşı: {building_age} yıl")
            est_nyc_mwh = (nyc_eui * gfa_m2) / 1000.0
            est_chi_mwh = (chi_eui * gfa_m2) / 1000.0
            st.info(
                f"**Yıllık Tahmini Toplam Tüketim**\n\n"
                f"- **NYC:** `{est_nyc_mwh:,.0f} MWh/yıl`\n"
                f"- **Chicago:** `{est_chi_mwh:,.0f} MWh/yıl`\n"
                f"- **Fark:** `{est_chi_mwh - est_nyc_mwh:+,.0f} MWh/yıl`"
            )
            st.caption(
                "ℹ️ **Model Kısıtı:** Bu değer yalnızca 4 fiziksel özellikten üretilen taban referans "
                "tahminidir (HVAC, doluluk ve yalıtım verisi yoktur). Ana operasyonel çıktı yüksek risk "
                "sınıflandırmasıdır (ROC-AUC ≈ 0,69–0,71)."
            )
        # Kıyaslama Grafiği: Tahmin vs. Gerçek Kategori Medyanları
        nyc_cat_med = df[(df["city"] == "NYC") & (df["property_group"] == prop_type)]["site_eui_kwh_m2"].median()
        chi_cat_med = df[(df["city"] == "Chicago") & (df["property_group"] == prop_type)]["site_eui_kwh_m2"].median()

        comp_rows = [
            {"Etiket": "NYC Model Tahmini", "EUI": nyc_eui, "Grup": "NYC"},
            {"Etiket": "Chicago Model Tahmini", "EUI": chi_eui, "Grup": "Chicago"},
        ]
        if pd.notna(nyc_cat_med):
            comp_rows.append({"Etiket": f"NYC {prop_type} Medyanı", "EUI": nyc_cat_med, "Grup": "NYC"})
        if pd.notna(chi_cat_med):
            comp_rows.append({"Etiket": f"Chicago {prop_type} Medyanı", "EUI": chi_cat_med, "Grup": "Chicago"})

        comp_df = pd.DataFrame(comp_rows)
        fig_sim = px.bar(
            comp_df, x="Etiket", y="EUI", color="Grup", text_auto=".1f",
            color_discrete_map=CITY_COLORS,
            title=f"Simüle Edilen Bina ({gfa_m2:,} m², {year_built}) vs. Şehir Kategori Medyanları"
        )
        fig_sim.add_hline(
            y=RISK_THRESHOLD, line_dash="dash", line_color="#FF4B4B",
            annotation_text=f"Yüksek Risk Eşiği ({RISK_THRESHOLD} kWh/m²)"
        )
        fig_sim.update_layout(yaxis_title="Site EUI (kWh/m²)", xaxis_title="", height=380)
        st.plotly_chart(fig_sim, use_container_width=True)

# ------------------------------------------------------------------------------
# SEKME 2: VERİ KEŞFİ VE HARİTA (EDA)
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("Keşifsel Veri Analizi ve Coğrafi Dağılım")

    f1, f2 = st.columns([1, 2])
    with f1:
        selected_city = st.selectbox("Harita ve Özet İçin Şehir Seçin", ["İkisi (NYC + Chicago)", "NYC", "Chicago"])
    with f2:
        selected_cats = st.multiselect(
            "Bina Kategorisi Filtresi",
            options=PROPERTY_GROUPS,
            default=PROPERTY_GROUPS
        )

    sub_df = df[df["property_group"].isin(selected_cats)].copy()
    if selected_city != "İkisi (NYC + Chicago)":
        sub_df = sub_df[sub_df["city"] == selected_city]

    if sub_df.empty:
        st.warning("Seçilen filtrelerle eşleşen bina bulunamadı.")
    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Filtrelenen Bina", f"{len(sub_df):,}")
        k2.metric("Medyan Kapalı Alan", f"{sub_df['gfa_m2'].median():,.0f} m²")
        k3.metric("Medyan Site EUI", f"{sub_df['site_eui_kwh_m2'].median():.1f} kWh/m²")
        k4.metric("Yüksek Risk Oranı", f"%{sub_df['high_risk_eui_global'].mean() * 100:.1f}")

        # İnteraktif Harita
        map_city = "NYC" if selected_city == "İkisi (NYC + Chicago)" else selected_city
        st.markdown(f"#### 📍 Coğrafi Enerji Yoğunluğu Haritası ({map_city} Örneklemi)")
        geo_df = sub_df[sub_df["city"] == map_city].dropna(subset=["latitude", "longitude"]).copy()
        geo_df = geo_df[(geo_df["latitude"].between(40.0, 42.5)) & (geo_df["longitude"].between(-88.5, -73.0))]

        if len(geo_df) > 0:
            sample_n = min(2500, len(geo_df))
            geo_sample = geo_df.sample(n=sample_n, random_state=42)
            center_lat = 40.73 if map_city == "NYC" else 41.88
            center_lon = -73.94 if map_city == "NYC" else -87.63
            st.plotly_chart(plot_city_map(geo_sample, center_lat, center_lon, zoom=10), use_container_width=True)
            pct = (sample_n / len(geo_df)) * 100
            st.caption(
                f"Hızlı etkileşim için koordinatı geçerli {len(geo_df):,} binadan {sample_n:,} adedi "
                f"(%{pct:.1f}) haritada gösterilmektedir."
            )
        else:
            st.info("Seçilen şehir/filtre için geçerli enlem-boylam kaydı bulunamadı.")

        # Kategori Boxplot & Yapım Dönemi Trendi
        g_col1, g_col2 = st.columns(2)

        with g_col1:
            fig_box = px.box(
                sub_df, y="property_group", x="site_eui_kwh_m2", color="city",
                color_discrete_map=CITY_COLORS, points=False,
                title="Kategori Bazlı Site EUI Dağılımı"
            )
            fig_box.add_vline(x=RISK_THRESHOLD, line_dash="dash", line_color="#FF4B4B")
            fig_box.update_layout(xaxis_title="Site EUI (kWh/m²)", yaxis_title="", height=430)
            st.plotly_chart(fig_box, use_container_width=True)

        with g_col2:
            bins = [1800, 1930, 1960, 1980, 2000, 2010, 2025]
            labels = ["1930 Öncesi", "1930–1959", "1960–1979", "1980–1999", "2000–2009", "2010+"]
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
                title="Yapım Dönemine Göre Medyan Site EUI Trendi"
            )
            fig_era.update_xaxes(type="category", categoryorder="array", categoryarray=labels)
            fig_era.update_layout(xaxis_title="Yapım Dönemi", yaxis_title="Medyan Site EUI (kWh/m²)", height=430)
            st.plotly_chart(fig_era, use_container_width=True)

        st.download_button(
            label="📥 Filtrelenen Veri Setini CSV Olarak İndir",
            data=sub_df.to_csv(index=False).encode("utf-8"),
            file_name="filtrelenen_bina_enerji_verisi.csv",
            mime="text/csv"
        )

# ------------------------------------------------------------------------------
# SEKME 3: MODEL PERFORMANSI, ÖLÇEKLEME VE ÇAPRAZ TRANSFER
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("Ölçekleme Etkisi, Şehir İçi Modeller ve Çapraz Şehir Transfer Matrisi")

    t_scaling = load_table("01_scaling_impact_svm.csv")
    t_reg = load_table("02_within_city_regression.csv")
    t_clf = load_table("03_within_city_classification.csv")
    t_tr_reg = load_table("04_cross_city_regression.csv")
    t_tr_clf = load_table("05_cross_city_classification.csv")
    t_fp = load_table("06_svm_city_fingerprint.csv")
    t_eq = load_table("08_equal_sample_control.csv")

    # 1) Ölçekleme Deneyi
    st.markdown("#### 1. SVM Üzerinde Ölçekleme Öncesi / Sonrası Etkisi")
    if t_scaling is not None:
        sc_c1, sc_c2 = st.columns([1.4, 1])
        with sc_c1:
            fig_sc = px.bar(
                t_scaling, x="Model", y="ROC_AUC", color="Ölçekleme", facet_col="Şehir",
                barmode="group", text_auto=".3f",
                color_discrete_sequence=["#7f7f7f", "#1f77b4", "#2ca02c"],
                title="Ölçekleme Yönteminin SVM ROC-AUC Skoruna Etkisi"
            )
            fig_sc.update_yaxes(range=[0.45, 0.80])
            fig_sc.update_layout(height=380)
            st.plotly_chart(fig_sc, use_container_width=True)
        with sc_c2:
            st.dataframe(t_scaling, use_container_width=True, hide_index=True)

    st.divider()

    # 2) Şehir İçi Regresyon ve Sınıflandırma (Grafik + Tablo)
    st.markdown("#### 2. Şehir İçi Model Kıyaslamaları (Baseline vs. Modeller)")
    g_m1, g_m2 = st.columns(2)
    with g_m1:
        if t_reg is not None:
            fig_reg_bar = px.bar(
                t_reg, x="Model", y="R2", color="Şehir", barmode="group",
                text_auto=".3f", color_discrete_map=CITY_COLORS,
                title="Regresyon Modelleri — R² Kıyaslaması"
            )
            fig_reg_bar.update_layout(height=340, xaxis_title="", yaxis_title="R² Skoru")
            st.plotly_chart(fig_reg_bar, use_container_width=True)
            st.dataframe(t_reg, use_container_width=True, hide_index=True)

    with g_m2:
        if t_clf is not None:
            fig_clf_bar = px.bar(
                t_clf, x="Model", y="ROC_AUC", color="Şehir", barmode="group",
                text_auto=".3f", color_discrete_map=CITY_COLORS,
                title="Sınıflandırma Modelleri — ROC-AUC Kıyaslaması"
            )
            fig_clf_bar.update_yaxes(range=[0.50, 0.80])
            fig_clf_bar.update_layout(height=340, xaxis_title="", yaxis_title="ROC-AUC")
            st.plotly_chart(fig_clf_bar, use_container_width=True)
            st.dataframe(t_clf, use_container_width=True, hide_index=True)

    st.divider()

    # 3) Çapraz Şehir Transfer Matrisleri (2x2 Isı Haritası)
    st.markdown("#### 3. Çapraz Şehir Transferi (NYC ↔ Chicago Domain Shift)")
    if t_tr_reg is not None and t_tr_clf is not None:
        hm1, hm2, hm3 = st.columns(3)

        p_rf_reg = t_tr_reg[t_tr_reg["Model"] == "Random Forest"].pivot(index="Eğitim", columns="Test", values="R2")
        with hm1:
            fig_h1 = px.imshow(p_rf_reg, text_auto=".3f", color_continuous_scale="YlGnBu", zmin=-0.05, zmax=0.30)
            fig_h1.update_layout(title="RF Regresyon — R²", height=320)
            st.plotly_chart(fig_h1, use_container_width=True)

        p_svm_clf = t_tr_clf[t_tr_clf["Model"] == "RBF SVC (Tuned)"].pivot(index="Eğitim", columns="Test", values="ROC_AUC")
        with hm2:
            fig_h2 = px.imshow(p_svm_clf, text_auto=".3f", color_continuous_scale="YlOrRd", zmin=0.50, zmax=0.75)
            fig_h2.update_layout(title="RBF SVC — ROC-AUC", height=320)
            st.plotly_chart(fig_h2, use_container_width=True)

        p_rf_clf = t_tr_clf[t_tr_clf["Model"] == "Random Forest"].pivot(index="Eğitim", columns="Test", values="ROC_AUC")
        with hm3:
            fig_h3 = px.imshow(p_rf_clf, text_auto=".3f", color_continuous_scale="YlOrRd", zmin=0.50, zmax=0.75)
            fig_h3.update_layout(title="RF Sınıflandırma — ROC-AUC", height=320)
            st.plotly_chart(fig_h3, use_container_width=True)

        with st.expander("Tüm Çapraz Aktarım Tablolarını ve Sistematik İklim Sapmasını (Bias) Göster"):
            st.markdown("**Regresyon Aktarım Matrisi (Negatif Bias = Eksik Tahmin, Pozitif Bias = Fazla Tahmin)**")
            st.dataframe(t_tr_reg, use_container_width=True, hide_index=True)
            st.markdown("**Sınıflandırma Aktarım Matrisi**")
            st.dataframe(t_tr_clf, use_container_width=True, hide_index=True)

    st.divider()

    # 4) Eşit Örneklem Kontrol Deneyi (NYC 1,984 vs. Chicago 1,984)
    st.markdown("#### 4. Eşit Örneklem Kontrol Deneyi (Veri Hacmi vs. Yapısal Çeşitlilik)")
    if t_eq is not None:
        eq_c1, eq_c2 = st.columns([1.3, 1])
        with eq_c1:
            fig_eq = px.bar(
                t_eq, x="Eğitim_Grubu", y="RF_ROC_AUC", color="Test_Şehri",
                barmode="group", text_auto=".3f", color_discrete_map=CITY_COLORS,
                title="Eğitim Boyutu Eşitlendiğinde (N = 1.984) Random Forest ROC-AUC Performansı"
            )
            fig_eq.update_yaxes(range=[0.50, 0.78])
            fig_eq.update_layout(height=350, xaxis_title="", yaxis_title="ROC-AUC")
            st.plotly_chart(fig_eq, use_container_width=True)
        with eq_c2:
            st.dataframe(t_eq, use_container_width=True, hide_index=True)
            st.caption(
                "NYC eğitim seti Chicago ile birebir aynı boyuta (N = 1.984) indirildiğinde dahi "
                "NYC → Chicago transferi (RF AUC: 0,660), Chicago → NYC transferini (0,568) açık ara "
                "geçmektedir. Bu bulgu, çapraz aktarım asimetrisinin yalnızca veri hacminden değil, "
                "NYC'nin daha yüksek yapı stoğu çeşitliliğinden kaynaklandığını kanıtlar."
            )

    st.divider()

    # 5) SVM Şehir Parmak İzi
    st.markdown("#### 5. SVM Şehir Parmak İzi Analizi (NYC = 0 vs. Chicago = 1)")
    fp_c1, fp_c2 = st.columns([1, 1.5])
    with fp_c1:
        if t_fp is not None:
            st.dataframe(t_fp, use_container_width=True, hide_index=True)
            st.caption(
                "Fiziksel özelliklere Site EUI eklendiğinde RBF SVC'nin ROC-AUC skoru "
                "0,8173'ten 0,8413'e yükselmektedir. 1:1 dengeli kontrol deneyinde (Senaryo C) "
                "ise Chicago F1 skoru 0,3222'den 0,7899'a çıkarak yapısal ayrışmayı doğrulamaktadır."
            )
    with fp_c2:
        fp_img = os.path.join(FIGURES_DIR, "13_svm_city_fingerprint.png")
        if os.path.exists(fp_img):
            st.image(fp_img, use_container_width=True)

# ------------------------------------------------------------------------------
# SEKME 4: SHAP YORUMLAMA VE BELEDİYE POLİTİKA ÖNERİLERİ
# ------------------------------------------------------------------------------
with tab4:
    st.subheader("SHAP Açıklanabilir Yapay Zeka (XAI) ve Belediye Dönüşüm Öncelikleri")

    t_shap = load_table("07_shap_importance_nyc_vs_chicago.csv")
    shap_lookup = {}
    if t_shap is not None:
        t_shap = t_shap.rename(columns={t_shap.columns[0]: "Özellik"})
        for _, r in t_shap.iterrows():
            shap_lookup[r["Özellik"]] = (float(r["NYC"]), float(r["Chicago"]))

        t_shap["Ortalama"] = t_shap[["NYC", "Chicago"]].mean(axis=1)
        t_shap_long = (
            t_shap.sort_values("Ortalama", ascending=True)
            .tail(10)
            .melt(id_vars="Özellik", value_vars=["NYC", "Chicago"], var_name="Şehir", value_name="SHAP_kWh_m2")
        )

        fig_shap = px.bar(
            t_shap_long, y="Özellik", x="SHAP_kWh_m2", color="Şehir",
            barmode="group", orientation="h", color_discrete_map=CITY_COLORS,
            title="NYC vs. Chicago — En Baskın Enerji Yoğunluğu Sürücüleri (Ortalama |SHAP| kWh/m²)"
        )
        fig_shap.update_layout(xaxis_title="Ortalama |SHAP Değeri| (kWh/m²)", yaxis_title="", height=450)
        st.plotly_chart(fig_shap, use_container_width=True)

    # Beeswarm Görselleri
    st.markdown("#### Şehir Bazlı SHAP Beeswarm Dağılımları")
    b1, b2 = st.columns(2)
    nyc_bee = os.path.join(FIGURES_DIR, "14_shap_beeswarm_nyc.png")
    chi_bee = os.path.join(FIGURES_DIR, "14_shap_beeswarm_chicago.png")

    with b1:
        if os.path.exists(nyc_bee):
            st.image(nyc_bee, caption="NYC — Özellik Değerlerinin Site EUI Tahminine Yönü", use_container_width=True)
    with b2:
        if os.path.exists(chi_bee):
            st.image(chi_bee, caption="Chicago — Özellik Değerlerinin Site EUI Tahminine Yönü", use_container_width=True)

    st.divider()
    st.markdown("#### 🏛️ Veriye Dayalı Kentsel Enerji Politikası Çıkarımları")

    def get_val(feat, city_idx):
        return shap_lookup.get(feat, (0.0, 0.0))[city_idx]

    p_col1, p_col2 = st.columns(2)
    with p_col1:
        st.info(
            "**🗽 New York City (NYC) Öncelikleri**\n"
            f"- **Eski Konut Stoğu (`Multifamily Housing`):** Stoğun büyük bölümünü oluşturan yaşlı binalarda "
            f"`building_age` ({get_val('building_age', 0):.2f} kWh/m²) ve konut sınıfı ({get_val('Tip: Multifamily Housing', 0):.2f} kWh/m²) en kritik hedeflerdir.\n"
            f"- **Bina Ölçeği ve Depo/Okul Stoğu:** `log_gfa_m2` ({get_val('log_gfa_m2', 0):.2f} kWh/m²) ve kategori etkileri "
            "nedeniyle ısıtma/yalıtım modernizasyonu toplam şehir emisyonunda en büyük kaldıraçtır."
        )
    with p_col2:
        st.error(
            "**🌬️ Chicago Öncelikleri**\n"
            f"- **Ticari Gıda & Sağlık Tesisleri:** `Retail & Food` ({get_val('Tip: Retail & Food', 1):.2f} kWh/m²), "
            f"`Healthcare & Lab` ({get_val('Tip: Healthcare & Lab', 1):.2f} kWh/m²) ve `Hotel` ({get_val('Tip: Hotel', 1):.2f} kWh/m²) birim enerji riskini sürüklemektedir.\n"
            f"- **İklim ve Orta Yaşlı Büyük Stok (1960–1979):** Daha sert kış iklimi ve büyük bina ölçeği (`log_gfa_m2`: {get_val('log_gfa_m2', 1):.2f} kWh/m²) "
            "nedeniyle ticari tesislerde HVAC ve atık ısı geri kazanımı önceliklendirilmelidir."
        )

    if t_shap is not None:
        st.download_button(
            label="📥 SHAP Önem Tablosunu CSV Olarak İndir",
            data=t_shap.to_csv(index=False).encode("utf-8"),
            file_name="shap_onem_tablosu.csv",
            mime="text/csv"
        )