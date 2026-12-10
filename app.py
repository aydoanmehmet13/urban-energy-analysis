import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# PAGE CONFIGURATION & EDITORIAL DESIGN TOKENS
# ==============================================================================
st.set_page_config(
    page_title="Urban Energy Observatory | NYC vs. Chicago",
    page_icon="◼",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DATA_PATH = "data/processed/nyc_chicago_clean.csv"
MODELS_DIR = "models"
TABLES_DIR = "reports/tables"
FIGURES_DIR = "reports/figures"

RISK_THRESHOLD = 279.5
REF_YEAR = 2023

# Architectural Editorial Palette
PALETTE = {
    "bg": "#F4F3EE",
    "surface": "#FFFFFF",
    "surface_alt": "#ECEAE2",
    "border": "#DDDAD0",
    "ink": "#132230",
    "body": "#334150",
    "muted": "#64748B",
    "nyc": "#0F6E7A",        # Petrol Teal
    "chicago": "#C4492D",    # Brick Terracotta
    "safe": "#157F5E",       # Architectural Sage
    "warn": "#C27803",       # Warm Ochre
    "danger": "#B91C1C",     # Deep Crimson
    "grid": "#E7E5DC",
}

CITY_COLORS = {"NYC": PALETTE["nyc"], "Chicago": PALETTE["chicago"]}

PROPERTY_GROUPS = [
    "Multifamily Housing",
    "Office",
    "K-12 School",
    "Retail & Food",
    "Hotel",
    "Higher Education",
    "Healthcare & Lab",
    "Warehouse & Industrial",
    "Other / Mixed",
]


# ==============================================================================
# CUSTOM EDITORIAL CSS INJECTION
# ==============================================================================
def inject_editorial_css():
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

        :root {{
            --bg-stone: {PALETTE["bg"]};
            --surface: {PALETTE["surface"]};
            --surface-alt: {PALETTE["surface_alt"]};
            --border-hairline: {PALETTE["border"]};
            --ink: {PALETTE["ink"]};
            --body: {PALETTE["body"]};
            --muted: {PALETTE["muted"]};
            --nyc: {PALETTE["nyc"]};
            --chicago: {PALETTE["chicago"]};
        }}

        /* Hide default Streamlit sidebar & decorative chrome */
        [data-testid="stSidebar"],
        [data-testid="collapsedControl"] {{
            display: none !important;
        }}
        header[data-testid="stHeader"] {{
            background: rgba(244, 243, 238, 0.85) !important;
            backdrop-filter: blur(8px);
            border-bottom: 1px solid rgba(221, 218, 208, 0.6);
        }}

        /* Global Canvas & Typography */
        .stApp {{
            background-color: var(--bg-stone);
            color: var(--ink);
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }}
        .block-container {{
            max-width: 1380px;
            padding-top: 2.2rem !important;
            padding-bottom: 4rem !important;
            padding-left: 2.2rem !important;
            padding-right: 2.2rem !important;
        }}

        h1, h2, h3, h4 {{
            font-family: 'Space Grotesk', sans-serif !important;
            color: var(--ink) !important;
            letter-spacing: -0.025em;
        }}
        p, li, label, .stMarkdown {{
            color: var(--body);
        }}

        /* Editorial Masthead */
        .masthead {{
            background: var(--surface);
            border: 1px solid var(--border-hairline);
            border-top: 4px solid var(--ink);
            border-radius: 6px;
            padding: 1.6rem 2rem 1.4rem 2rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 2px 10px rgba(19, 34, 48, 0.03);
        }}
        .masthead-eyebrow {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.75rem;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.73rem;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: var(--muted);
            padding-bottom: 0.85rem;
            border-bottom: 1px solid var(--border-hairline);
            margin-bottom: 1rem;
        }}
        .status-chip {{
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            background: #EAF4F5;
            color: var(--nyc);
            border: 1px solid #C2DFE3;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.70rem;
            letter-spacing: 0.05em;
        }}
        .status-dot {{
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: var(--nyc);
            display: inline-block;
        }}
        .masthead-title {{
            font-family: 'Space Grotesk', sans-serif;
            font-size: 2.05rem;
            font-weight: 700;
            line-height: 1.15;
            color: var(--ink);
            margin: 0 0 0.45rem 0;
            letter-spacing: -0.03em;
        }}
        .masthead-sub {{
            font-size: 0.95rem;
            color: var(--muted);
            margin: 0 0 1.25rem 0;
            max-width: 920px;
            line-height: 1.5;
        }}

        /* KPI Ribbon inside Masthead */
        .kpi-ribbon {{
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 1rem;
            padding-top: 1.05rem;
            border-top: 1px solid var(--border-hairline);
        }}
        @media (max-width: 900px) {{
            .kpi-ribbon {{ grid-template-columns: repeat(2, 1fr); }}
        }}
        .kpi-cell {{
            border-left: 2px solid var(--border-hairline);
            padding-left: 0.9rem;
        }}
        .kpi-cell.accent-ink {{ border-left-color: var(--ink); }}
        .kpi-cell.accent-nyc {{ border-left-color: var(--nyc); }}
        .kpi-cell.accent-chi {{ border-left-color: var(--chicago); }}
        .kpi-cell.accent-warn {{ border-left-color: {PALETTE["warn"]}; }}
        .kpi-label {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.69rem;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: var(--muted);
            margin-bottom: 0.25rem;
        }}
        .kpi-val {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.45rem;
            font-weight: 700;
            color: var(--ink);
            line-height: 1.15;
        }}
        .kpi-note {{
            font-size: 0.76rem;
            color: var(--muted);
            margin-top: 0.18rem;
        }}

        /* Leak-free Feature Strip */
        .feature-strip {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.45rem;
            margin-top: 1rem;
            padding-top: 0.85rem;
            border-top: 1px dashed var(--border-hairline);
            font-size: 0.78rem;
            color: var(--muted);
        }}
        .feat-tag {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.73rem;
            background: var(--bg-stone);
            color: var(--ink);
            border: 1px solid var(--border-hairline);
            border-radius: 4px;
            padding: 0.14rem 0.5rem;
            font-weight: 500;
        }}

        /* Custom Segmented Navigation Tabs */
        div[data-testid="stTabs"] > div[role="tablist"] {{
            background: var(--surface-alt);
            border: 1px solid var(--border-hairline);
            border-radius: 6px;
            padding: 0.32rem;
            gap: 0.35rem;
            margin-bottom: 1.4rem;
        }}
        div[data-testid="stTabs"] button[role="tab"] {{
            font-family: 'Space Grotesk', sans-serif !important;
            font-size: 0.88rem !important;
            font-weight: 600 !important;
            letter-spacing: 0.01em;
            color: var(--muted) !important;
            background: transparent !important;
            border: 1px solid transparent !important;
            border-radius: 4px !important;
            padding: 0.55rem 1.1rem !important;
            transition: all 0.15s ease;
        }}
        div[data-testid="stTabs"] button[role="tab"]:hover {{
            color: var(--ink) !important;
            background: rgba(255, 255, 255, 0.55) !important;
        }}
        div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{
            background: var(--surface) !important;
            color: var(--ink) !important;
            border: 1px solid var(--border-hairline) !important;
            border-bottom: 2px solid var(--nyc) !important;
            box-shadow: 0 1px 4px rgba(19, 34, 48, 0.06);
        }}
        div[data-testid="stTabs"] div[data-baseweb="tab-highlight"] {{
            display: none !important;
        }}
        div[data-testid="stTabs"] div[data-baseweb="tab-border"] {{
            display: none !important;
        }}

        /* Section Eyebrow & Headers */
        .section-header {{
            margin: 0.4rem 0 1rem 0;
        }}
        .section-kicker {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.70rem;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: var(--nyc);
            font-weight: 600;
            margin-bottom: 0.2rem;
        }}
        .section-title {{
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.35rem;
            font-weight: 700;
            color: var(--ink);
            margin: 0;
            letter-spacing: -0.02em;
        }}
        .section-desc {{
            font-size: 0.88rem;
            color: var(--muted);
            margin-top: 0.25rem;
            line-height: 1.5;
        }}

        /* Bordered Streamlit Containers styled as Architectural Cards */
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background: var(--surface) !important;
            border: 1px solid var(--border-hairline) !important;
            border-radius: 6px !important;
            padding: 1.1rem 1.25rem !important;
            box-shadow: 0 1px 6px rgba(19, 34, 48, 0.025);
        }}

        /* Bespoke Prediction Result Cards */
        .result-card {{
            background: var(--surface);
            border: 1px solid var(--border-hairline);
            border-radius: 6px;
            padding: 1.15rem 1.25rem 0.8rem 1.25rem;
            margin-bottom: 0.65rem;
        }}
        .result-card.nyc {{ border-top: 4px solid var(--nyc); }}
        .result-card.chi {{ border-top: 4px solid var(--chicago); }}
        .result-card.gap {{ border-top: 4px solid var(--ink); }}

        .card-tag {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.70rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 0.35rem;
        }}
        .card-tag.nyc {{ color: var(--nyc); }}
        .card-tag.chi {{ color: var(--chicago); }}
        .card-tag.gap {{ color: var(--ink); }}

        .card-eui {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 2.05rem;
            font-weight: 700;
            color: var(--ink);
            line-height: 1.1;
            margin: 0.15rem 0 0.35rem 0;
        }}
        .card-eui span.unit {{
            font-size: 0.92rem;
            font-weight: 500;
            color: var(--muted);
            margin-left: 0.25rem;
        }}
        .card-delta {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.78rem;
            color: var(--muted);
            margin-bottom: 0.75rem;
        }}

        .risk-pill {{
            display: inline-block;
            font-family: 'Inter', sans-serif;
            font-size: 0.80rem;
            font-weight: 600;
            padding: 0.35rem 0.72rem;
            border-radius: 4px;
            width: 100%;
            box-sizing: border-box;
        }}
        .risk-low {{
            background: #E8F5F0;
            color: #116248;
            border: 1px solid #B7E1D1;
        }}
        .risk-mod {{
            background: #FEF5E6;
            color: #9A5B06;
            border: 1px solid #F3D19C;
        }}
        .risk-high {{
            background: #FDECEC;
            color: #991B1B;
            border: 1px solid #F5BDBD;
        }}

        /* Consumption Mini Table inside Gap Card */
        .mono-table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 0.85rem;
            font-size: 0.84rem;
        }}
        .mono-table td {{
            padding: 0.48rem 0;
            border-bottom: 1px solid var(--border-hairline);
        }}
        .mono-table tr:last-child td {{
            border-bottom: none;
            font-weight: 600;
            color: var(--ink);
        }}
        .mono-table td.num {{
            text-align: right;
            font-family: 'JetBrains Mono', monospace;
            color: var(--ink);
            font-weight: 600;
        }}

        /* Editorial Note / Callout Box */
        .editorial-note {{
            background: #F9F8F4;
            border: 1px solid var(--border-hairline);
            border-left: 3px solid var(--ink);
            border-radius: 4px;
            padding: 0.75rem 0.95rem;
            font-size: 0.81rem;
            line-height: 1.5;
            color: var(--body);
            margin-top: 0.75rem;
        }}
        .editorial-note.warn {{
            background: #FEF9EE;
            border-left-color: {PALETTE["warn"]};
        }}

        /* Policy Brief Cards */
        .policy-card {{
            background: var(--surface);
            border: 1px solid var(--border-hairline);
            border-radius: 6px;
            padding: 1.35rem 1.5rem;
            height: 100%;
        }}
        .policy-card.nyc {{ border-left: 5px solid var(--nyc); }}
        .policy-card.chi {{ border-left: 5px solid var(--chicago); }}
        .policy-card h4 {{
            margin: 0 0 0.75rem 0;
            font-size: 1.08rem;
        }}
        .policy-card ul {{
            margin: 0;
            padding-left: 1.15rem;
        }}
        .policy-card li {{
            margin-bottom: 0.65rem;
            font-size: 0.89rem;
            line-height: 1.55;
            color: var(--body);
        }}
        .policy-card code {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.80rem;
            background: var(--bg-stone);
            padding: 0.1rem 0.35rem;
            border-radius: 3px;
            color: var(--ink);
        }}

        /* Filtered KPI Cards in Tab 2 */
        .mini-kpi {{
            background: var(--surface);
            border: 1px solid var(--border-hairline);
            border-radius: 6px;
            padding: 0.9rem 1.05rem;
        }}

        /* Streamlit Widget Polish */
        .stSelectbox label, .stNumberInput label, .stSlider label,
        .stMultiSelect label, .stRadio label, .stCheckbox label {{
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 0.74rem !important;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--muted) !important;
            font-weight: 600 !important;
        }}
        .stDownloadButton button {{
            font-family: 'Space Grotesk', sans-serif !important;
            font-weight: 600 !important;
            background: var(--ink) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 5px !important;
            padding: 0.5rem 1.15rem !important;
        }}
        .stDownloadButton button:hover {{
            background: var(--nyc) !important;
        }}
        hr {{
            border-color: var(--border-hairline) !important;
            margin: 1.6rem 0 !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def apply_editorial_plotly(fig, height=None, title=None):
    """Applies unified Architectural Editorial styling to any Plotly figure."""
    layout_updates = dict(
        font=dict(family="Inter, sans-serif", color=PALETTE["ink"], size=12),
        paper_bgcolor=PALETTE["surface"],
        plot_bgcolor=PALETTE["surface"],
        hoverlabel=dict(
            bgcolor=PALETTE["ink"],
            font_color="#FFFFFF",
            font_family="Inter, sans-serif",
            bordercolor=PALETTE["ink"],
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            title_text="",
            font=dict(size=11, color=PALETTE["body"]),
        ),
        margin=dict(l=45, r=20, t=58, b=42),
    )
    if height is not None:
        layout_updates["height"] = height
    if title is not None:
        layout_updates["title"] = dict(
            text=title,
            font=dict(family="Space Grotesk, sans-serif", size=15, color=PALETTE["ink"]),
            x=0.0,
            xanchor="left",
        )
    fig.update_layout(**layout_updates)
    fig.update_xaxes(
        showgrid=False,
        linecolor=PALETTE["border"],
        tickfont=dict(size=11, color=PALETTE["body"]),
        title_font=dict(size=11.5, color=PALETTE["muted"]),
    )
    fig.update_yaxes(
        gridcolor=PALETTE["grid"],
        gridwidth=1,
        zeroline=False,
        linecolor=PALETTE["border"],
        tickfont=dict(size=11, color=PALETTE["body"]),
        title_font=dict(size=11.5, color=PALETTE["muted"]),
    )
    return fig


def section_heading(kicker, title, desc=None):
    desc_html = f'<div class="section-desc">{desc}</div>' if desc else ""
    st.markdown(
        f"""
        <div class="section-header">
            <div class="section-kicker">{kicker}</div>
            <h3 class="section-title">{title}</h3>
            {desc_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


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
        "chicago_rf_reg", "chicago_rf_clf", "chicago_rbf_svc",
    ]
    for k in keys:
        path = os.path.join(MODELS_DIR, f"{k}.joblib")
        if os.path.exists(path):
            loaded[k] = joblib.load(path)
    return loaded


def make_risk_gauge(prob, label):
    if prob >= 50:
        bar_color = PALETTE["danger"]
    elif prob >= 25:
        bar_color = PALETTE["warn"]
    else:
        bar_color = PALETTE["safe"]

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob,
            number={
                "suffix": "%",
                "valueformat": ".1f",
                "font": {"family": "JetBrains Mono, monospace", "size": 30, "color": PALETTE["ink"]},
            },
            title={
                "text": label,
                "font": {"family": "JetBrains Mono, monospace", "size": 11, "color": PALETTE["muted"]},
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1,
                    "tickcolor": PALETTE["border"],
                    "tickfont": {"family": "JetBrains Mono, monospace", "size": 10, "color": PALETTE["muted"]},
                },
                "bar": {"color": bar_color, "thickness": 0.72},
                "bgcolor": "#F7F6F2",
                "borderwidth": 1,
                "bordercolor": PALETTE["border"],
                "steps": [
                    {"range": [0, 25], "color": "rgba(21, 127, 94, 0.12)"},
                    {"range": [25, 50], "color": "rgba(194, 120, 3, 0.14)"},
                    {"range": [50, 100], "color": "rgba(185, 28, 28, 0.13)"},
                ],
                "threshold": {
                    "line": {"color": PALETTE["ink"], "width": 2.5},
                    "thickness": 0.85,
                    "value": 50,
                },
            },
        )
    )
    fig.update_layout(
        height=205,
        margin=dict(l=18, r=18, t=34, b=8),
        paper_bgcolor=PALETTE["surface"],
    )
    return fig


def plot_city_map(map_df, center_lat, center_lon, zoom=9.8):
    """Minimalist Carto Positron basemap harmonized with the architectural light theme."""
    common_kwargs = dict(
        data_frame=map_df,
        lat="latitude",
        lon="longitude",
        color="site_eui_kwh_m2",
        color_continuous_scale=[
            [0.0, "#157F5E"],
            [0.35, "#E0B646"],
            [0.65, "#D96B27"],
            [1.0, "#9B1C1C"],
        ],
        range_color=[50, 450],
        opacity=0.82,
        hover_name="property_group",
        hover_data={
            "city": True,
            "gfa_m2": ":.0f",
            "year_built": ":.0f",
            "site_eui_kwh_m2": ":.1f",
            "latitude": False,
            "longitude": False,
        },
        zoom=zoom,
        center={"lat": center_lat, "lon": center_lon},
        height=440,
        labels={
            "site_eui_kwh_m2": "Site EUI (kWh/m²)",
            "city": "City",
            "gfa_m2": "Floor Area (m²)",
            "year_built": "Year Built",
        },
    )
    if hasattr(px, "scatter_map"):
        fig = px.scatter_map(**common_kwargs, map_style="carto-positron")
    else:
        fig = px.scatter_mapbox(**common_kwargs, mapbox_style="carto-positron")
    fig.update_layout(
        margin=dict(l=0, r=0, t=6, b=0),
        paper_bgcolor=PALETTE["surface"],
        font=dict(family="Inter, sans-serif", color=PALETTE["ink"]),
        coloraxis_colorbar=dict(
            title=dict(text="kWh/m²", font=dict(family="JetBrains Mono, monospace", size=11)),
            tickfont=dict(family="JetBrains Mono, monospace", size=10),
            thickness=12,
        ),
    )
    return fig


# ==============================================================================
# INITIALIZE STYLES, DATA & ARCHITECTURAL MASTHEAD
# ==============================================================================
inject_editorial_css()

df = load_clean_data()
models = load_models()

if df is None:
    st.error(f"Cleaned dataset not found at `{DATA_PATH}`. Please verify the `data/processed/` directory.")
    st.stop()

nyc_count = int((df["city"] == "NYC").sum())
chi_count = int((df["city"] == "Chicago").sum())

st.markdown(
    f"""
    <div class="masthead">
        <div class="masthead-eyebrow">
            <span>URBAN ENERGY BENCHMARKING OBSERVATORY &nbsp;/&nbsp; 2023 MUNICIPAL BENCHMARKING &nbsp;/&nbsp; NYC LL84 &times; CHICAGO</span>
            <span class="status-chip"><span class="status-dot"></span>{len(models)} / 6 REGULARIZED MODELS ACTIVE</span>
        </div>
        <h1 class="masthead-title">Cross-City Building Energy Efficiency &amp; Carbon Risk Analysis</h1>
        <p class="masthead-sub">
            Leak-free physical modeling, regularized tree &amp; SVM benchmarking, cross-city domain-shift transfer audit,
            and SHAP policy diagnostics across New York City and Chicago.
        </p>
        <div class="kpi-ribbon">
            <div class="kpi-cell accent-ink">
                <div class="kpi-label">Clean Building Cohort (2023)</div>
                <div class="kpi-val">{len(df):,}</div>
                <div class="kpi-note">Unified metric schema (kWh/m², m²)</div>
            </div>
            <div class="kpi-cell accent-nyc">
                <div class="kpi-label">New York City (LL84)</div>
                <div class="kpi-val">{nyc_count:,}</div>
                <div class="kpi-note">Reporting mandate &ge; 25,000 ft²</div>
            </div>
            <div class="kpi-cell accent-chi">
                <div class="kpi-label">Chicago Benchmarking</div>
                <div class="kpi-val">{chi_count:,}</div>
                <div class="kpi-note">Reporting mandate &ge; 50,000 ft²</div>
            </div>
            <div class="kpi-cell accent-warn">
                <div class="kpi-label">High-Risk Cutoff (Q75)</div>
                <div class="kpi-val">{RISK_THRESHOLD:.1f} <span style="font-size:0.85rem;font-weight:500;color:#64748B;">kWh/m²</span></div>
                <div class="kpi-note">Top 25% energy-intensive cohort</div>
            </div>
        </div>
        <div class="feature-strip">
            <span style="font-family:'JetBrains Mono',monospace;font-size:0.71rem;text-transform:uppercase;letter-spacing:0.06em;font-weight:600;">Leak-Free Inputs:</span>
            <span class="feat-tag">log_gfa_m2</span>
            <span class="feat-tag">building_age</span>
            <span class="feat-tag">is_campus</span>
            <span class="feat-tag">property_group (9 OHE)</span>
            <span style="margin-left:auto;font-size:0.74rem;">Excluded: utility bills, GHG emissions, ENERGY STAR scores</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# 4-TAB EDITORIAL NAVIGATION
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "01  Building Simulator",
    "02  Spatial EDA & Dual Map",
    "03  Models, Audit & Transfer",
    "04  SHAP & Policy Insights",
])


# ------------------------------------------------------------------------------
# TAB 1: BUILDING ENERGY & CARBON RISK SIMULATOR
# ------------------------------------------------------------------------------
with tab1:
    section_heading(
        "MODULE 01 / LIVE INFERENCE",
        "Real-Time Site EUI & High-Risk Screening from Physical Attributes",
        "Configure four leak-free building parameters below to observe how the exact same physical structure behaves under New York City vs. Chicago climate and stock regimes.",
    )

    if len(models) < 6:
        st.warning(
            f"Only {len(models)} of 6 model files were found in `models/`. "
            "Please verify that all 6 `.joblib` artifacts are present."
        )
    else:
        with st.container(border=True):
            col_in1, col_in2, col_in3, col_in4 = st.columns([1.45, 1.15, 1.25, 1.05])
            with col_in1:
                prop_type = st.selectbox("Property Usage Type", PROPERTY_GROUPS, index=1)
            with col_in2:
                gfa_m2 = st.number_input(
                    "Gross Floor Area (m²)",
                    min_value=250,
                    max_value=200000,
                    value=10000,
                    step=500,
                )
            with col_in3:
                year_built = st.slider("Year Built", min_value=1880, max_value=2023, value=1975)
            with col_in4:
                is_campus_bool = st.checkbox("Multi-Building / Campus", value=False)
                clf_choice = st.radio(
                    "Risk Classifier",
                    ["RBF SVC (SVM)", "Random Forest"],
                    horizontal=True,
                )

        building_age = REF_YEAR - year_built
        input_df = pd.DataFrame(
            [
                {
                    "log_gfa_m2": np.log1p(gfa_m2),
                    "building_age": float(building_age),
                    "is_campus": int(is_campus_bool),
                    "property_group": prop_type,
                }
            ]
        )

        # Contextual domain-shift advisories
        if prop_type == "Warehouse & Industrial":
            st.markdown(
                """
                <div class="editorial-note warn">
                    <strong>Domain Shift Notice — Unseen Category:</strong> The <code>Warehouse &amp; Industrial</code>
                    class is absent from the Chicago 2023 training dataset (0.0%). Chicago predictions rely on the
                    encoder's unseen-category fallback (<code>handle_unknown='ignore'</code>).
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif gfa_m2 < 4645:
            st.markdown(
                """
                <div class="editorial-note warn">
                    <strong>Covariate Shift Notice — Reporting Threshold:</strong> Chicago mandates reporting only for
                    buildings &ge; 50,000 ft² (&approx; 4,645 m²). At this floor area, the Chicago model is extrapolating
                    outside its observed scale distribution.
                </div>
                """,
                unsafe_allow_html=True,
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
        diff_eui = chi_eui - nyc_eui

        def risk_pill_html(prob, model_name):
            if prob >= 50.0:
                return f'<div class="risk-pill risk-high">HIGH-RISK SCREENING &nbsp;·&nbsp; {model_name}: {prob:.1f}%</div>'
            if prob >= 25.0:
                return f'<div class="risk-pill risk-mod">MODERATE / BORDERLINE &nbsp;·&nbsp; {model_name}: {prob:.1f}% (Base 25%)</div>'
            return f'<div class="risk-pill risk-low">EFFICIENT / LOW-RISK &nbsp;·&nbsp; {model_name}: {prob:.1f}%</div>'

        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
        res_col1, res_col2, res_col3 = st.columns(3, gap="medium")

        with res_col1:
            st.markdown(
                f"""
                <div class="result-card nyc">
                    <div class="card-tag nyc">NYC &nbsp;/&nbsp; NEW YORK CITY MODEL</div>
                    <div class="card-eui">{nyc_eui:.1f}<span class="unit">kWh/m²</span></div>
                    <div class="card-delta">{nyc_eui - RISK_THRESHOLD:+.1f} kWh/m² vs. Q75 threshold ({RISK_THRESHOLD})</div>
                    {risk_pill_html(nyc_risk_prob, clf_choice)}
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.container(border=True):
                st.plotly_chart(make_risk_gauge(nyc_risk_prob, "NYC HIGH-RISK PROBABILITY"), use_container_width=True)

        with res_col2:
            st.markdown(
                f"""
                <div class="result-card chi">
                    <div class="card-tag chi">CHI &nbsp;/&nbsp; CHICAGO MODEL</div>
                    <div class="card-eui">{chi_eui:.1f}<span class="unit">kWh/m²</span></div>
                    <div class="card-delta">{chi_eui - RISK_THRESHOLD:+.1f} kWh/m² vs. Q75 threshold ({RISK_THRESHOLD})</div>
                    {risk_pill_html(chi_risk_prob, clf_choice)}
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.container(border=True):
                st.plotly_chart(make_risk_gauge(chi_risk_prob, "CHICAGO HIGH-RISK PROBABILITY"), use_container_width=True)

        with res_col3:
            est_nyc_mwh = (nyc_eui * gfa_m2) / 1000.0
            est_chi_mwh = (chi_eui * gfa_m2) / 1000.0
            est_diff_mwh = est_chi_mwh - est_nyc_mwh
            st.markdown(
                f"""
                <div class="result-card gap">
                    <div class="card-tag gap">DIVERGENCE &nbsp;/&nbsp; CLIMATE &amp; STOCK GAP</div>
                    <div class="card-eui">{diff_eui:+.1f}<span class="unit">kWh/m²</span></div>
                    <div class="card-delta">Chicago &minus; NYC intensity delta &nbsp;|&nbsp; Age: {building_age} yrs</div>
                    <table class="mono-table">
                        <tr>
                            <td>Est. Annual Load (NYC)</td>
                            <td class="num">{est_nyc_mwh:,.0f} MWh/yr</td>
                        </tr>
                        <tr>
                            <td>Est. Annual Load (Chicago)</td>
                            <td class="num">{est_chi_mwh:,.0f} MWh/yr</td>
                        </tr>
                        <tr>
                            <td>Annual Climate Delta</td>
                            <td class="num">{est_diff_mwh:+,.0f} MWh/yr</td>
                        </tr>
                    </table>
                    <div class="editorial-note">
                        <strong>Methodological Scope:</strong> Point EUI is a baseline physical reference estimated
                        strictly from 4 municipal attributes (no HVAC, occupancy, or envelope data). The primary
                        operational output is high-risk screening (ROC-AUC &approx; 0.70–0.73).
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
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
            comp_df,
            x="Label",
            y="EUI",
            color="City",
            text_auto=".1f",
            color_discrete_map=CITY_COLORS,
        )
        fig_sim.update_traces(textposition="outside", marker_line_width=0)
        fig_sim.add_hline(
            y=RISK_THRESHOLD,
            line_dash="dot",
            line_color=PALETTE["danger"],
            line_width=2,
            annotation_text=f"Q75 High-Risk Threshold ({RISK_THRESHOLD} kWh/m²)",
            annotation_font=dict(family="JetBrains Mono, monospace", size=11, color=PALETTE["danger"]),
        )
        apply_editorial_plotly(
            fig_sim,
            height=360,
            title=f"Simulated Building ({gfa_m2:,} m², Built {year_built}) vs. Observed City Medians",
        )
        fig_sim.update_layout(yaxis_title="Site EUI (kWh/m²)", xaxis_title="")

        with st.container(border=True):
            st.plotly_chart(fig_sim, use_container_width=True)


# ------------------------------------------------------------------------------
# TAB 2: EXPLORATORY DATA ANALYSIS & SIDE-BY-SIDE DUAL MAP
# ------------------------------------------------------------------------------
with tab2:
    section_heading(
        "MODULE 02 / SPATIAL & DISTRIBUTIONAL AUDIT",
        "Exploratory Data Analysis & Dual-City Energy Map",
        "Filter by municipality and usage category to inspect spatial clustering on a shared 50–450 kWh/m² scale alongside category and era distributions.",
    )

    with st.container(border=True):
        f1, f2 = st.columns([1, 2.2])
        with f1:
            selected_city = st.selectbox("City Scope", ["Both (NYC + Chicago)", "NYC", "Chicago"])
        with f2:
            selected_cats = st.multiselect(
                "Property Usage Categories",
                options=PROPERTY_GROUPS,
                default=PROPERTY_GROUPS,
            )

    sub_df = df[df["property_group"].isin(selected_cats)].copy()
    if selected_city != "Both (NYC + Chicago)":
        sub_df = sub_df[sub_df["city"] == selected_city]

    if sub_df.empty:
        st.warning("No buildings match the current filter selection.")
    else:
        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
        k1, k2, k3, k4 = st.columns(4, gap="medium")
        kpi_cards = [
            (k1, "Filtered Cohort", f"{len(sub_df):,}", "buildings matched"),
            (k2, "Median Floor Area", f"{sub_df['gfa_m2'].median():,.0f} m²", "gross floor area"),
            (k3, "Median Site EUI", f"{sub_df['site_eui_kwh_m2'].median():.1f} kWh/m²", "annual intensity"),
            (k4, "High-Risk Share", f"{sub_df['high_risk_eui_global'].mean() * 100:.1f}%", f"at >= {RISK_THRESHOLD} kWh/m²"),
        ]
        for col_obj, lbl, val, sub_lbl in kpi_cards:
            with col_obj:
                st.markdown(
                    f"""
                    <div class="mini-kpi">
                        <div class="kpi-label">{lbl}</div>
                        <div class="kpi-val" style="font-size:1.35rem;">{val}</div>
                        <div class="kpi-note">{sub_lbl}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)
        section_heading(
            "GEOSPATIAL COMPARISON",
            "Side-by-Side Energy Intensity Maps (Shared Scale: 50–450 kWh/m²)",
            "Coordinates are strictly excluded from all predictive pipelines to prevent spatial memorization and preserve cross-city transferability.",
        )

        def render_single_city_map(target_city, max_points=1800):
            geo_df = sub_df[sub_df["city"] == target_city].dropna(subset=["latitude", "longitude"]).copy()
            geo_df = geo_df[
                (geo_df["latitude"].between(40.0, 42.5))
                & (geo_df["longitude"].between(-88.5, -73.0))
            ]
            if len(geo_df) == 0:
                st.info(f"No valid coordinates available for {target_city} under current filters.")
                return
            sample_n = min(max_points, len(geo_df))
            geo_sample = geo_df.sample(n=sample_n, random_state=42)
            c_lat = 40.73 if target_city == "NYC" else 41.88
            c_lon = -73.94 if target_city == "NYC" else -87.63
            st.plotly_chart(
                plot_city_map(geo_sample, c_lat, c_lon, zoom=9.8),
                use_container_width=True,
                key=f"map_{target_city}",
            )
            pct = (sample_n / len(geo_df)) * 100
            st.caption(f"{target_city}: Displaying {sample_n:,} of {len(geo_df):,} geocoded buildings ({pct:.1f}%).")

        if selected_city == "Both (NYC + Chicago)":
            map_col1, map_col2 = st.columns(2, gap="medium")
            with map_col1:
                with st.container(border=True):
                    st.markdown('<div class="card-tag nyc">NYC &nbsp;/&nbsp; NEW YORK CITY</div>', unsafe_allow_html=True)
                    render_single_city_map("NYC", max_points=1800)
            with map_col2:
                with st.container(border=True):
                    st.markdown('<div class="card-tag chi">CHI &nbsp;/&nbsp; CHICAGO</div>', unsafe_allow_html=True)
                    render_single_city_map("Chicago", max_points=1800)
        else:
            with st.container(border=True):
                tag_cls = "nyc" if selected_city == "NYC" else "chi"
                st.markdown(f'<div class="card-tag {tag_cls}">{selected_city.upper()}</div>', unsafe_allow_html=True)
                render_single_city_map(selected_city, max_points=2500)

        st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
        g_col1, g_col2 = st.columns(2, gap="medium")

        with g_col1:
            fig_box = px.box(
                sub_df,
                y="property_group",
                x="site_eui_kwh_m2",
                color="city",
                color_discrete_map=CITY_COLORS,
                points=False,
                labels={"city": "City"},
            )
            fig_box.add_vline(x=RISK_THRESHOLD, line_dash="dot", line_color=PALETTE["danger"], line_width=1.8)
            apply_editorial_plotly(fig_box, height=430, title="Site EUI Distribution by Property Category")
            fig_box.update_layout(xaxis_title="Site EUI (kWh/m²)", yaxis_title="")
            with st.container(border=True):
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
                era_df,
                x="build_era",
                y="site_eui_kwh_m2",
                color="city",
                markers=True,
                color_discrete_map=CITY_COLORS,
                category_orders={"build_era": labels},
                labels={"city": "City"},
            )
            fig_era.update_traces(line=dict(width=2.8), marker=dict(size=8))
            fig_era.update_xaxes(type="category", categoryorder="array", categoryarray=labels)
            apply_editorial_plotly(fig_era, height=430, title="Median Site EUI Trend by Construction Era")
            fig_era.update_layout(xaxis_title="Construction Era", yaxis_title="Median Site EUI (kWh/m²)")
            with st.container(border=True):
                st.plotly_chart(fig_era, use_container_width=True)

        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
        st.download_button(
            label="Export Filtered Cohort (CSV)",
            data=sub_df.to_csv(index=False).encode("utf-8"),
            file_name="filtered_building_energy_data.csv",
            mime="text/csv",
        )


# ------------------------------------------------------------------------------
# TAB 3: MODEL PERFORMANCE, OVERFITTING AUDIT & CROSS-CITY TRANSFER
# ------------------------------------------------------------------------------
with tab3:
    section_heading(
        "MODULE 03 / EXPERIMENTAL VALIDATION",
        "Feature Scaling, Regularization Audit & Cross-City Transfer Matrix",
        "End-to-end diagnostic audit verifying pipeline scaling sensitivity, post-regularization generalization gaps, asymmetric transfer learning, and structural city separability.",
    )

    t_scaling = load_table("01_scaling_impact_svm.csv")
    t_reg = load_table("02_within_city_regression.csv")
    t_clf = load_table("03_within_city_classification.csv")
    t_tr_reg = load_table("04_cross_city_regression.csv")
    t_tr_clf = load_table("05_cross_city_classification.csv")
    t_fp = load_table("06_svm_city_fingerprint.csv")
    t_audit = load_table("08_overfitting_audit.csv")
    t_eq = load_table("08_equal_sample_control.csv")

    # 1) Scaling Experiment
    section_heading("EXPERIMENT 01", "Effect of Feature Scaling on SVM Distance Sensitivity")
    if t_scaling is not None:
        sc_c1, sc_c2 = st.columns([1.4, 1], gap="medium")
        with sc_c1:
            fig_sc = px.bar(
                t_scaling,
                x="Model",
                y="ROC_AUC",
                color="Scaling",
                facet_col="City",
                barmode="group",
                text_auto=".3f",
                color_discrete_sequence=["#94A3B8", PALETTE["nyc"], PALETTE["safe"]],
            )
            fig_sc.update_yaxes(range=[0.45, 0.80])
            apply_editorial_plotly(fig_sc, height=375, title="SVM ROC-AUC Across Scaling Pipelines")
            with st.container(border=True):
                st.plotly_chart(fig_sc, use_container_width=True)
        with sc_c2:
            with st.container(border=True):
                st.dataframe(t_scaling, use_container_width=True, hide_index=True, height=345)

    st.divider()

    # 2) Within-City Benchmarks & Overfitting Audit
    section_heading("EXPERIMENT 02", "Within-City Benchmarks & Overfitting Audit (Train vs. Test)")
    g_m1, g_m2 = st.columns(2, gap="medium")
    with g_m1:
        if t_reg is not None:
            fig_reg_bar = px.bar(
                t_reg,
                x="Model",
                y="R2",
                color="City",
                barmode="group",
                text_auto=".3f",
                color_discrete_map=CITY_COLORS,
            )
            apply_editorial_plotly(fig_reg_bar, height=330, title="Regression Benchmarks — R² Score")
            fig_reg_bar.update_layout(xaxis_title="", yaxis_title="R² Score")
            with st.container(border=True):
                st.plotly_chart(fig_reg_bar, use_container_width=True)
                st.dataframe(t_reg, use_container_width=True, hide_index=True)

    with g_m2:
        if t_clf is not None:
            fig_clf_bar = px.bar(
                t_clf,
                x="Model",
                y="ROC_AUC",
                color="City",
                barmode="group",
                text_auto=".3f",
                color_discrete_map=CITY_COLORS,
            )
            fig_clf_bar.update_yaxes(range=[0.50, 0.80])
            apply_editorial_plotly(fig_clf_bar, height=330, title="Classification Benchmarks — ROC-AUC")
            fig_clf_bar.update_layout(xaxis_title="", yaxis_title="ROC-AUC")
            with st.container(border=True):
                st.plotly_chart(fig_clf_bar, use_container_width=True)
                st.dataframe(t_clf, use_container_width=True, hide_index=True)

    if t_audit is not None:
        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
        with st.expander("Post-Regularization Overfitting Audit (Train vs. Test Generalization Gap)", expanded=True):
            st.dataframe(t_audit, use_container_width=True, hide_index=True)
            st.caption(
                "Following tree/SVM regularization, Train–Test gaps remain tightly controlled across all models "
                "(NYC R² gap <= 0.017; NYC AUC gap <= 0.026; Chicago R² gap <= 0.057)."
            )

    st.divider()

    # 3) Cross-City Transfer Matrices (2x2 Heatmaps)
    section_heading(
        "EXPERIMENT 03",
        "Cross-City Transfer Matrices (NYC <-> Chicago Domain Shift)",
        "Rows denote the training municipality; columns denote the evaluation municipality. Diagonal cells measure within-city performance; off-diagonal cells capture zero-shot transfer.",
    )
    if t_tr_reg is not None and t_tr_clf is not None:
        hm1, hm2, hm3 = st.columns(3, gap="medium")

        p_rf_reg = t_tr_reg[t_tr_reg["Model"] == "Random Forest"].pivot(index="Train", columns="Test", values="R2")
        with hm1:
            fig_h1 = px.imshow(
                p_rf_reg,
                text_auto=".3f",
                color_continuous_scale=[[0.0, "#F3F2EC"], [0.5, "#78B2BA"], [1.0, "#0F6E7A"]],
                zmin=-0.05,
                zmax=0.32,
            )
            apply_editorial_plotly(fig_h1, height=310, title="RF Regression — R²")
            fig_h1.update_coloraxes(showscale=False)
            with st.container(border=True):
                st.plotly_chart(fig_h1, use_container_width=True)

        p_svm_clf = t_tr_clf[t_tr_clf["Model"] == "RBF SVC (Tuned)"].pivot(index="Train", columns="Test", values="ROC_AUC")
        with hm2:
            fig_h2 = px.imshow(
                p_svm_clf,
                text_auto=".3f",
                color_continuous_scale=[[0.0, "#FAF1E6"], [0.5, "#E08B5A"], [1.0, "#A9331B"]],
                zmin=0.50,
                zmax=0.75,
            )
            apply_editorial_plotly(fig_h2, height=310, title="RBF SVC — ROC-AUC")
            fig_h2.update_coloraxes(showscale=False)
            with st.container(border=True):
                st.plotly_chart(fig_h2, use_container_width=True)

        p_rf_clf = t_tr_clf[t_tr_clf["Model"] == "Random Forest"].pivot(index="Train", columns="Test", values="ROC_AUC")
        with hm3:
            fig_h3 = px.imshow(
                p_rf_clf,
                text_auto=".3f",
                color_continuous_scale=[[0.0, "#FAF1E6"], [0.5, "#E08B5A"], [1.0, "#A9331B"]],
                zmin=0.50,
                zmax=0.75,
            )
            apply_editorial_plotly(fig_h3, height=310, title="RF Classification — ROC-AUC")
            fig_h3.update_coloraxes(showscale=False)
            with st.container(border=True):
                st.plotly_chart(fig_h3, use_container_width=True)

        st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)
        with st.expander("Inspect Full Cross-City Transfer Tables & Systematic Climate Bias"):
            st.markdown("**Regression Transfer Matrix** *(Negative Bias = Underprediction; Positive Bias = Overprediction)*")
            st.dataframe(t_tr_reg, use_container_width=True, hide_index=True)
            st.markdown("**Classification Transfer Matrix**")
            st.dataframe(t_tr_clf, use_container_width=True, hide_index=True)

    st.divider()

    # 4) Equal Sample Size Control Experiment
    if t_eq is not None:
        section_heading("EXPERIMENT 04", "Equal Sample Size Control (Volume vs. Structural Diversity)")
        eq_c1, eq_c2 = st.columns([1.3, 1], gap="medium")
        with eq_c1:
            fig_eq = px.bar(
                t_eq,
                x="Training Group",
                y="RF_ROC_AUC",
                color="Test City",
                barmode="group",
                text_auto=".3f",
                color_discrete_map=CITY_COLORS,
            )
            fig_eq.update_yaxes(range=[0.50, 0.78])
            apply_editorial_plotly(fig_eq, height=345, title="RF ROC-AUC Under Matched Training Sizes (N = 1,984)")
            fig_eq.update_layout(xaxis_title="", yaxis_title="ROC-AUC")
            with st.container(border=True):
                st.plotly_chart(fig_eq, use_container_width=True)
        with eq_c2:
            with st.container(border=True):
                st.dataframe(t_eq, use_container_width=True, hide_index=True)
                st.markdown(
                    """
                    <div class="editorial-note">
                        Even when NYC training data is downsampled to Chicago's exact size (<code>N = 1,984</code>),
                        NYC &rarr; Chicago transfer still clearly outperforms Chicago &rarr; NYC. Transfer asymmetry is
                        driven primarily by NYC's broader structural diversity rather than sample volume alone.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        st.divider()

    # 5) SVM City Fingerprint Analysis
    exp_num = "05" if t_eq is not None else "04"
    section_heading(
        f"EXPERIMENT {exp_num}",
        "SVM City Fingerprint Analysis (NYC = 0 vs. Chicago = 1)",
        "Quantifies structural and climatic domain shift by measuring how accurately an SVM distinguishes each building's home city.",
    )
    fp_c1, fp_c2 = st.columns([1, 1.5], gap="medium")
    with fp_c1:
        if t_fp is not None:
            with st.container(border=True):
                st.dataframe(t_fp, use_container_width=True, hide_index=True)
                st.markdown(
                    """
                    <div class="editorial-note">
                        Appending Site EUI to physical attributes pushes RBF SVC ROC-AUC above <strong>0.84</strong>,
                        confirming that New York City and Chicago separate both structurally and energetically.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    with fp_c2:
        fp_img = os.path.join(FIGURES_DIR, "13_svm_city_fingerprint.png")
        if os.path.exists(fp_img):
            with st.container(border=True):
                st.image(fp_img, use_container_width=True)


# ------------------------------------------------------------------------------
# TAB 4: SHAP EXPLAINABILITY & MUNICIPAL POLICY INSIGHTS
# ------------------------------------------------------------------------------
with tab4:
    section_heading(
        "MODULE 04 / EXPLAINABLE AI & URBAN POLICY",
        "SHAP Feature Attribution & Municipal Retrofit Priorities",
        "Decomposing tree-model predictions into physical kWh/m² contributions to formulate city-specific decarbonization roadmaps.",
    )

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
            t_shap_long,
            y="Feature",
            x="SHAP_kWh_m2",
            color="City",
            barmode="group",
            orientation="h",
            color_discrete_map=CITY_COLORS,
        )
        apply_editorial_plotly(
            fig_shap,
            height=450,
            title="Top Site EUI Drivers — Mean |SHAP| Contribution (kWh/m²)",
        )
        fig_shap.update_layout(xaxis_title="Mean |SHAP Value| (kWh/m²)", yaxis_title="")
        with st.container(border=True):
            st.plotly_chart(fig_shap, use_container_width=True)

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
    section_heading("DIRECTIONAL EFFECTS", "City-Specific SHAP Beeswarm Distributions")
    b1, b2 = st.columns(2, gap="medium")
    nyc_bee = os.path.join(FIGURES_DIR, "14_shap_beeswarm_nyc.png")
    chi_bee = os.path.join(FIGURES_DIR, "14_shap_beeswarm_chicago.png")

    with b1:
        if os.path.exists(nyc_bee):
            with st.container(border=True):
                st.markdown('<div class="card-tag nyc">NYC &nbsp;/&nbsp; DIRECTIONAL FEATURE IMPACT</div>', unsafe_allow_html=True)
                st.image(nyc_bee, caption="NYC — Directional impact of physical attributes on predicted Site EUI", use_container_width=True)
    with b2:
        if os.path.exists(chi_bee):
            with st.container(border=True):
                st.markdown('<div class="card-tag chi">CHI &nbsp;/&nbsp; DIRECTIONAL FEATURE IMPACT</div>', unsafe_allow_html=True)
                st.image(chi_bee, caption="Chicago — Directional impact of physical attributes on predicted Site EUI", use_container_width=True)

    st.divider()
    section_heading("POLICY SYNTHESIS", "Data-Driven Municipal Decarbonization Priorities")

    def get_val(feat, city_idx):
        return shap_lookup.get(feat, (0.0, 0.0))[city_idx]

    p_col1, p_col2 = st.columns(2, gap="medium")
    with p_col1:
        st.markdown(
            f"""
            <div class="policy-card nyc">
                <div class="card-tag nyc">NYC POLICY BRIEF</div>
                <h4>New York City Retrofit Priorities</h4>
                <ul>
                    <li><strong>Aging Residential Stock (<code>Multifamily Housing</code>):</strong> Across NYC's dominant
                        older building inventory, <code>building_age</code> (<strong>{get_val('building_age', 0):.2f} kWh/m²</strong>)
                        and multifamily classification (<strong>{get_val('Type: Multifamily Housing', 0):.2f} kWh/m²</strong>)
                        represent the highest-leverage intervention targets.</li>
                    <li><strong>Building Scale &amp; Heating Envelope:</strong> Combined with <code>log_gfa_m2</code>
                        (<strong>{get_val('log_gfa_m2', 0):.2f} kWh/m²</strong>) and public-sector schools/offices,
                        boiler modernization and facade insulation deliver the largest city-wide emissions reduction.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p_col2:
        st.markdown(
            f"""
            <div class="policy-card chi">
                <div class="card-tag chi">CHICAGO POLICY BRIEF</div>
                <h4>Chicago Retrofit Priorities</h4>
                <ul>
                    <li><strong>Commercial Food, Hospitality &amp; Healthcare:</strong> <code>Retail &amp; Food</code>
                        (<strong>{get_val('Type: Retail & Food', 1):.2f} kWh/m²</strong>), <code>Healthcare &amp; Lab</code>
                        (<strong>{get_val('Type: Healthcare & Lab', 1):.2f} kWh/m²</strong>), and <code>Hotel</code>
                        (<strong>{get_val('Type: Hotel', 1):.2f} kWh/m²</strong>) dominate unit energy intensity risk.</li>
                    <li><strong>Harsh Winter Climate &amp; Mid-Century Large Stock (1960–1979):</strong> Given steep heating loads
                        and large floorplate sensitivity (<code>log_gfa_m2</code>: <strong>{get_val('log_gfa_m2', 1):.2f} kWh/m²</strong>),
                        commercial HVAC optimization and waste-heat recovery should take top budget priority.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if t_shap is not None:
        st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)
        st.download_button(
            label="Export SHAP Importance Table (CSV)",
            data=t_shap.to_csv(index=False).encode("utf-8"),
            file_name="shap_importance_table.csv",
            mime="text/csv",
        )