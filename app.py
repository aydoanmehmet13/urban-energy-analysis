import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# PAGE CONFIGURATION & URBAN ARCHITECTURAL PALETTE
# ==============================================================================
st.set_page_config(
    page_title="Urban Energy Observatory | NYC vs. Chicago",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = "data/processed/nyc_chicago_clean.csv"
MODELS_DIR = "models"
TABLES_DIR = "reports/tables"
FIGURES_DIR = "reports/figures"

RISK_THRESHOLD = 279.5
REF_YEAR = 2023

PALETTE = {
    "bg": "#EBF0F6",
    "surface": "#FFFFFF",
    "border": "#CBD5E1",
    "border_soft": "#E2E8F0",
    "navy": "#0D1B2A",
    "navy_mid": "#162C46",
    "ink": "#0F1E2E",
    "body": "#2C3E50",
    "muted": "#5A6B7D",
    "nyc": "#0284C7",        # Urban Sapphire Blue
    "chicago": "#D94826",    # Architectural Terracotta
    "amber": "#D97706",      # Warm Window Amber
    "safe": "#0F8A61",       # Emerald Green
    "danger": "#C81E1E",     # Alert Crimson
    "grid": "#E5EBF2",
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

BOTTOM_SKYLINE_URI = "data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A//www.w3.org/2000/svg%22%20viewBox%3D%220%200%201440%20160%22%20preserveAspectRatio%3D%22none%22%3E%3Cpath%20fill%3D%22%230F243B%22%20fill-opacity%3D%220.055%22%20d%3D%22M0%2C160%20L0%2C122%20L28%2C122%20L28%2C96%20L52%2C96%20L52%2C115%20L74%2C115%20L74%2C78%20L88%2C78%20L88%2C68%20L96%2C68%20L96%2C42%20L100%2C42%20L100%2C24%20L103%2C24%20L103%2C42%20L107%2C42%20L107%2C68%20L115%2C68%20L115%2C78%20L128%2C78%20L128%2C118%20L156%2C118%20L156%2C92%20L194%2C92%20L194%2C110%20L220%2C110%20L220%2C82%20L254%2C82%20L254%2C124%20L290%2C124%20L290%2C104%20L322%2C104%20L322%2C64%20L348%2C64%20L348%2C54%20L362%2C54%20L362%2C64%20L388%2C64%20L388%2C112%20L420%2C112%20L420%2C98%20L456%2C98%20L456%2C120%20L492%2C120%20L492%2C76%20L528%2C76%20L528%2C114%20L568%2C114%20L568%2C88%20L602%2C88%20L602%2C126%20L646%2C126%20L646%2C94%20L682%2C94%20L682%2C58%20L704%2C58%20L704%2C36%20L710%2C36%20L710%2C16%20L713%2C16%20L713%2C36%20L724%2C36%20L724%2C16%20L727%2C16%20L727%2C36%20L734%2C36%20L734%2C58%20L758%2C58%20L758%2C102%20L794%2C102%20L794%2C84%20L828%2C84%20L828%2C118%20L866%2C118%20L866%2C70%20L892%2C70%20L900%2C32%20L922%2C32%20L930%2C70%20L946%2C70%20L946%2C112%20L988%2C112%20L988%2C90%20L1026%2C90%20L1026%2C122%20L1068%2C122%20L1068%2C80%20L1106%2C80%20L1106%2C108%20L1144%2C108%20L1144%2C62%20L1176%2C62%20L1176%2C104%20L1218%2C104%20L1218%2C86%20L1258%2C86%20L1258%2C116%20L1296%2C116%20L1296%2C72%20L1336%2C72%20L1336%2C110%20L1378%2C110%20L1378%2C94%20L1412%2C94%20L1412%2C120%20L1440%2C120%20L1440%2C160%20Z%22/%3E%3C/svg%3E"


# ==============================================================================
# CUSTOM URBAN BLUEPRINT & SKYLINE CSS
# ==============================================================================
def inject_urban_blueprint_css():
    css = """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600;700&family=Space+Grotesk:wght@600;700&display=swap');

        /* ==================================================================
           1. MAIN ARCHITECTURAL BLUEPRINT CANVAS (GRID + SKYLINE SILHOUETTE)
           ================================================================== */
        .stApp {
            background-color: #EBF0F6;
            background-image:
                url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A//www.w3.org/2000/svg%22%20viewBox%3D%220%200%201440%20160%22%20preserveAspectRatio%3D%22none%22%3E%3Cpath%20fill%3D%22%230F243B%22%20fill-opacity%3D%220.055%22%20d%3D%22M0%2C160%20L0%2C122%20L28%2C122%20L28%2C96%20L52%2C96%20L52%2C115%20L74%2C115%20L74%2C78%20L88%2C78%20L88%2C68%20L96%2C68%20L96%2C42%20L100%2C42%20L100%2C24%20L103%2C24%20L103%2C42%20L107%2C42%20L107%2C68%20L115%2C68%20L115%2C78%20L128%2C78%20L128%2C118%20L156%2C118%20L156%2C92%20L194%2C92%20L194%2C110%20L220%2C110%20L220%2C82%20L254%2C82%20L254%2C124%20L290%2C124%20L290%2C104%20L322%2C104%20L322%2C64%20L348%2C64%20L348%2C54%20L362%2C54%20L362%2C64%20L388%2C64%20L388%2C112%20L420%2C112%20L420%2C98%20L456%2C98%20L456%2C120%20L492%2C120%20L492%2C76%20L528%2C76%20L528%2C114%20L568%2C114%20L568%2C88%20L602%2C88%20L602%2C126%20L646%2C126%20L646%2C94%20L682%2C94%20L682%2C58%20L704%2C58%20L704%2C36%20L710%2C36%20L710%2C16%20L713%2C16%20L713%2C36%20L724%2C36%20L724%2C16%20L727%2C16%20L727%2C36%20L734%2C36%20L734%2C58%20L758%2C58%20L758%2C102%20L794%2C102%20L794%2C84%20L828%2C84%20L828%2C118%20L866%2C118%20L866%2C70%20L892%2C70%20L900%2C32%20L922%2C32%20L930%2C70%20L946%2C70%20L946%2C112%20L988%2C112%20L988%2C90%20L1026%2C90%20L1026%2C122%20L1068%2C122%20L1068%2C80%20L1106%2C80%20L1106%2C108%20L1144%2C108%20L1144%2C62%20L1176%2C62%20L1176%2C104%20L1218%2C104%20L1218%2C86%20L1258%2C86%20L1258%2C116%20L1296%2C116%20L1296%2C72%20L1336%2C72%20L1336%2C110%20L1378%2C110%20L1378%2C94%20L1412%2C94%20L1412%2C120%20L1440%2C120%20L1440%2C160%20Z%22/%3E%3C/svg%3E"),
                linear-gradient(to right, rgba(15, 36, 59, 0.055) 1px, transparent 1px),
                linear-gradient(to bottom, rgba(15, 36, 59, 0.055) 1px, transparent 1px),
                linear-gradient(to right, rgba(15, 36, 59, 0.025) 1px, transparent 1px),
                linear-gradient(to bottom, rgba(15, 36, 59, 0.025) 1px, transparent 1px),
                linear-gradient(180deg, #E3ECF5 0%, #EEF3F8 45%, #E6EDF4 100%);
            background-size:
                100% 155px,
                120px 120px,
                120px 120px,
                24px 24px,
                24px 24px,
                100% 100%;
            background-position:
                bottom center,
                top left,
                top left,
                top left,
                top left,
                top left;
            background-repeat:
                repeat-x,
                repeat,
                repeat,
                repeat,
                repeat,
                no-repeat;
            background-attachment:
                fixed,
                scroll,
                scroll,
                scroll,
                scroll,
                fixed;
            color: #0F1E2E;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        header[data-testid="stHeader"] {
            background: rgba(227, 236, 245, 0.80) !important;
            backdrop-filter: blur(8px);
            border-bottom: 1px solid rgba(15, 36, 59, 0.08);
        }

        /* Full-width responsive workspace */
        .block-container {
            max-width: 100% !important;
            padding-top: 1.4rem !important;
            padding-bottom: 3.5rem !important;
            padding-left: 2.2rem !important;
            padding-right: 2.2rem !important;
        }

        h1, h2, h3, h4 {
            font-family: 'Space Grotesk', sans-serif !important;
            color: #0F1E2E !important;
            letter-spacing: -0.02em;
        }

        /* ==================================================================
           2. ARCHITECTURAL DARK-NAVY SIDEBAR (BLUEPRINT DRAFTING PANEL)
           ================================================================== */
        [data-testid="stSidebar"] {
            background-color: #0D1B2A !important;
            background-image:
                linear-gradient(to right, rgba(255, 255, 255, 0.035) 1px, transparent 1px),
                linear-gradient(to bottom, rgba(255, 255, 255, 0.035) 1px, transparent 1px),
                linear-gradient(180deg, #0B1624 0%, #11253C 100%) !important;
            background-size: 28px 28px, 28px 28px, 100% 100%;
            border-right: 1px solid #213A56;
        }
        [data-testid="stSidebar"] > div:first-child {
            padding-top: 1.2rem;
        }
        [data-testid="stSidebar"] * {
            color: #E2E8F0;
        }
        .sb-brand {
            border-bottom: 1px solid rgba(148, 163, 184, 0.22);
            padding-bottom: 0.9rem;
            margin-bottom: 1rem;
        }
        .sb-kicker {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.68rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #38BDF8 !important;
            font-weight: 600;
            margin-bottom: 0.25rem;
        }
        .sb-title {
            font-family: 'Space Grotesk', sans-serif !important;
            font-size: 1.18rem;
            font-weight: 700;
            color: #FFFFFF !important;
            line-height: 1.25;
            margin: 0;
        }
        .sb-card {
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-left: 3px solid #38BDF8;
            border-radius: 6px;
            padding: 0.72rem 0.85rem;
            margin-bottom: 0.65rem;
        }
        .sb-card.chi { border-left-color: #F97316; }
        .sb-card.amber { border-left-color: #FBBF24; }
        .sb-card.neutral { border-left-color: #94A3B8; }
        .sb-card-lbl {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.66rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94A3B8 !important;
            margin-bottom: 0.2rem;
        }
        .sb-card-val {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.32rem;
            font-weight: 700;
            color: #FFFFFF !important;
            line-height: 1.15;
        }
        .sb-card-sub {
            font-size: 0.72rem;
            color: #94A3B8 !important;
            margin-top: 0.15rem;
        }
        .sb-grid-2 {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.55rem;
        }
        .sb-section-lbl {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.68rem;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: #94A3B8 !important;
            margin: 1.05rem 0 0.5rem 0;
            padding-top: 0.85rem;
            border-top: 1px solid rgba(148, 163, 184, 0.18);
        }
        .sb-status {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            background: rgba(16, 185, 129, 0.14);
            border: 1px solid rgba(16, 185, 129, 0.35);
            color: #6EE7B7 !important;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.73rem;
            font-weight: 600;
            padding: 0.32rem 0.65rem;
            border-radius: 5px;
            width: 100%;
            box-sizing: border-box;
        }
        .sb-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #34D399;
            display: inline-block;
        }
        .sb-feat {
            display: flex;
            justify-content: space-between;
            align-items: center;
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 5px;
            padding: 0.38rem 0.6rem;
            margin-bottom: 0.38rem;
            font-size: 0.76rem;
        }
        .sb-feat code {
            font-family: 'JetBrains Mono', monospace;
            color: #7DD3FC !important;
            background: transparent !important;
            font-size: 0.74rem;
            padding: 0;
        }
        .sb-feat span {
            color: #94A3B8 !important;
            font-size: 0.72rem;
        }
        .sb-note {
            font-size: 0.73rem;
            line-height: 1.45;
            color: #94A3B8 !important;
            margin-top: 0.7rem;
            padding: 0.6rem 0.7rem;
            background: rgba(15, 23, 42, 0.45);
            border-radius: 5px;
            border: 1px dashed rgba(148, 163, 184, 0.25);
        }

        /* ==================================================================
           3. URBAN SKYLINE HERO BANNER (COMPACT & ARCHITECTURAL)
           ================================================================== */
        .skyline-hero {
            position: relative;
            overflow: hidden;
            background: linear-gradient(125deg, #0B192C 0%, #132B47 52%, #1C3E61 100%);
            border: 1px solid #234263;
            border-radius: 10px;
            padding: 1.35rem 1.8rem 1.25rem 1.8rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 8px 24px rgba(13, 27, 42, 0.14);
        }
        .skyline-hero::before {
            content: "";
            position: absolute;
            inset: 0;
            background-image:
                linear-gradient(to right, rgba(255,255,255,0.04) 1px, transparent 1px),
                linear-gradient(to bottom, rgba(255,255,255,0.04) 1px, transparent 1px);
            background-size: 32px 32px;
            pointer-events: none;
        }
        .skyline-svg-wrap {
            position: absolute;
            right: 0;
            bottom: 0;
            width: 52%;
            max-width: 620px;
            height: 100%;
            pointer-events: none;
            opacity: 0.92;
            display: flex;
            align-items: flex-end;
            justify-content: flex-end;
        }
        .hero-content {
            position: relative;
            z-index: 2;
            max-width: 68%;
        }
        @media (max-width: 960px) {
            .hero-content { max-width: 100%; }
            .skyline-svg-wrap { opacity: 0.28; width: 100%; }
        }
        .hero-kicker {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            letter-spacing: 0.11em;
            text-transform: uppercase;
            color: #38BDF8;
            font-weight: 600;
            margin-bottom: 0.35rem;
        }
        .hero-title {
            font-family: 'Space Grotesk', sans-serif !important;
            font-size: 1.85rem;
            font-weight: 700;
            color: #FFFFFF !important;
            line-height: 1.15;
            margin: 0 0 0.4rem 0;
            letter-spacing: -0.025em;
        }
        .hero-sub {
            font-size: 0.90rem;
            color: #CBD5E1;
            margin: 0;
            line-height: 1.45;
        }
        .hero-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-top: 0.75rem;
        }
        .h-badge {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.70rem;
            font-weight: 600;
            padding: 0.22rem 0.58rem;
            border-radius: 4px;
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.16);
            color: #E2E8F0;
        }
        .h-badge.nyc { border-color: rgba(56, 189, 248, 0.5); color: #7DD3FC; }
        .h-badge.chi { border-color: rgba(249, 115, 22, 0.55); color: #FDBA74; }

        /* ==================================================================
           4. SLEEK ARCHITECTURAL NAVIGATION TABS (ROBUST BASEWEB SELECTORS)
           ================================================================== */
        [data-baseweb="tab-list"] {
            background: #FFFFFF !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 8px !important;
            padding: 0.32rem !important;
            gap: 0.35rem !important;
            box-shadow: 0 2px 8px rgba(15, 30, 46, 0.05);
            margin-bottom: 1.15rem !important;
        }
        button[data-baseweb="tab"] {
            font-family: 'Space Grotesk', sans-serif !important;
            font-size: 0.92rem !important;
            font-weight: 600 !important;
            color: #475569 !important;
            background: transparent !important;
            border-radius: 6px !important;
            padding: 0.55rem 1.15rem !important;
            border: none !important;
            transition: all 0.16s ease !important;
        }
        button[data-baseweb="tab"]:hover {
            color: #0F1E2E !important;
            background: #F1F5F9 !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            background: #0D1B2A !important;
            color: #FFFFFF !important;
            box-shadow: 0 2px 6px rgba(13, 27, 42, 0.22) !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] p {
            color: #FFFFFF !important;
            font-weight: 600 !important;
        }
        [data-baseweb="tab-highlight"],
        [data-baseweb="tab-border"] {
            display: none !important;
        }

        /* ==================================================================
           5. FLOATING ARCHITECTURAL CARDS & RESULT PANELS
           ================================================================== */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: rgba(255, 255, 255, 0.97) !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 9px !important;
            padding: 1.05rem 1.25rem !important;
            box-shadow: 0 4px 14px rgba(15, 30, 46, 0.055) !important;
        }

        .sec-head {
            margin: 0.15rem 0 0.85rem 0;
        }
        .sec-kicker {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.71rem;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #0284C7;
            font-weight: 700;
            margin-bottom: 0.15rem;
        }
        .sec-title {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.32rem;
            font-weight: 700;
            color: #0F1E2E;
            margin: 0;
        }
        .sec-desc {
            font-size: 0.88rem;
            color: #5A6B7D;
            margin-top: 0.2rem;
        }

        /* Unified Card Top Stripe & Header */
        .card-accent {
            height: 4px;
            border-radius: 4px;
            margin: -0.25rem 0 0.8rem 0;
        }
        .card-accent.nyc { background: linear-gradient(90deg, #0284C7, #38BDF8); }
        .card-accent.chi { background: linear-gradient(90deg, #D94826, #F97316); }
        .card-accent.gap { background: linear-gradient(90deg, #0D1B2A, #475569); }

        .card-kicker {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 0.25rem;
        }
        .card-kicker.nyc { color: #0284C7; }
        .card-kicker.chi { color: #D94826; }
        .card-kicker.gap { color: #0D1B2A; }

        .eui-readout {
            font-family: 'JetBrains Mono', monospace;
            font-size: 2.1rem;
            font-weight: 700;
            color: #0F1E2E;
            line-height: 1.1;
            margin: 0.1rem 0 0.25rem 0;
        }
        .eui-unit {
            font-size: 0.92rem;
            font-weight: 500;
            color: #5A6B7D;
            margin-left: 0.25rem;
        }
        .eui-sub {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.79rem;
            color: #5A6B7D;
            margin-bottom: 0.7rem;
        }

        .risk-banner {
            font-family: 'Inter', sans-serif;
            font-size: 0.82rem;
            font-weight: 600;
            padding: 0.42rem 0.75rem;
            border-radius: 6px;
            margin-bottom: 0.35rem;
        }
        .risk-low { background: #E6F6F0; color: #0B6B4A; border: 1px solid #A7DFCA; }
        .risk-mod { background: #FEF4E2; color: #9A5506; border: 1px solid #F3CC8A; }
        .risk-high { background: #FDEAEA; color: #9B1C1C; border: 1px solid #F3B2B2; }

        .load-table {
            width: 100%;
            border-collapse: collapse;
            margin: 0.4rem 0 0.75rem 0;
            font-size: 0.86rem;
        }
        .load-table td {
            padding: 0.5rem 0;
            border-bottom: 1px solid #E2E8F0;
            color: #2C3E50;
        }
        .load-table tr:last-child td {
            border-bottom: none;
            font-weight: 700;
            color: #0F1E2E;
        }
        .load-table td.val {
            text-align: right;
            font-family: 'JetBrains Mono', monospace;
            font-weight: 700;
            color: #0F1E2E;
        }

        .urban-note {
            background: #F4F7FA;
            border: 1px solid #D6E1EC;
            border-left: 3px solid #0D1B2A;
            border-radius: 5px;
            padding: 0.68rem 0.85rem;
            font-size: 0.81rem;
            line-height: 1.5;
            color: #2C3E50;
            margin-top: 0.45rem;
        }
        .urban-note.warn {
            background: #FFF8EB;
            border-color: #F3D59B;
            border-left-color: #D97706;
            margin-bottom: 0.8rem;
        }

        /* Filtered KPI Tiles (Tab 2) */
        .kpi-tile {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-top: 3px solid #0D1B2A;
            border-radius: 8px;
            padding: 0.85rem 1.05rem;
            box-shadow: 0 2px 8px rgba(15, 30, 46, 0.045);
        }
        .kpi-tile.nyc { border-top-color: #0284C7; }
        .kpi-tile.chi { border-top-color: #D94826; }
        .kpi-tile.amber { border-top-color: #D97706; }
        .kpi-tile-lbl {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.70rem;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: #5A6B7D;
        }
        .kpi-tile-val {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.48rem;
            font-weight: 700;
            color: #0F1E2E;
            margin-top: 0.2rem;
        }

        /* Policy Cards (Tab 4) */
        .policy-box {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 8px;
            padding: 1.25rem 1.45rem;
            box-shadow: 0 3px 12px rgba(15, 30, 46, 0.05);
            height: 100%;
        }
        .policy-box.nyc { border-left: 5px solid #0284C7; }
        .policy-box.chi { border-left: 5px solid #D94826; }
        .policy-box h4 {
            margin: 0.1rem 0 0.7rem 0;
            font-size: 1.08rem;
        }
        .policy-box ul {
            margin: 0;
            padding-left: 1.15rem;
        }
        .policy-box li {
            margin-bottom: 0.6rem;
            font-size: 0.89rem;
            line-height: 1.55;
            color: #2C3E50;
        }
        .policy-box code {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.80rem;
            background: #EEF3F8;
            color: #0F1E2E;
            padding: 0.1rem 0.35rem;
            border-radius: 4px;
        }

        /* Crisp Widget Labels & Buttons */
        .stSelectbox label, .stNumberInput label, .stSlider label,
        .stMultiSelect label, .stRadio label, .stCheckbox label {
            font-family: 'Inter', sans-serif !important;
            font-size: 0.82rem !important;
            font-weight: 600 !important;
            color: #0F1E2E !important;
        }
        .stDownloadButton button {
            font-family: 'Space Grotesk', sans-serif !important;
            font-weight: 600 !important;
            background: #0D1B2A !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 6px !important;
            padding: 0.5rem 1.2rem !important;
        }
        .stDownloadButton button:hover {
            background: #0284C7 !important;
        }
        hr {
            border-color: #CBD5E1 !important;
            margin: 1.4rem 0 !important;
        }
        </style>
        """.replace("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A//www.w3.org/2000/svg%22%20viewBox%3D%220%200%201440%20160%22%20preserveAspectRatio%3D%22none%22%3E%3Cpath%20fill%3D%22%230F243B%22%20fill-opacity%3D%220.055%22%20d%3D%22M0%2C160%20L0%2C122%20L28%2C122%20L28%2C96%20L52%2C96%20L52%2C115%20L74%2C115%20L74%2C78%20L88%2C78%20L88%2C68%20L96%2C68%20L96%2C42%20L100%2C42%20L100%2C24%20L103%2C24%20L103%2C42%20L107%2C42%20L107%2C68%20L115%2C68%20L115%2C78%20L128%2C78%20L128%2C118%20L156%2C118%20L156%2C92%20L194%2C92%20L194%2C110%20L220%2C110%20L220%2C82%20L254%2C82%20L254%2C124%20L290%2C124%20L290%2C104%20L322%2C104%20L322%2C64%20L348%2C64%20L348%2C54%20L362%2C54%20L362%2C64%20L388%2C64%20L388%2C112%20L420%2C112%20L420%2C98%20L456%2C98%20L456%2C120%20L492%2C120%20L492%2C76%20L528%2C76%20L528%2C114%20L568%2C114%20L568%2C88%20L602%2C88%20L602%2C126%20L646%2C126%20L646%2C94%20L682%2C94%20L682%2C58%20L704%2C58%20L704%2C36%20L710%2C36%20L710%2C16%20L713%2C16%20L713%2C36%20L724%2C36%20L724%2C16%20L727%2C16%20L727%2C36%20L734%2C36%20L734%2C58%20L758%2C58%20L758%2C102%20L794%2C102%20L794%2C84%20L828%2C84%20L828%2C118%20L866%2C118%20L866%2C70%20L892%2C70%20L900%2C32%20L922%2C32%20L930%2C70%20L946%2C70%20L946%2C112%20L988%2C112%20L988%2C90%20L1026%2C90%20L1026%2C122%20L1068%2C122%20L1068%2C80%20L1106%2C80%20L1106%2C108%20L1144%2C108%20L1144%2C62%20L1176%2C62%20L1176%2C104%20L1218%2C104%20L1218%2C86%20L1258%2C86%20L1258%2C116%20L1296%2C116%20L1296%2C72%20L1336%2C72%20L1336%2C110%20L1378%2C110%20L1378%2C94%20L1412%2C94%20L1412%2C120%20L1440%2C120%20L1440%2C160%20Z%22/%3E%3C/svg%3E", BOTTOM_SKYLINE_URI)
    st.markdown(css, unsafe_allow_html=True)


def apply_urban_plotly(fig, height=None, title=None):
    """Consistent architectural styling for Plotly charts."""
    updates = dict(
        font=dict(family="Inter, sans-serif", color=PALETTE["ink"], size=12),
        paper_bgcolor=PALETTE["surface"],
        plot_bgcolor="#FAFBFD",
        hoverlabel=dict(
            bgcolor=PALETTE["navy"],
            font_color="#FFFFFF",
            font_family="Inter, sans-serif",
            bordercolor=PALETTE["navy"],
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            title_text="",
            font=dict(size=11.5, color=PALETTE["body"]),
        ),
        margin=dict(l=46, r=20, t=56, b=42),
    )
    if height is not None:
        updates["height"] = height
    if title is not None:
        updates["title"] = dict(
            text=title,
            font=dict(family="Space Grotesk, sans-serif", size=15, color=PALETTE["ink"]),
            x=0.0,
            xanchor="left",
        )
    fig.update_layout(**updates)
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
    desc_html = f'<div class="sec-desc">{desc}</div>' if desc else ""
    st.markdown(
        f"""
        <div class="sec-head">
            <div class="sec-kicker">{kicker}</div>
            <h3 class="sec-title">{title}</h3>
            {desc_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_skyline_hero():
    """Renders the architectural NYC + Chicago skyline header banner with illuminated windows."""
    skyline_svg = """
    <svg viewBox="0 0 640 165" width="100%" height="100%" preserveAspectRatio="xMaxYMax meet" xmlns="http://www.w3.org/2000/svg">
      <line x1="20" y1="158" x2="635" y2="158" stroke="#38BDF8" stroke-opacity="0.35" stroke-width="1"/>
      <line x1="20" y1="110" x2="635" y2="110" stroke="#38BDF8" stroke-opacity="0.10" stroke-dasharray="4 4" stroke-width="1"/>
      <line x1="20" y1="62" x2="635" y2="62" stroke="#38BDF8" stroke-opacity="0.10" stroke-dasharray="4 4" stroke-width="1"/>

      <!-- Distant background skyline -->
      <rect x="48" y="96" width="32" height="62" fill="#0A1727" stroke="#284B6E" stroke-width="1"/>
      <rect x="135" y="84" width="38" height="74" fill="#0A1727" stroke="#284B6E" stroke-width="1"/>
      <rect x="268" y="76" width="44" height="82" fill="#0A1727" stroke="#284B6E" stroke-width="1"/>
      <rect x="448" y="88" width="40" height="70" fill="#0A1727" stroke="#284B6E" stroke-width="1"/>
      <rect x="572" y="92" width="42" height="66" fill="#0A1727" stroke="#284B6E" stroke-width="1"/>

      <!-- NYC One World Trade Center -->
      <line x1="112" y1="10" x2="112" y2="34" stroke="#7DD3FC" stroke-width="2"/>
      <polygon points="102,34 122,34 128,158 96,158" fill="#102842" stroke="#38BDF8" stroke-opacity="0.6" stroke-width="1.2"/>
      <polygon points="102,34 112,34 112,158 96,158" fill="#16385B" fill-opacity="0.7"/>
      <rect x="105" y="48" width="4" height="4" fill="#7DD3FC" fill-opacity="0.85"/>
      <rect x="114" y="56" width="4" height="4" fill="#FBBF24" fill-opacity="0.85"/>
      <rect x="104" y="70" width="4" height="4" fill="#7DD3FC" fill-opacity="0.7"/>
      <rect x="115" y="84" width="4" height="4" fill="#7DD3FC" fill-opacity="0.7"/>
      <rect x="104" y="102" width="4" height="4" fill="#FBBF24" fill-opacity="0.8"/>
      <rect x="114" y="118" width="4" height="4" fill="#7DD3FC" fill-opacity="0.75"/>

      <!-- NYC Setback Tower -->
      <line x1="212" y1="26" x2="212" y2="46" stroke="#7DD3FC" stroke-width="1.6"/>
      <rect x="204" y="46" width="16" height="14" fill="#122E4B" stroke="#38BDF8" stroke-opacity="0.55" stroke-width="1"/>
      <rect x="196" y="60" width="32" height="24" fill="#122E4B" stroke="#38BDF8" stroke-opacity="0.55" stroke-width="1"/>
      <rect x="186" y="84" width="52" height="74" fill="#102842" stroke="#38BDF8" stroke-opacity="0.55" stroke-width="1.1"/>
      <rect x="194" y="94" width="6" height="4" fill="#FBBF24" fill-opacity="0.85"/>
      <rect x="206" y="94" width="6" height="4" fill="#7DD3FC" fill-opacity="0.7"/>
      <rect x="220" y="106" width="6" height="4" fill="#FBBF24" fill-opacity="0.8"/>
      <rect x="194" y="118" width="6" height="4" fill="#7DD3FC" fill-opacity="0.75"/>
      <rect x="208" y="130" width="6" height="4" fill="#FBBF24" fill-opacity="0.85"/>

      <!-- Mid-rise Block -->
      <rect x="242" y="108" width="36" height="50" fill="#143250" stroke="#38BDF8" stroke-opacity="0.4" stroke-width="1"/>
      <rect x="250" y="118" width="5" height="4" fill="#FBBF24" fill-opacity="0.75"/>
      <rect x="262" y="128" width="5" height="4" fill="#7DD3FC" fill-opacity="0.6"/>

      <!-- Chicago Willis Tower -->
      <line x1="364" y1="8" x2="364" y2="34" stroke="#FDBA74" stroke-width="1.8"/>
      <line x1="382" y1="8" x2="382" y2="34" stroke="#FDBA74" stroke-width="1.8"/>
      <rect x="356" y="34" width="34" height="28" fill="#15283E" stroke="#F97316" stroke-opacity="0.65" stroke-width="1.1"/>
      <rect x="346" y="62" width="54" height="32" fill="#12243A" stroke="#F97316" stroke-opacity="0.65" stroke-width="1.1"/>
      <rect x="336" y="94" width="74" height="64" fill="#0F1F33" stroke="#F97316" stroke-opacity="0.65" stroke-width="1.2"/>
      <rect x="364" y="44" width="5" height="3.5" fill="#FBBF24" fill-opacity="0.9"/>
      <rect x="376" y="50" width="5" height="3.5" fill="#FDBA74" fill-opacity="0.8"/>
      <rect x="354" y="72" width="6" height="3.5" fill="#FBBF24" fill-opacity="0.85"/>
      <rect x="372" y="72" width="6" height="3.5" fill="#FDBA74" fill-opacity="0.75"/>
      <rect x="386" y="82" width="6" height="3.5" fill="#FBBF24" fill-opacity="0.85"/>
      <rect x="346" y="106" width="6" height="4" fill="#FDBA74" fill-opacity="0.85"/>
      <rect x="362" y="116" width="6" height="4" fill="#FBBF24" fill-opacity="0.9"/>
      <rect x="380" y="106" width="6" height="4" fill="#FBBF24" fill-opacity="0.75"/>
      <rect x="394" y="126" width="6" height="4" fill="#FDBA74" fill-opacity="0.85"/>
      <rect x="352" y="136" width="6" height="4" fill="#FBBF24" fill-opacity="0.8"/>

      <!-- Chicago John Hancock Tower -->
      <line x1="510" y1="20" x2="510" y2="42" stroke="#FDBA74" stroke-width="1.5"/>
      <line x1="526" y1="20" x2="526" y2="42" stroke="#FDBA74" stroke-width="1.5"/>
      <polygon points="502,42 534,42 548,158 488,158" fill="#112236" stroke="#F97316" stroke-opacity="0.65" stroke-width="1.2"/>
      <line x1="502" y1="42" x2="538" y2="82" stroke="#F97316" stroke-opacity="0.45" stroke-width="1"/>
      <line x1="534" y1="42" x2="498" y2="82" stroke="#F97316" stroke-opacity="0.45" stroke-width="1"/>
      <line x1="498" y1="82" x2="543" y2="122" stroke="#F97316" stroke-opacity="0.45" stroke-width="1"/>
      <line x1="538" y1="82" x2="493" y2="122" stroke="#F97316" stroke-opacity="0.45" stroke-width="1"/>
      <line x1="493" y1="122" x2="548" y2="158" stroke="#F97316" stroke-opacity="0.45" stroke-width="1"/>
      <line x1="543" y1="122" x2="488" y2="158" stroke="#F97316" stroke-opacity="0.45" stroke-width="1"/>
      <rect x="513" y="54" width="6" height="3.5" fill="#FBBF24" fill-opacity="0.9"/>
      <rect x="506" y="96" width="6" height="3.5" fill="#FDBA74" fill-opacity="0.85"/>
      <rect x="522" y="132" width="6" height="3.5" fill="#FBBF24" fill-opacity="0.85"/>

      <!-- Foreground urban mid-rises -->
      <rect x="418" y="114" width="38" height="44" fill="#162E49" stroke="#F97316" stroke-opacity="0.4" stroke-width="1"/>
      <rect x="556" y="112" width="36" height="46" fill="#162E49" stroke="#F97316" stroke-opacity="0.4" stroke-width="1"/>
      <rect x="598" y="124" width="30" height="34" fill="#10253C" stroke="#38BDF8" stroke-opacity="0.35" stroke-width="1"/>
    </svg>
    """
    st.markdown(
        f"""
        <div class="skyline-hero">
            <div class="skyline-svg-wrap">{skyline_svg}</div>
            <div class="hero-content">
                <div class="hero-kicker">URBAN ENERGY OBSERVATORY &nbsp;/&nbsp; 2023 MUNICIPAL BENCHMARKING</div>
                <h1 class="hero-title">Cross-City Building Energy Efficiency &amp; Carbon Risk Analysis</h1>
                <p class="hero-sub">
                    Leak-free physical modeling, regularized Tree &amp; SVM benchmarking, cross-city domain-shift
                    transfer audit, and SHAP retrofit policy diagnostics.
                </p>
                <div class="hero-badges">
                    <span class="h-badge nyc">NYC Local Law 84 (&ge;25k ft²)</span>
                    <span class="h-badge chi">Chicago Energy Benchmarking (&ge;50k ft²)</span>
                    <span class="h-badge">4 Leak-Free Physical Inputs</span>
                    <span class="h-badge">Domain Shift &amp; SHAP XAI</span>
                </div>
            </div>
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
        bar_color = PALETTE["amber"]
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
                "bgcolor": "#F4F7FA",
                "borderwidth": 1,
                "bordercolor": PALETTE["border_soft"],
                "steps": [
                    {"range": [0, 25], "color": "rgba(15, 138, 97, 0.14)"},
                    {"range": [25, 50], "color": "rgba(217, 119, 6, 0.15)"},
                    {"range": [50, 100], "color": "rgba(200, 30, 30, 0.14)"},
                ],
                "threshold": {
                    "line": {"color": PALETTE["navy"], "width": 2.5},
                    "thickness": 0.85,
                    "value": 50,
                },
            },
        )
    )
    fig.update_layout(
        height=205,
        margin=dict(l=16, r=16, t=34, b=6),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def make_mini_load_chart(est_nyc_mwh, est_chi_mwh):
    """Compact horizontal bar chart to visually balance the 3rd column inside the simulator."""
    fig = go.Figure(
        go.Bar(
            x=[est_nyc_mwh, est_chi_mwh],
            y=["NYC", "Chicago"],
            orientation="h",
            marker_color=[PALETTE["nyc"], PALETTE["chicago"]],
            text=[f"{est_nyc_mwh:,.0f} MWh", f"{est_chi_mwh:,.0f} MWh"],
            textposition="auto",
            textfont=dict(family="JetBrains Mono, monospace", size=11, color="#FFFFFF"),
        )
    )
    fig.update_layout(
        height=110,
        margin=dict(l=58, r=12, t=12, b=18),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=True, gridcolor=PALETTE["grid"], zeroline=False, tickfont=dict(size=10, color=PALETTE["muted"])),
        yaxis=dict(tickfont=dict(family="Space Grotesk, sans-serif", size=11.5, color=PALETTE["ink"])),
        showlegend=False,
    )
    return fig


def plot_city_map(map_df, center_lat, center_lon, zoom=9.8):
    """Architectural Carto Positron basemap with vivid energy intensity gradient."""
    common_kwargs = dict(
        data_frame=map_df,
        lat="latitude",
        lon="longitude",
        color="site_eui_kwh_m2",
        color_continuous_scale=[
            [0.0, "#0F8A61"],
            [0.35, "#EAB308"],
            [0.65, "#EA580C"],
            [1.0, "#B91C1C"],
        ],
        range_color=[50, 450],
        opacity=0.84,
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
# INITIALIZE STYLES, DATA & SIDEBAR
# ==============================================================================
inject_urban_blueprint_css()

df = load_clean_data()
models = load_models()

if df is None:
    st.error(f"Cleaned dataset not found: `{DATA_PATH}`. Please verify the `data/processed/` directory.")
    st.stop()

nyc_count = int((df["city"] == "NYC").sum())
chi_count = int((df["city"] == "Chicago").sum())

with st.sidebar:
    st.markdown(
        f"""
        <div class="sb-brand">
            <div class="sb-kicker">URBAN BENCHMARKING</div>
            <h2 class="sb-title">Project Summary</h2>
        </div>

        <div class="sb-card neutral">
            <div class="sb-card-lbl">Total Clean Buildings (2023)</div>
            <div class="sb-card-val">{len(df):,}</div>
            <div class="sb-card-sub">Unified metric schema (kWh/m², m²)</div>
        </div>

        <div class="sb-grid-2">
            <div class="sb-card">
                <div class="sb-card-lbl">NYC (LL84)</div>
                <div class="sb-card-val" style="font-size:1.15rem;">{nyc_count:,}</div>
                <div class="sb-card-sub">&ge; 25,000 ft²</div>
            </div>
            <div class="sb-card chi">
                <div class="sb-card-lbl">Chicago</div>
                <div class="sb-card-val" style="font-size:1.15rem;">{chi_count:,}</div>
                <div class="sb-card-sub">&ge; 50,000 ft²</div>
            </div>
        </div>

        <div class="sb-card amber">
            <div class="sb-card-lbl">High-Risk Cutoff (Q75)</div>
            <div class="sb-card-val">{RISK_THRESHOLD:.1f} <span style="font-size:0.78rem;color:#94A3B8;font-weight:500;">kWh/m²</span></div>
            <div class="sb-card-sub">Top 25% energy-intensive cohort</div>
        </div>

        <div class="sb-section-lbl">Active Model Artifacts</div>
        <div class="sb-status">
            <span class="sb-dot"></span> {len(models)} / 6 Regularized Models Loaded
        </div>

        <div class="sb-section-lbl">Leak-Free Physical Inputs</div>
        <div class="sb-feat"><code>log_gfa_m2</code><span>Log Floor Area</span></div>
        <div class="sb-feat"><code>building_age</code><span>2023 &minus; Year Built</span></div>
        <div class="sb-feat"><code>is_campus</code><span>Multi-Building Flag</span></div>
        <div class="sb-feat"><code>property_group</code><span>9 OHE Categories</span></div>

        <div class="sb-note">
            <strong>Leakage Control:</strong> Utility bills, GHG emissions, and ENERGY STAR scores are strictly excluded from all training pipelines.
        </div>
        """,
        unsafe_allow_html=True,
    )

# Render the architectural skyline hero header
render_skyline_hero()


# ==============================================================================
# 4-TAB NAVIGATION
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "01 · Building Simulator",
    "02 · Spatial EDA & Dual Map",
    "03 · Models, Overfitting & Transfer",
    "04 · SHAP & Policy Insights",
])


# ------------------------------------------------------------------------------
# TAB 1: BUILDING ENERGY & CARBON RISK SIMULATOR
# ------------------------------------------------------------------------------
with tab1:
    section_heading(
        "MODULE 01 / LIVE INFERENCE ENGINE",
        "Real-Time Site EUI & High-Risk Screening from Physical Attributes",
        "Adjust the four physical parameters below to compare how the exact same building behaves under New York City vs. Chicago climate and stock regimes.",
    )

    if len(models) < 6:
        st.warning(
            f"Only {len(models)} of 6 model files were found in `models/`. "
            "Please ensure all 6 `.joblib` files are present."
        )
    else:
        with st.container(border=True):
            col_in1, col_in2, col_in3, col_in4 = st.columns([1.45, 1.15, 1.3, 1.1])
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

        if prop_type == "Warehouse & Industrial":
            st.markdown(
                """
                <div class="urban-note warn">
                    <strong>Domain Shift Notice — Unseen Category:</strong> The <code>Warehouse &amp; Industrial</code>
                    category is absent from the Chicago 2023 training dataset (0.0%). Chicago predictions rely on the
                    encoder's unseen-category fallback (<code>handle_unknown='ignore'</code>).
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif gfa_m2 < 4645:
            st.markdown(
                """
                <div class="urban-note warn">
                    <strong>Covariate Shift Notice — Reporting Threshold:</strong> Chicago mandates reporting only for
                    buildings &ge; 50,000 ft² (&approx; 4,645 m²). At this floor area, the Chicago model is extrapolating
                    below its observed training scale.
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
        est_nyc_mwh = (nyc_eui * gfa_m2) / 1000.0
        est_chi_mwh = (chi_eui * gfa_m2) / 1000.0
        est_diff_mwh = est_chi_mwh - est_nyc_mwh

        def risk_banner_html(prob, model_name):
            if prob >= 50.0:
                return f'<div class="risk-banner risk-high">High-Risk Building &nbsp;·&nbsp; {model_name}: {prob:.1f}%</div>'
            if prob >= 25.0:
                return f'<div class="risk-banner risk-mod">Moderate / Borderline Risk &nbsp;·&nbsp; {model_name}: {prob:.1f}% (Base 25%)</div>'
            return f'<div class="risk-banner risk-low">Efficient / Low-Risk Building &nbsp;·&nbsp; {model_name}: {prob:.1f}%</div>'

        st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)
        res_col1, res_col2, res_col3 = st.columns(3, gap="medium")

        with res_col1:
            with st.container(border=True):
                st.markdown(
                    f"""
                    <div class="card-accent nyc"></div>
                    <div class="card-kicker nyc">NEW YORK CITY (NYC) MODEL</div>
                    <div class="eui-readout">{nyc_eui:.1f}<span class="eui-unit">kWh/m²</span></div>
                    <div class="eui-sub">{nyc_eui - RISK_THRESHOLD:+.1f} kWh/m² vs. Q75 threshold ({RISK_THRESHOLD})</div>
                    {risk_banner_html(nyc_risk_prob, clf_choice)}
                    """,
                    unsafe_allow_html=True,
                )
                st.plotly_chart(make_risk_gauge(nyc_risk_prob, "NYC HIGH-RISK PROBABILITY"), use_container_width=True)

        with res_col2:
            with st.container(border=True):
                st.markdown(
                    f"""
                    <div class="card-accent chi"></div>
                    <div class="card-kicker chi">CHICAGO MODEL</div>
                    <div class="eui-readout">{chi_eui:.1f}<span class="eui-unit">kWh/m²</span></div>
                    <div class="eui-sub">{chi_eui - RISK_THRESHOLD:+.1f} kWh/m² vs. Q75 threshold ({RISK_THRESHOLD})</div>
                    {risk_banner_html(chi_risk_prob, clf_choice)}
                    """,
                    unsafe_allow_html=True,
                )
                st.plotly_chart(make_risk_gauge(chi_risk_prob, "CHICAGO HIGH-RISK PROBABILITY"), use_container_width=True)

        with res_col3:
            with st.container(border=True):
                st.markdown(
                    f"""
                    <div class="card-accent gap"></div>
                    <div class="card-kicker gap">CROSS-CITY CLIMATE &amp; STOCK GAP</div>
                    <div class="eui-readout">{diff_eui:+.1f}<span class="eui-unit">kWh/m²</span></div>
                    <div class="eui-sub">Chicago &minus; NYC delta &nbsp;|&nbsp; Building Age: {building_age} yrs</div>
                    <table class="load-table">
                        <tr><td>Est. Annual Load (NYC)</td><td class="val">{est_nyc_mwh:,.0f} MWh/yr</td></tr>
                        <tr><td>Est. Annual Load (Chicago)</td><td class="val">{est_chi_mwh:,.0f} MWh/yr</td></tr>
                        <tr><td>Annual Climate Delta</td><td class="val">{est_diff_mwh:+,.0f} MWh/yr</td></tr>
                    </table>
                    """,
                    unsafe_allow_html=True,
                )
                st.plotly_chart(make_mini_load_chart(est_nyc_mwh, est_chi_mwh), use_container_width=True)
                st.markdown(
                    """
                    <div class="urban-note">
                        <strong>Model Scope:</strong> Baseline physical estimate from 4 municipal attributes
                        (excluding HVAC, occupancy, and insulation). Primary operational output is high-risk screening
                        (ROC-AUC &approx; 0.70–0.73).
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
            annotation_text=f"High-Risk Threshold ({RISK_THRESHOLD} kWh/m²)",
            annotation_font=dict(family="JetBrains Mono, monospace", size=11, color=PALETTE["danger"]),
        )
        apply_urban_plotly(
            fig_sim,
            height=360,
            title=f"Simulated Building ({gfa_m2:,} m², Built {year_built}) vs. City Category Medians",
        )
        fig_sim.update_layout(yaxis_title="Site EUI (kWh/m²)", xaxis_title="")

        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.plotly_chart(fig_sim, use_container_width=True)


# ------------------------------------------------------------------------------
# TAB 2: EXPLORATORY DATA ANALYSIS & SIDE-BY-SIDE DUAL MAP
# ------------------------------------------------------------------------------
with tab2:
    section_heading(
        "MODULE 02 / SPATIAL & DISTRIBUTIONAL AUDIT",
        "Exploratory Data Analysis & Dual-City Energy Map",
        "Inspect building energy density across both municipalities on a shared 50–450 kWh/m² scale alongside usage category and construction era profiles.",
    )

    with st.container(border=True):
        f1, f2 = st.columns([1, 2.2])
        with f1:
            selected_city = st.selectbox("Select City for Map & Summary", ["Both (NYC + Chicago)", "NYC", "Chicago"])
        with f2:
            selected_cats = st.multiselect(
                "Property Category Filter",
                options=PROPERTY_GROUPS,
                default=PROPERTY_GROUPS,
            )

    sub_df = df[df["property_group"].isin(selected_cats)].copy()
    if selected_city != "Both (NYC + Chicago)":
        sub_df = sub_df[sub_df["city"] == selected_city]

    if sub_df.empty:
        st.warning("No buildings match the selected filters.")
    else:
        st.markdown("<div style='height:0.45rem;'></div>", unsafe_allow_html=True)
        k1, k2, k3, k4 = st.columns(4, gap="medium")
        tiles = [
            (k1, "", "Filtered Buildings", f"{len(sub_df):,}"),
            (k2, "nyc", "Median Floor Area", f"{sub_df['gfa_m2'].median():,.0f} m²"),
            (k3, "chi", "Median Site EUI", f"{sub_df['site_eui_kwh_m2'].median():.1f} kWh/m²"),
            (k4, "amber", "High-Risk Share", f"{sub_df['high_risk_eui_global'].mean() * 100:.1f}%"),
        ]
        for col_obj, accent_cls, lbl, val in tiles:
            with col_obj:
                st.markdown(
                    f"""
                    <div class="kpi-tile {accent_cls}">
                        <div class="kpi-tile-lbl">{lbl}</div>
                        <div class="kpi-tile-val">{val}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)
        section_heading(
            "GEOSPATIAL COMPARISON",
            "Spatial Energy Intensity Map (Shared Color Scale: 50–450 kWh/m²)",
            "Coordinates are retained exclusively for spatial exploration and excluded from predictive models to preserve cross-city generalizability.",
        )

        def render_single_city_map(target_city, max_points=1800):
            geo_df = sub_df[sub_df["city"] == target_city].dropna(subset=["latitude", "longitude"]).copy()
            geo_df = geo_df[
                (geo_df["latitude"].between(40.0, 42.5))
                & (geo_df["longitude"].between(-88.5, -73.0))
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
                key=f"map_{target_city}",
            )
            pct = (sample_n / len(geo_df)) * 100
            st.caption(f"**{target_city}:** Displaying {sample_n:,} of {len(geo_df):,} geocoded buildings ({pct:.1f}%).")

        if selected_city == "Both (NYC + Chicago)":
            map_col1, map_col2 = st.columns(2, gap="medium")
            with map_col1:
                with st.container(border=True):
                    st.markdown('<div class="card-accent nyc"></div><div class="card-kicker nyc">NEW YORK CITY (NYC)</div>', unsafe_allow_html=True)
                    render_single_city_map("NYC", max_points=1800)
            with map_col2:
                with st.container(border=True):
                    st.markdown('<div class="card-accent chi"></div><div class="card-kicker chi">CHICAGO</div>', unsafe_allow_html=True)
                    render_single_city_map("Chicago", max_points=1800)
        else:
            with st.container(border=True):
                cls = "nyc" if selected_city == "NYC" else "chi"
                st.markdown(f'<div class="card-accent {cls}"></div><div class="card-kicker {cls}">{selected_city.upper()}</div>', unsafe_allow_html=True)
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
            apply_urban_plotly(fig_box, height=430, title="Site EUI Distribution by Property Category")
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
            apply_urban_plotly(fig_era, height=430, title="Median Site EUI Trend by Construction Era")
            fig_era.update_layout(xaxis_title="Construction Era", yaxis_title="Median Site EUI (kWh/m²)")
            with st.container(border=True):
                st.plotly_chart(fig_era, use_container_width=True)

        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
        st.download_button(
            label="Download Filtered Dataset (CSV)",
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
        "Feature Scaling, Overfitting Audit & Cross-City Transfer Matrix",
        "Diagnostic benchmarks covering SVM distance scaling, post-regularization Train–Test gaps, asymmetric transfer learning, and city fingerprint separability.",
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
    section_heading("EXPERIMENT 01", "Effect of Feature Scaling on SVM Performance")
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
            apply_urban_plotly(fig_sc, height=375, title="Impact of Scaling Method on SVM ROC-AUC Score")
            with st.container(border=True):
                st.plotly_chart(fig_sc, use_container_width=True)
        with sc_c2:
            with st.container(border=True):
                st.dataframe(t_scaling, use_container_width=True, hide_index=True, height=345)

    st.divider()

    # 2) Within-City Benchmarks & Overfitting Audit
    section_heading("EXPERIMENT 02", "Within-City Model Benchmarks & Overfitting Audit (Train vs. Test)")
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
            apply_urban_plotly(fig_reg_bar, height=330, title="Regression Models — R² Comparison")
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
            apply_urban_plotly(fig_clf_bar, height=330, title="Classification Models — ROC-AUC Comparison")
            fig_clf_bar.update_layout(xaxis_title="", yaxis_title="ROC-AUC")
            with st.container(border=True):
                st.plotly_chart(fig_clf_bar, use_container_width=True)
                st.dataframe(t_clf, use_container_width=True, hide_index=True)

    if t_audit is not None:
        st.markdown("<div style='height:0.45rem;'></div>", unsafe_allow_html=True)
        with st.expander("Post-Regularization Overfitting Audit (Train vs. Test Gap)", expanded=True):
            st.dataframe(t_audit, use_container_width=True, hide_index=True)
            st.caption(
                "After tree/SVM regularization, Train–Test generalization gaps remain tight across all models "
                "(NYC R² gap <= 0.017; NYC AUC gap <= 0.026; Chicago R² gap <= 0.057)."
            )

    st.divider()

    # 3) Cross-City Transfer Matrices (2x2 Heatmaps)
    section_heading(
        "EXPERIMENT 03",
        "Cross-City Transfer Learning (NYC <-> Chicago Domain Shift)",
        "Rows represent the training city; columns represent the test city. Main diagonal = within-city performance; off-diagonal = cross-city zero-shot transfer.",
    )
    if t_tr_reg is not None and t_tr_clf is not None:
        hm1, hm2, hm3 = st.columns(3, gap="medium")

        p_rf_reg = t_tr_reg[t_tr_reg["Model"] == "Random Forest"].pivot(index="Train", columns="Test", values="R2")
        with hm1:
            fig_h1 = px.imshow(
                p_rf_reg,
                text_auto=".3f",
                color_continuous_scale=[[0.0, "#EDF4FA"], [0.5, "#60B5DF"], [1.0, "#026AA7"]],
                zmin=-0.05,
                zmax=0.32,
            )
            apply_urban_plotly(fig_h1, height=310, title="RF Regression — R²")
            fig_h1.update_coloraxes(showscale=False)
            with st.container(border=True):
                st.plotly_chart(fig_h1, use_container_width=True)

        p_svm_clf = t_tr_clf[t_tr_clf["Model"] == "RBF SVC (Tuned)"].pivot(index="Train", columns="Test", values="ROC_AUC")
        with hm2:
            fig_h2 = px.imshow(
                p_svm_clf,
                text_auto=".3f",
                color_continuous_scale=[[0.0, "#FEF3EB"], [0.5, "#EA8B56"], [1.0, "#B83316"]],
                zmin=0.50,
                zmax=0.75,
            )
            apply_urban_plotly(fig_h2, height=310, title="RBF SVC — ROC-AUC")
            fig_h2.update_coloraxes(showscale=False)
            with st.container(border=True):
                st.plotly_chart(fig_h2, use_container_width=True)

        p_rf_clf = t_tr_clf[t_tr_clf["Model"] == "Random Forest"].pivot(index="Train", columns="Test", values="ROC_AUC")
        with hm3:
            fig_h3 = px.imshow(
                p_rf_clf,
                text_auto=".3f",
                color_continuous_scale=[[0.0, "#FEF3EB"], [0.5, "#EA8B56"], [1.0, "#B83316"]],
                zmin=0.50,
                zmax=0.75,
            )
            apply_urban_plotly(fig_h3, height=310, title="RF Classification — ROC-AUC")
            fig_h3.update_coloraxes(showscale=False)
            with st.container(border=True):
                st.plotly_chart(fig_h3, use_container_width=True)

        st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)
        with st.expander("Show Full Cross-City Transfer Tables & Systematic Climate Bias"):
            st.markdown("**Regression Transfer Matrix** *(Negative Bias = Underprediction, Positive Bias = Overprediction)*")
            st.dataframe(t_tr_reg, use_container_width=True, hide_index=True)
            st.markdown("**Classification Transfer Matrix**")
            st.dataframe(t_tr_clf, use_container_width=True, hide_index=True)

    st.divider()

    # 4) Equal Sample Size Control Experiment
    if t_eq is not None:
        section_heading("EXPERIMENT 04", "Equal Sample Size Control (Data Volume vs. Structural Diversity)")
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
            apply_urban_plotly(fig_eq, height=345, title="Random Forest ROC-AUC Under Matched Training Sizes (N = 1,984)")
            fig_eq.update_layout(xaxis_title="", yaxis_title="ROC-AUC")
            with st.container(border=True):
                st.plotly_chart(fig_eq, use_container_width=True)
        with eq_c2:
            with st.container(border=True):
                st.dataframe(t_eq, use_container_width=True, hide_index=True)
                st.markdown(
                    """
                    <div class="urban-note">
                        Even when NYC is downsampled to match Chicago's exact size (<code>N = 1,984</code>),
                        NYC &rarr; Chicago transfer substantially outperforms Chicago &rarr; NYC. Transfer asymmetry
                        is driven by NYC's broader building-stock diversity, not sample volume alone.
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
        "Measures structural and climatic domain shift by training an SVM to identify each building's home municipality.",
    )
    fp_c1, fp_c2 = st.columns([1, 1.5], gap="medium")
    with fp_c1:
        if t_fp is not None:
            with st.container(border=True):
                st.dataframe(t_fp, use_container_width=True, hide_index=True)
                st.markdown(
                    """
                    <div class="urban-note">
                        Adding Site EUI to physical attributes pushes RBF SVC ROC-AUC above <strong>0.84</strong>,
                        confirming that NYC and Chicago are separable both structurally and energetically.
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
        "SHAP Explainable AI (XAI) & Municipal Retrofit Priorities",
        "Quantifying feature-level kWh/m² attribution to translate tree-model outputs into city-specific decarbonization policies.",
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
        apply_urban_plotly(
            fig_shap,
            height=450,
            title="NYC vs. Chicago — Top Site EUI Drivers (Mean |SHAP| in kWh/m²)",
        )
        fig_shap.update_layout(xaxis_title="Mean |SHAP Value| (kWh/m²)", yaxis_title="")
        with st.container(border=True):
            st.plotly_chart(fig_shap, use_container_width=True)

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
    section_heading("DIRECTIONAL IMPACT", "City-Specific SHAP Beeswarm Distributions")
    b1, b2 = st.columns(2, gap="medium")
    nyc_bee = os.path.join(FIGURES_DIR, "14_shap_beeswarm_nyc.png")
    chi_bee = os.path.join(FIGURES_DIR, "14_shap_beeswarm_chicago.png")

    with b1:
        if os.path.exists(nyc_bee):
            with st.container(border=True):
                st.markdown('<div class="card-accent nyc"></div><div class="card-kicker nyc">NYC — DIRECTIONAL FEATURE IMPACT</div>', unsafe_allow_html=True)
                st.image(nyc_bee, caption="NYC — Directional Impact of Features on Predicted Site EUI", use_container_width=True)
    with b2:
        if os.path.exists(chi_bee):
            with st.container(border=True):
                st.markdown('<div class="card-accent chi"></div><div class="card-kicker chi">CHICAGO — DIRECTIONAL FEATURE IMPACT</div>', unsafe_allow_html=True)
                st.image(chi_bee, caption="Chicago — Directional Impact of Features on Predicted Site EUI", use_container_width=True)

    st.divider()
    section_heading("MUNICIPAL ROADMAP", "Data-Driven Urban Energy Policy Implications")

    def get_val(feat, city_idx):
        return shap_lookup.get(feat, (0.0, 0.0))[city_idx]

    p_col1, p_col2 = st.columns(2, gap="medium")
    with p_col1:
        st.markdown(
            f"""
            <div class="policy-box nyc">
                <div class="card-kicker nyc">NYC POLICY BRIEF</div>
                <h4>New York City (NYC) Priorities</h4>
                <ul>
                    <li><strong>Aging Residential Stock (<code>Multifamily Housing</code>):</strong> Across NYC's dominant older building stock,
                        <code>building_age</code> (<strong>{get_val('building_age', 0):.2f} kWh/m²</strong>) and multifamily classification
                        (<strong>{get_val('Type: Multifamily Housing', 0):.2f} kWh/m²</strong>) represent the highest-leverage targets.</li>
                    <li><strong>Building Scale &amp; Heating Envelope:</strong> Given the impact of <code>log_gfa_m2</code>
                        (<strong>{get_val('log_gfa_m2', 0):.2f} kWh/m²</strong>) and property mix, boiler modernization and envelope
                        insulation offer the largest city-wide emissions reduction.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p_col2:
        st.markdown(
            f"""
            <div class="policy-box chi">
                <div class="card-kicker chi">CHICAGO POLICY BRIEF</div>
                <h4>Chicago Priorities</h4>
                <ul>
                    <li><strong>Commercial Food &amp; Healthcare Facilities:</strong> <code>Retail &amp; Food</code>
                        (<strong>{get_val('Type: Retail & Food', 1):.2f} kWh/m²</strong>), <code>Healthcare &amp; Lab</code>
                        (<strong>{get_val('Type: Healthcare & Lab', 1):.2f} kWh/m²</strong>), and <code>Hotel</code>
                        (<strong>{get_val('Type: Hotel', 1):.2f} kWh/m²</strong>) dominate unit energy intensity risk.</li>
                    <li><strong>Harsh Winter Climate &amp; Mid-Century Large Stock (1960–1979):</strong> Combining colder heating loads
                        with large floorplate sensitivity (<code>log_gfa_m2</code>: <strong>{get_val('log_gfa_m2', 1):.2f} kWh/m²</strong>),
                        commercial HVAC optimization and waste-heat recovery should be prioritized.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if t_shap is not None:
        st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)
        st.download_button(
            label="Download SHAP Importance Table (CSV)",
            data=t_shap.to_csv(index=False).encode("utf-8"),
            file_name="shap_importance_table.csv",
            mime="text/csv",
        )