# ==============================================================================
# MARATHON DE PARIS 2026 — TABLEAU DE BORD PYTHON DASH (TEMPLATE STRAVA)
# ==============================================================================
# Installation des packages (une seule fois dans le terminal) :
# pip install dash dash-bootstrap-components plotly pandas numpy
#
# Lancement :
# python app.py
# ==============================================================================

import os
import re
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, html, dcc
import dash_bootstrap_components as dbc


# ==============================================================================
# 1. FONCTIONS DE FORMATAGE ROBUSTES
# ==============================================================================

def fmt_int(v):
    if v is None or pd.isna(v) or not np.isfinite(v):
        return "0"
    return f"{int(round(v)):,}".replace(",", " ")


def fmt_dec(v, digits=1):
    if v is None or pd.isna(v) or not np.isfinite(v):
        return "0,0"
    return f"{v:,.{digits}f}".replace(",", " ").replace(".", ",")


def fmt_pct(v, digits=1):
    if v is None or pd.isna(v) or not np.isfinite(v):
        return "0,0 %"
    return f"{v:.{digits}f}".replace(".", ",") + " %"


def fmt_min_to_hms(mins):
    if mins is None or pd.isna(mins) or not np.isfinite(mins):
        return "—"
    total_sec = int(round(mins * 60))
    h = total_sec // 3600
    m = (total_sec % 3600) // 60
    s = total_sec % 60
    return f"{h}h{m:02d}:{s:02d}"


def fmt_min_to_hm(mins):
    if mins is None or pd.isna(mins) or not np.isfinite(mins):
        return "—"
    h = int(mins // 60)
    m = int(round(mins % 60))
    if m == 60:
        h += 1
        m = 0
    return f"{h}h{m:02d}"


def fmt_pace(pace_min):
    if pace_min is None or pd.isna(pace_min) or not np.isfinite(pace_min):
        return "—"
    total_sec = int(round(pace_min * 60))
    return f"{total_sec // 60}:{total_sec % 60:02d} /km"


def fmt_signed_min(delta_min):
    if delta_min is None or pd.isna(delta_min) or not np.isfinite(delta_min):
        return "—"
    sign = "-" if delta_min < 0 else "+"
    abs_sec = int(round(abs(delta_min) * 60))
    return f"{sign}{abs_sec // 60}m{abs_sec % 60:02d}s"


def empty_fig(msg="Aucun coureur ne correspond à cette sélection.", is_dark=False):
    txt_col = "#A0A0AB" if is_dark else "#6D6D78"
    fig = go.Figure()
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis={"visible": False},
        yaxis={"visible": False},
        annotations=[{
            "text": msg,
            "x": 0.5, "y": 0.5,
            "xref": "paper", "yref": "paper",
            "showarrow": False,
            "font": {"family": "Inter, sans-serif", "size": 14, "color": txt_col},
        }],
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
    )
    return fig


# ==============================================================================
# 2. CHARGEMENT & PRÉPARATION VECTORISÉE (58 853 LIGNES)
# ==============================================================================

DATA_PATH = "marathon_paris_2026.csv"
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        "Fichier introuvable : placez 'marathon_paris_2026.csv' dans le même dossier que app.py."
    )

DF = pd.read_csv(DATA_PATH)

for col in ["temps_officiel_min", "temps_semi_min", "temps_30k_min", "allure_moyenne"]:
    DF[col] = pd.to_numeric(DF[col], errors="coerce")

statut_clean = DF["statut"].astype(str).str.strip().str.lower()
DF["is_finisher"] = statut_clean.str.contains("finisher", na=False) & DF["temps_officiel_min"].notna()
DF["is_abandon"] = statut_clean.str.contains("abandon|dnf", na=False) | (~DF["is_finisher"])

DF["troncon_abandon"] = np.select(
    [
        ~DF["is_abandon"],
        DF["temps_30k_min"].notna(),
        DF["temps_semi_min"].notna(),
    ],
    [
        None,
        "Après le 30e km (30 – 42,2 km)",
        "Entre le Semi et le 30e km",
    ],
    default="Avant le Semi (0 – 21,1 km)",
)

# Moyenne de référence par sas (effet chaussures corrigé du niveau)
sas_means = DF.loc[DF["is_finisher"]].groupby("sas_depart")["temps_officiel_min"].mean()
DF["delta_vs_sas"] = np.where(
    DF["is_finisher"],
    DF["temps_officiel_min"] - DF["sas_depart"].map(sas_means),
    np.nan,
)

# Listes triées pour les filtres
CHOICES_NAT = DF["nationalite"].dropna().value_counts().index.tolist()


def _age_sort_key(label):
    s = str(label)
    if "espoir" in s.lower() or "u23" in s.lower():
        return (18, s)
    m = re.search(r"\d+", s)
    return (int(m.group()) if m else 999, s)


CHOICES_AGE = sorted(DF["categorie_age"].dropna().unique().tolist(), key=_age_sort_key)

SAS_OFFICIAL = [
    "Préférentiel (<3h00)", "Sas 3h00", "Sas 3h15", "Sas 3h30",
    "Sas 3h45", "Sas 4h00", "Sas 4h15", "Sas 4h30+",
]
sas_present = DF["sas_depart"].dropna().unique().tolist()
CHOICES_SAS = [s for s in SAS_OFFICIAL if s in sas_present] + [s for s in sas_present if s not in SAS_OFFICIAL]

PACE_MARKS = {s: f"{s // 60}:{s % 60:02d}" for s in range(180, 451, 30)}


def filter_df(nat, age, sas):
    mask = np.ones(len(DF), dtype=bool)
    if nat:
        mask &= DF["nationalite"].isin(nat).to_numpy()
    if age:
        mask &= DF["categorie_age"].isin(age).to_numpy()
    if sas:
        mask &= DF["sas_depart"].isin(sas).to_numpy()
    return DF.loc[mask]


def get_palette(is_dark=False):
    if is_dark:
        return {
            "orange": "#FF5B1A",
            "blue":   "#3B82F6",
            "slate":  "#475569",
            "pr":     "#22C55E",
            "gold":   "#F59E0B",
            "red":    "#EF4444",
            "ink":    "#F5F5F7",
            "muted":  "#A0A0AB",
            "stem":   "rgba(160, 160, 171, 0.32)",
            "grid":   "rgba(255, 255, 255, 0.08)",
            "rule":   "rgba(255, 255, 255, 0.42)",
            "hover":  "#121214",
            "card":   "#1C1C20",
        }
    return {
        "orange": "#FC4C02",
        "blue":   "#007FB6",
        "slate":  "#494950",
        "pr":     "#16A34A",
        "gold":   "#D97706",
        "red":    "#DC2626",
        "ink":    "#242428",
        "muted":  "#6D6D78",
        "stem":   "rgba(36, 36, 40, 0.20)",
        "grid":   "rgba(36, 36, 40, 0.07)",
        "rule":   "rgba(36, 36, 40, 0.35)",
        "hover":  "#242428",
        "card":   "#FFFFFF",
    }


# ==============================================================================
# 3. INITIALISATION DASH & CSS TEMPLATE STRAVA (CLAIR & NUIT)
# ==============================================================================

app = Dash(
    __name__,
    external_stylesheets=[dbc.themes.BOOTSTRAP, dbc.icons.BOOTSTRAP],
    title="Marathon de Paris 2026 — Strava Analytics",
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
)

app.index_string = """<!DOCTYPE html>
<html lang="fr">
<head>
  {%metas%}
  <title>{%title%}</title>
  {%favicon%}
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap" rel="stylesheet">
  {%css%}
  <style>
    /* --- Variables Mode Clair : Strava Web Officiel --- */
    .theme-light {
      --bg-page: #F7F7FA;
      --bg-card: #FFFFFF;
      --bg-subtle: #F0F0F5;
      --bg-hover: #EAEAEF;
      --strava-orange: #FC4C02;
      --strava-orange-hover: #E34402;
      --strava-orange-soft: rgba(252, 76, 2, 0.10);
      --strava-blue: #007FB6;
      --strava-pr: #16A34A;
      --strava-gold: #D97706;
      --ink-strong: #242428;
      --ink-body: #3A3A42;
      --ink-muted: #6D6D78;
      --border-soft: #E6E6EB;
      --shadow-card: 0 1px 3px rgba(0, 0, 0, 0.04);
      --shadow-hover: 0 6px 18px rgba(0, 0, 0, 0.08);
    }

    /* --- Variables Mode Nuit : Strava App Dark --- */
    .theme-dark {
      --bg-page: #121214;
      --bg-card: #1C1C20;
      --bg-subtle: #26262C;
      --bg-hover: #303038;
      --strava-orange: #FF5B1A;
      --strava-orange-hover: #FF7038;
      --strava-orange-soft: rgba(255, 91, 26, 0.15);
      --strava-blue: #3B82F6;
      --strava-pr: #22C55E;
      --strava-gold: #F59E0B;
      --ink-strong: #F5F5F7;
      --ink-body: #DCDCE2;
      --ink-muted: #A0A0AB;
      --border-soft: #2E2E35;
      --shadow-card: 0 2px 8px rgba(0, 0, 0, 0.35);
      --shadow-hover: 0 8px 22px rgba(0, 0, 0, 0.55);
    }

    html, body {
      margin: 0;
      padding: 0;
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    #app-shell {
      min-height: 100vh;
      background-color: var(--bg-page);
      color: var(--ink-body);
      transition: background-color 0.2s ease, color 0.2s ease;
      padding-bottom: 3rem;
    }

    .mono {
      font-family: 'JetBrains Mono', monospace !important;
      font-variant-numeric: tabular-nums;
    }

    /* --- Barre de Navigation Supérieure Strava --- */
    .strava-nav {
      background: var(--bg-card);
      border-bottom: 1px solid var(--border-soft);
      position: sticky;
      top: 0;
      z-index: 1030;
    }

    .strava-nav-inner {
      max-width: 1360px;
      margin: 0 auto;
      padding: 0 1.25rem;
      height: 58px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 1rem;
    }

    .strava-brand {
      display: flex;
      align-items: center;
      gap: 1.4rem;
    }

    .strava-wordmark {
      font-weight: 800;
      font-size: 1.22rem;
      letter-spacing: 0.06em;
      color: var(--strava-orange);
      text-transform: uppercase;
      display: flex;
      align-items: center;
      gap: 0.45rem;
    }

    .strava-chevron {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      width: 26px;
      height: 26px;
      border-radius: 5px;
      background: var(--strava-orange);
      color: #FFFFFF;
      font-size: 0.9rem;
    }

    .strava-nav-tabs {
      display: flex;
      align-items: center;
      gap: 1.2rem;
      height: 58px;
    }

    .strava-nav-tab {
      font-size: 0.85rem;
      font-weight: 600;
      color: var(--ink-muted);
      height: 100%;
      display: inline-flex;
      align-items: center;
      border-bottom: 3px solid transparent;
      text-decoration: none;
      cursor: default;
    }

    .strava-nav-tab.active {
      color: var(--ink-strong);
      border-bottom-color: var(--strava-orange);
    }

    .peloton-pill {
      font-family: 'JetBrains Mono', monospace;
      font-size: 0.74rem;
      font-weight: 600;
      color: var(--ink-strong);
      background: var(--bg-subtle);
      border: 1px solid var(--border-soft);
      padding: 0.28rem 0.72rem;
      border-radius: 999px;
      display: inline-flex;
      align-items: center;
      gap: 0.4rem;
    }

    .orange-dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: var(--strava-orange);
    }

    .mode-switch-wrap {
      display: inline-flex;
      align-items: center;
      gap: 0.4rem;
      font-size: 0.79rem;
      font-weight: 600;
      color: var(--ink-strong);
    }

    .mode-switch-wrap .form-switch {
      margin-bottom: 0;
      padding-left: 2.3rem;
    }

    .mode-switch-wrap .form-check-input:checked {
      background-color: var(--strava-orange);
      border-color: var(--strava-orange);
    }

    /* --- Conteneur Principal --- */
    .strava-container {
      max-width: 1360px;
      margin: 0 auto;
      padding: 1.25rem 1.25rem 0 1.25rem;
    }

    /* --- Carte Activité Principale (Signature Strava) --- */
    .activity-hero {
      background: var(--bg-card);
      border: 1px solid var(--border-soft);
      border-radius: 8px;
      box-shadow: var(--shadow-card);
      margin-bottom: 1rem;
      overflow: hidden;
    }

    .activity-hero-top {
      padding: 1.1rem 1.35rem;
      border-bottom: 1px solid var(--border-soft);
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 1rem;
    }

    .activity-identity {
      display: flex;
      align-items: center;
      gap: 0.9rem;
    }

    .activity-avatar {
      width: 44px;
      height: 44px;
      border-radius: 50%;
      background: var(--strava-orange);
      color: #FFFFFF;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 1.25rem;
      flex-shrink: 0;
    }

    .activity-meta {
      font-size: 0.76rem;
      font-weight: 500;
      color: var(--ink-muted);
      display: flex;
      align-items: center;
      gap: 0.45rem;
      flex-wrap: wrap;
    }

    .race-tag {
      background: var(--strava-orange-soft);
      color: var(--strava-orange);
      font-weight: 700;
      font-size: 0.68rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      padding: 0.12rem 0.45rem;
      border-radius: 4px;
    }

    .activity-title {
      font-size: 1.35rem;
      font-weight: 800;
      letter-spacing: -0.02em;
      color: var(--ink-strong);
      margin: 0.12rem 0 0 0;
      line-height: 1.15;
    }

    /* --- Barre de 4 KPIs Strava avec séparateurs verticaux --- */
    .strava-stats-row {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
    }

    @media (max-width: 768px) {
      .strava-stats-row {
        grid-template-columns: repeat(2, 1fr);
      }
    }

    .strava-stat-cell {
      padding: 1rem 1.35rem;
      border-right: 1px solid var(--border-soft);
      display: flex;
      flex-direction: column;
      justify-content: space-between;
    }

    .strava-stat-cell:last-child {
      border-right: none;
    }

    .strava-stat-lbl {
      font-size: 0.74rem;
      font-weight: 600;
      color: var(--ink-muted);
      display: flex;
      align-items: center;
      gap: 0.4rem;
      margin-bottom: 0.3rem;
    }

    .strava-stat-val {
      font-size: 1.85rem;
      font-weight: 800;
      letter-spacing: -0.03em;
      color: var(--ink-strong);
      line-height: 1.1;
      font-variant-numeric: tabular-nums;
    }

    .strava-stat-sub {
      margin-top: 0.38rem;
      font-family: 'JetBrains Mono', monospace;
      font-size: 0.73rem;
      font-weight: 600;
      color: var(--ink-muted);
    }

    .sub-orange { color: var(--strava-orange) !important; }
    .sub-blue   { color: var(--strava-blue) !important; }
    .sub-pr     { color: var(--strava-pr) !important; }

    /* --- Barre de Filtres Strava (Segment Filter Bar) --- */
    .filter-bar {
      background: var(--bg-card);
      border: 1px solid var(--border-soft);
      border-radius: 8px;
      padding: 0.85rem 1.15rem;
      box-shadow: var(--shadow-card);
      margin-bottom: 1rem;
    }

    .filter-lbl {
      font-size: 0.71rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--ink-muted);
      margin-bottom: 0.3rem;
      display: block;
    }

    .btn-strava-outline {
      width: 100%;
      height: 38px;
      border-radius: 6px !important;
      font-size: 0.8rem !important;
      font-weight: 700 !important;
      background: transparent !important;
      color: var(--strava-orange) !important;
      border: 1.5px solid var(--strava-orange) !important;
      transition: all 0.16s ease;
    }

    .btn-strava-outline:hover {
      background: var(--strava-orange) !important;
      color: #FFFFFF !important;
    }

    /* Dropdowns Dash compatibles Clair & Nuit */
    .Select-control {
      background-color: var(--bg-subtle) !important;
      border: 1px solid var(--border-soft) !important;
      border-radius: 6px !important;
      min-height: 38px !important;
    }
    .Select-placeholder, .Select-input > input {
      color: var(--ink-muted) !important;
      font-size: 0.84rem !important;
    }
    .Select--multi .Select-value {
      background-color: var(--strava-orange-soft) !important;
      border: 1px solid var(--strava-orange) !important;
      color: var(--strava-orange) !important;
      border-radius: 4px !important;
      font-size: 0.78rem !important;
      font-weight: 600 !important;
    }
    .Select--multi .Select-value-icon {
      border-right-color: rgba(252, 76, 2, 0.25) !important;
      color: var(--strava-orange) !important;
    }
    .Select-menu-outer {
      background-color: var(--bg-card) !important;
      border: 1px solid var(--border-soft) !important;
      color: var(--ink-strong) !important;
      z-index: 1050 !important;
    }
    .VirtualizedSelectOption {
      background-color: var(--bg-card) !important;
      color: var(--ink-strong) !important;
      font-size: 0.84rem !important;
    }
    .VirtualizedSelectFocusedOption {
      background-color: var(--bg-subtle) !important;
    }

    /* --- Simulateur Strava (Effort & Classement Virtuel) --- */
    .sim-card {
      background: var(--bg-card);
      border: 1px solid var(--border-soft);
      border-top: 3px solid var(--strava-orange);
      border-radius: 8px;
      padding: 1rem 1.25rem;
      box-shadow: var(--shadow-card);
      margin-bottom: 1.35rem;
    }

    .sim-title {
      font-size: 0.98rem;
      font-weight: 700;
      color: var(--ink-strong);
      display: flex;
      align-items: center;
      gap: 0.45rem;
      margin-bottom: 0.18rem;
    }

    .sim-sub {
      font-size: 0.78rem;
      color: var(--ink-muted);
      margin-bottom: 0.75rem;
    }

    .sim-grid {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 0.65rem;
    }

    @media (max-width: 768px) {
      .sim-grid {
        grid-template-columns: repeat(2, 1fr);
      }
    }

    .sim-kpi {
      background: var(--bg-subtle);
      border: 1px solid var(--border-soft);
      border-radius: 6px;
      padding: 0.6rem 0.75rem;
    }

    .sim-kpi-lbl {
      font-size: 0.68rem;
      font-weight: 600;
      color: var(--ink-muted);
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }

    .sim-kpi-val {
      font-family: 'JetBrains Mono', monospace;
      font-size: 1.06rem;
      font-weight: 700;
      color: var(--ink-strong);
      margin-top: 0.15rem;
    }

    .sim-kpi-val.orange {
      color: var(--strava-orange);
    }

    .sim-progress-track {
      width: 100%;
      height: 7px;
      border-radius: 999px;
      background: var(--bg-subtle);
      overflow: hidden;
      margin-top: 0.65rem;
    }

    .sim-progress-fill {
      height: 100%;
      border-radius: 999px;
      background: linear-gradient(90deg, var(--strava-orange) 0%, #FF8A3D 100%);
      transition: width 0.25s ease;
    }

    /* Slider orange Strava */
    .rc-slider-track {
      background-color: var(--strava-orange) !important;
      height: 6px !important;
    }
    .rc-slider-rail {
      background-color: var(--bg-subtle) !important;
      height: 6px !important;
    }
    .rc-slider-handle {
      border: 2.5px solid var(--strava-orange) !important;
      background-color: var(--bg-card) !important;
      width: 18px !important;
      height: 18px !important;
      margin-top: -6px !important;
      opacity: 1 !important;
      box-shadow: 0 1px 4px rgba(252, 76, 2, 0.35) !important;
    }
    .rc-slider-mark-text {
      font-family: 'JetBrains Mono', monospace !important;
      font-size: 0.68rem !important;
      color: var(--ink-muted) !important;
    }

    /* --- Titres de Sections --- */
    .strava-sec-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 0.5rem;
      margin: 1.45rem 0 0.85rem 0;
    }

    .strava-sec-left {
      display: flex;
      align-items: center;
      gap: 0.6rem;
    }

    .sec-bar {
      width: 4px;
      height: 20px;
      border-radius: 2px;
      background: var(--strava-orange);
    }

    .strava-sec-title {
      font-size: 1.08rem;
      font-weight: 800;
      letter-spacing: -0.015em;
      color: var(--ink-strong);
      margin: 0;
    }

    /* --- Cartes Graphiques Strava --- */
    .strava-card {
      background: var(--bg-card);
      border: 1px solid var(--border-soft);
      border-radius: 8px;
      box-shadow: var(--shadow-card);
      overflow: hidden;
      height: 100%;
      display: flex;
      flex-direction: column;
    }

    .strava-card-head {
      padding: 0.9rem 1.15rem;
      border-bottom: 1px solid var(--border-soft);
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 0.6rem;
    }

    .strava-card-title {
      font-size: 0.98rem;
      font-weight: 700;
      color: var(--ink-strong);
      margin: 0;
    }

    .strava-card-sub {
      font-size: 0.76rem;
      color: var(--ink-muted);
      margin: 0.14rem 0 0 0;
    }

    .strava-card-body {
      padding: 0.75rem 1rem 1rem 1rem;
      flex: 1;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
    }

    /* Onglets segmentés Strava */
    .strava-seg {
      background: var(--bg-subtle);
      padding: 3px;
      border-radius: 6px;
      border: 1px solid var(--border-soft);
      display: inline-flex !important;
      gap: 2px;
    }

    .strava-seg .form-check {
      padding-left: 0 !important;
      margin-bottom: 0 !important;
    }

    .strava-seg-btn {
      border: none !important;
      border-radius: 4px !important;
      font-size: 0.72rem !important;
      font-weight: 700 !important;
      padding: 0.24rem 0.62rem !important;
      color: var(--ink-muted) !important;
      background: transparent !important;
    }

    .strava-seg-btn.active {
      background: var(--strava-orange) !important;
      color: #FFFFFF !important;
    }

    .strava-insight {
      margin-top: 0.5rem;
      padding: 0.6rem 0.85rem;
      border-radius: 6px;
      background: var(--bg-subtle);
      border-left: 3px solid var(--strava-orange);
      font-size: 0.78rem;
      color: var(--ink-body);
      line-height: 1.4;
    }

    .strava-insight.blue {
      border-left-color: var(--strava-blue);
    }

    /* --- KOM / Record & Trophées Challenge --- */
    .kom-badge {
      display: inline-flex;
      align-items: center;
      gap: 0.45rem;
      font-family: 'JetBrains Mono', monospace;
      font-size: 0.74rem;
      font-weight: 700;
      padding: 0.3rem 0.75rem;
      border-radius: 6px;
      background: rgba(217, 119, 6, 0.13);
      border: 1px solid rgba(217, 119, 6, 0.38);
      color: var(--strava-gold);
    }

    .trophy-card {
      background: var(--bg-card);
      border: 1px solid var(--border-soft);
      border-radius: 8px;
      padding: 1.1rem 1.2rem;
      box-shadow: var(--shadow-card);
      height: 100%;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      transition: transform 0.18s ease, box-shadow 0.18s ease;
    }

    .trophy-card:hover {
      transform: translateY(-2px);
      box-shadow: var(--shadow-hover);
    }

    .trophy-top {
      display: flex;
      align-items: center;
      gap: 0.8rem;
    }

    .trophy-medal {
      width: 42px;
      height: 42px;
      border-radius: 50%;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 1.15rem;
      flex-shrink: 0;
    }

    .medal-orange { background: var(--strava-orange-soft); color: var(--strava-orange); }
    .medal-blue   { background: rgba(0, 127, 182, 0.12); color: var(--strava-blue); }
    .medal-gold   { background: rgba(217, 119, 6, 0.14); color: var(--strava-gold); }

    .trophy-kicker {
      font-size: 0.7rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--ink-muted);
    }

    .trophy-val {
      font-size: 1.5rem;
      font-weight: 800;
      letter-spacing: -0.025em;
      color: var(--ink-strong);
      line-height: 1.15;
      font-variant-numeric: tabular-nums;
    }

    .trophy-foot {
      font-size: 0.78rem;
      color: var(--ink-muted);
      margin-top: 0.75rem;
      padding-top: 0.55rem;
      border-top: 1px solid var(--border-soft);
    }
  </style>
</head>
<body>
  {%app_entry%}
  <footer>
    {%config%}
    {%scripts%}
    {%renderer%}
  </footer>
</body>
</html>
"""


# ==============================================================================
# 4. LAYOUT STYLE STRAVA
# ==============================================================================

app.layout = html.Div(
    id="app-shell",
    className="theme-light",
    children=[
        # Barre supérieure Strava
        html.Header(
            className="strava-nav",
            children=html.Div(
                className="strava-nav-inner",
                children=[
                    html.Div(
                        className="strava-brand",
                        children=[
                            html.Div(
                                className="strava-wordmark",
                                children=[
                                    html.Span(html.I(className="bi bi-chevron-double-up"), className="strava-chevron"),
                                    html.Span("PARIS 2026"),
                                ],
                            ),
                            html.Div(
                                className="strava-nav-tabs d-none d-lg-flex",
                                children=[
                                    html.Span("Vue d'ensemble", className="strava-nav-tab active"),
                                    html.Span("Allures & Mur", className="strava-nav-tab"),
                                    html.Span("Abandons & Équipement", className="strava-nav-tab"),
                                ],
                            ),
                        ],
                    ),
                    html.Div(
                        className="d-flex align-items-center gap-3",
                        children=[
                            html.Div(
                                className="peloton-pill d-none d-sm-inline-flex",
                                children=[
                                    html.Span(className="orange-dot"),
                                    html.Span(id="header-peloton-status"),
                                ],
                            ),
                            html.Div(
                                className="mode-switch-wrap",
                                children=[
                                    html.I(className="bi bi-moon-stars"),
                                    dbc.Switch(
                                        id="dark-mode-switch",
                                        label="Sombre",
                                        value=False,
                                    ),
                                ],
                            ),
                        ],
                    ),
                ],
            ),
        ),

        # Conteneur principal
        html.Main(
            className="strava-container",
            children=[
                # 1. Carte Activité Principale (En-tête course + 4 KPIs façon Strava)
                html.Div(
                    className="activity-hero",
                    children=[
                        html.Div(
                            className="activity-hero-top",
                            children=[
                                html.Div(
                                    className="activity-identity",
                                    children=[
                                        html.Div(html.I(className="bi bi-person-walking"), className="activity-avatar"),
                                        html.Div([
                                            html.Div(
                                                className="activity-meta",
                                                children=[
                                                    html.Span("Course officielle", className="race-tag"),
                                                    html.Span("· 42,195 km · Champs-Élysées → Avenue Foch · Paris, France"),
                                                ],
                                            ),
                                            html.H1("Marathon de Paris 2026 — Analyse du peloton", className="activity-title"),
                                        ]),
                                    ],
                                ),
                                html.Div(id="record-badge"),
                            ],
                        ),
                        html.Div(
                            className="strava-stats-row",
                            children=[
                                html.Div(
                                    className="strava-stat-cell",
                                    children=[
                                        html.Div([html.I(className="bi bi-people-fill"), "Participants"], className="strava-stat-lbl"),
                                        html.Div(id="kpi-total-val", className="strava-stat-val"),
                                        html.Div(id="kpi-total-sub", className="strava-stat-sub"),
                                    ],
                                ),
                                html.Div(
                                    className="strava-stat-cell",
                                    children=[
                                        html.Div([html.I(className="bi bi-gender-male"), "Hommes"], className="strava-stat-lbl"),
                                        html.Div(id="kpi-men-val", className="strava-stat-val"),
                                        html.Div(id="kpi-men-sub", className="strava-stat-sub sub-blue"),
                                    ],
                                ),
                                html.Div(
                                    className="strava-stat-cell",
                                    children=[
                                        html.Div([html.I(className="bi bi-gender-female"), "Femmes"], className="strava-stat-lbl"),
                                        html.Div(id="kpi-women-val", className="strava-stat-val"),
                                        html.Div(id="kpi-women-sub", className="strava-stat-sub sub-orange"),
                                    ],
                                ),
                                html.Div(
                                    className="strava-stat-cell",
                                    children=[
                                        html.Div([html.I(className="bi bi-trophy-fill"), "Finishers"], className="strava-stat-lbl"),
                                        html.Div(id="kpi-fin-val", className="strava-stat-val"),
                                        html.Div(id="kpi-fin-sub", className="strava-stat-sub sub-pr"),
                                    ],
                                ),
                            ],
                        ),
                    ],
                ),

                # 2. Barre de filtres segmentée
                html.Div(
                    className="filter-bar",
                    children=dbc.Row(
                        className="g-3 align-items-end",
                        children=[
                            dbc.Col(
                                md=4,
                                children=[
                                    html.Label("Nationalité", className="filter-lbl"),
                                    dcc.Dropdown(
                                        id="filter-nat",
                                        options=[{"label": c, "value": c} for c in CHOICES_NAT],
                                        multi=True,
                                        placeholder="Toutes les nationalités...",
                                    ),
                                ],
                            ),
                            dbc.Col(
                                md=3,
                                children=[
                                    html.Label("Catégorie d'âge", className="filter-lbl"),
                                    dcc.Dropdown(
                                        id="filter-age",
                                        options=[{"label": c, "value": c} for c in CHOICES_AGE],
                                        multi=True,
                                        placeholder="Toutes les catégories...",
                                    ),
                                ],
                            ),
                            dbc.Col(
                                md=3,
                                children=[
                                    html.Label("Sas de départ", className="filter-lbl"),
                                    dcc.Dropdown(
                                        id="filter-sas",
                                        options=[{"label": c, "value": c} for c in CHOICES_SAS],
                                        multi=True,
                                        placeholder="Tous les sas...",
                                    ),
                                ],
                            ),
                            dbc.Col(
                                md=2,
                                children=dbc.Button(
                                    [html.I(className="bi bi-arrow-counterclockwise me-1"), "Réinitialiser"],
                                    id="reset-btn",
                                    className="btn-strava-outline",
                                    n_clicks=0,
                                ),
                            ),
                        ],
                    ),
                ),

                # 3. Simulateur Strava : Allure, Vitesse km/h & Classement virtuel
                html.Div(
                    className="sim-card",
                    children=dbc.Row(
                        className="g-3 align-items-center",
                        children=[
                            dbc.Col(
                                lg=5,
                                children=[
                                    html.Div(
                                        className="sim-title",
                                        children=[
                                            html.I(className="bi bi-lightning-charge-fill", style={"color": "var(--strava-orange)"}),
                                            "Simulateur d'allure — Et toi, tu ferais combien ?",
                                        ],
                                    ),
                                    html.Div("Ajuste ton allure cible (min/km) pour projeter ta vitesse et ta place dans le peloton :", className="sim-sub"),
                                    dcc.Slider(
                                        id="pace-slider",
                                        min=180,
                                        max=450,
                                        step=5,
                                        value=330,
                                        marks=PACE_MARKS,
                                        updatemode="drag",
                                    ),
                                ],
                            ),
                            dbc.Col(
                                lg=7,
                                children=html.Div(id="sim-output"),
                            ),
                        ],
                    ),
                ),

                # 4. Section 1 — Analyse d'allure & Barrières
                html.Div(
                    className="strava-sec-head",
                    children=html.Div(
                        className="strava-sec-left",
                        children=[
                            html.Span(className="sec-bar"),
                            html.H4("Analyse d'allure & Barrières chronométriques", className="strava-sec-title"),
                        ],
                    ),
                ),

                dbc.Row(
                    className="g-3",
                    children=[
                        dbc.Col(
                            lg=7,
                            children=html.Div(
                                className="strava-card",
                                children=[
                                    html.Div(
                                        className="strava-card-head",
                                        children=html.Div([
                                            html.H5("Les barrières psychologiques", className="strava-card-title"),
                                            html.P("Distribution par tranches de 2 min · pics de sprint final en orange sous 3h00, 3h30, 4h00 et 4h30", className="strava-card-sub"),
                                        ]),
                                    ),
                                    html.Div(
                                        className="strava-card-body",
                                        children=[
                                            dcc.Graph(id="plot-barriers", config={"displayModeBar": False}, style={"height": "355px"}),
                                            html.Div(id="barriers-insight"),
                                        ],
                                    ),
                                ],
                            ),
                        ),
                        dbc.Col(
                            lg=5,
                            children=html.Div(
                                className="strava-card",
                                children=[
                                    html.Div(
                                        className="strava-card-head",
                                        children=[
                                            html.Div([
                                                html.H5("Le « mur du 30e km »", className="strava-card-title"),
                                                html.P("Gestion d'effort chez les finishers", className="strava-card-sub"),
                                            ]),
                                            dbc.RadioItems(
                                                id="pacing-view",
                                                className="strava-seg",
                                                inputClassName="btn-check",
                                                labelClassName="btn strava-seg-btn",
                                                labelCheckedClassName="active",
                                                options=[
                                                    {"label": "Duel H/F", "value": "duel"},
                                                    {"label": "Anneau", "value": "donut"},
                                                ],
                                                value="duel",
                                            ),
                                        ],
                                    ),
                                    html.Div(
                                        className="strava-card-body",
                                        children=[
                                            dcc.Graph(id="plot-pacing", config={"displayModeBar": False}, style={"height": "355px"}),
                                            html.Div(id="pacing-insight"),
                                        ],
                                    ),
                                ],
                            ),
                        ),
                    ],
                ),

                # 5. Section 2 — Abandons (DNF) & Équipement
                html.Div(
                    className="strava-sec-head",
                    children=html.Div(
                        className="strava-sec-left",
                        children=[
                            html.Span(className="sec-bar"),
                            html.H4("Autopsie des abandons (DNF) & Équipement", className="strava-sec-title"),
                        ],
                    ),
                ),

                dbc.Row(
                    className="g-3",
                    children=[
                        dbc.Col(
                            lg=5,
                            children=html.Div(
                                className="strava-card",
                                children=[
                                    html.Div(
                                        className="strava-card-head",
                                        children=[
                                            html.Div([
                                                html.H5("Autopsie des abandons (DNF)", className="strava-card-title"),
                                                html.P("Taux de décrochage et tronçons critiques", className="strava-card-sub"),
                                            ]),
                                            dbc.RadioItems(
                                                id="dnf-view",
                                                className="strava-seg",
                                                inputClassName="btn-check",
                                                labelClassName="btn strava-seg-btn",
                                                labelCheckedClassName="active",
                                                options=[
                                                    {"label": "Sas", "value": "sas"},
                                                    {"label": "Âge", "value": "age"},
                                                    {"label": "Tronçon", "value": "troncon"},
                                                ],
                                                value="sas",
                                            ),
                                        ],
                                    ),
                                    html.Div(
                                        className="strava-card-body",
                                        children=[
                                            dcc.Graph(id="plot-dnf", config={"displayModeBar": False}, style={"height": "345px"}),
                                            html.Div(id="dnf-insight"),
                                        ],
                                    ),
                                ],
                            ),
                        ),
                        dbc.Col(
                            lg=7,
                            children=html.Div(
                                className="strava-card",
                                children=[
                                    html.Div(
                                        className="strava-card-head",
                                        children=[
                                            html.Div([
                                                html.H5("La guerre des chaussures", className="strava-card-title"),
                                                html.P("Volume, chrono moyen et écart corrigé à sas égal", className="strava-card-sub"),
                                            ]),
                                            dbc.RadioItems(
                                                id="shoes-sort",
                                                className="strava-seg",
                                                inputClassName="btn-check",
                                                labelClassName="btn strava-seg-btn",
                                                labelCheckedClassName="active",
                                                options=[
                                                    {"label": "Popularité", "value": "pop"},
                                                    {"label": "Vitesse", "value": "speed"},
                                                ],
                                                value="pop",
                                            ),
                                        ],
                                    ),
                                    html.Div(
                                        className="strava-card-body",
                                        children=[
                                            dcc.Graph(id="plot-shoes", config={"displayModeBar": False}, style={"height": "345px"}),
                                            html.Div(id="shoes-insight"),
                                        ],
                                    ),
                                ],
                            ),
                        ),
                    ],
                ),

                # 6. Section 3 — Trophées & Fun Facts cumulés
                html.Div(
                    className="strava-sec-head",
                    children=html.Div(
                        className="strava-sec-left",
                        children=[
                            html.Span(className="sec-bar"),
                            html.H4("Trophées & Chiffres cumulés du peloton", className="strava-sec-title"),
                        ],
                    ),
                ),

                dbc.Row(
                    className="g-3",
                    children=[
                        dbc.Col(md=4, children=html.Div(id="fun-distance-card")),
                        dbc.Col(md=4, children=html.Div(id="fun-hydration-card")),
                        dbc.Col(md=4, children=html.Div(id="fun-time-card")),
                    ],
                ),
            ],
        ),
    ],
)


# ==============================================================================
# 5. CALLBACKS (MODULAIRES & RÉACTIFS)
# ==============================================================================

@app.callback(
    Output("app-shell", "className"),
    Input("dark-mode-switch", "value"),
)
def switch_theme(is_dark):
    return "theme-dark" if is_dark else "theme-light"


@app.callback(
    Output("filter-nat", "value"),
    Output("filter-age", "value"),
    Output("filter-sas", "value"),
    Input("reset-btn", "n_clicks"),
    prevent_initial_call=True,
)
def reset_filters(_):
    return [], [], []


@app.callback(
    Output("header-peloton-status", "children"),
    Output("kpi-total-val", "children"),
    Output("kpi-total-sub", "children"),
    Output("kpi-men-val", "children"),
    Output("kpi-men-sub", "children"),
    Output("kpi-women-val", "children"),
    Output("kpi-women-sub", "children"),
    Output("kpi-fin-val", "children"),
    Output("kpi-fin-sub", "children"),
    Output("record-badge", "children"),
    Output("fun-distance-card", "children"),
    Output("fun-hydration-card", "children"),
    Output("fun-time-card", "children"),
    Input("filter-nat", "value"),
    Input("filter-age", "value"),
    Input("filter-sas", "value"),
)
def update_kpis_and_fun(nat, age, sas):
    df = filter_df(nat, age, sas)
    n_tot = len(df)
    n_men = int((df["sexe"] == "Homme").sum())
    n_wom = int((df["sexe"] == "Femme").sum())
    fin = df.loc[df["is_finisher"]]
    n_fin = len(fin)
    n_dnf = int(df["is_abandon"].sum())

    pct_peloton = (n_tot / len(DF) * 100) if len(DF) > 0 else 0
    pct_men = (n_men / n_tot * 100) if n_tot > 0 else 0
    pct_wom = (n_wom / n_tot * 100) if n_tot > 0 else 0
    pct_fin = (n_fin / n_tot * 100) if n_tot > 0 else 0
    med_min = fin["temps_officiel_min"].median() if n_fin > 0 else np.nan

    header_txt = f"{fmt_int(n_tot)} coureurs · {fmt_pct(pct_peloton, 1)}"

    # Badge KOM / Meilleur Chrono du filtre
    if n_fin > 0:
        best = fin.loc[fin["temps_officiel_min"].idxmin()]
        record_el = html.Div(
            className="kom-badge",
            children=[
                html.I(className="bi bi-trophy-fill"),
                f"CR / RECORD · {fmt_min_to_hms(best['temps_officiel_min'])} "
                f"({best['sexe']} · {best['nationalite']} · {best['marque_chaussures']})",
            ],
        )
    else:
        record_el = ""

    # Fun Facts (Style Trophées Strava)
    total_km = n_fin * 42.195
    earth_laps = total_km / 40075.0
    cups = n_fin * 8
    liters = cups * 0.15
    total_min = float(fin["temps_officiel_min"].sum()) if n_fin > 0 else 0.0
    total_hours = total_min / 60.0
    total_years = total_min / (60.0 * 24.0 * 365.25)

    card_dist = html.Div(
        className="trophy-card",
        children=[
            html.Div(
                className="trophy-top",
                children=[
                    html.Div(html.I(className="bi bi-globe2"), className="trophy-medal medal-orange"),
                    html.Div([
                        html.Div("Challenge Distance", className="trophy-kicker"),
                        html.Div(f"{fmt_dec(earth_laps, 1)} × la Terre", className="trophy-val"),
                    ]),
                ],
            ),
            html.Div(
                [html.Strong(f"{fmt_int(total_km)} km", className="mono"), " cumulés par les finishers sélectionnés."],
                className="trophy-foot",
            ),
        ],
    )

    card_hydro = html.Div(
        className="trophy-card",
        children=[
            html.Div(
                className="trophy-top",
                children=[
                    html.Div(html.I(className="bi bi-droplet-fill"), className="trophy-medal medal-blue"),
                    html.Div([
                        html.Div("Ravitaillements", className="trophy-kicker"),
                        html.Div(f"{fmt_int(cups)} gobelets", className="trophy-val"),
                    ]),
                ],
            ),
            html.Div(
                ["Soit environ ", html.Strong(f"{fmt_int(liters)} litres", className="mono"), " distribués sur le parcours (8 verres/finisher)."],
                className="trophy-foot",
            ),
        ],
    )

    card_time = html.Div(
        className="trophy-card",
        children=[
            html.Div(
                className="trophy-top",
                children=[
                    html.Div(html.I(className="bi bi-stopwatch-fill"), className="trophy-medal medal-gold"),
                    html.Div([
                        html.Div("Temps en mouvement", className="trophy-kicker"),
                        html.Div(f"{fmt_dec(total_years, 1)} années", className="trophy-val"),
                    ]),
                ],
            ),
            html.Div(
                ["Équivalent à ", html.Strong(f"{fmt_int(total_hours)} heures", className="mono"), " d'effort cumulé dans Paris."],
                className="trophy-foot",
            ),
        ],
    )

    return (
        header_txt,
        fmt_int(n_tot), f"Médiane {fmt_min_to_hms(med_min)}",
        fmt_int(n_men), f"{fmt_pct(pct_men, 1)} du peloton",
        fmt_int(n_wom), f"{fmt_pct(pct_wom, 1)} du peloton",
        fmt_int(n_fin), f"{fmt_pct(pct_fin, 1)} réussite · {fmt_int(n_dnf)} DNF",
        record_el,
        card_dist, card_hydro, card_time,
    )


@app.callback(
    Output("sim-output", "children"),
    Output("plot-barriers", "figure"),
    Output("barriers-insight", "children"),
    Input("filter-nat", "value"),
    Input("filter-age", "value"),
    Input("filter-sas", "value"),
    Input("pace-slider", "value"),
    Input("dark-mode-switch", "value"),
)
def update_sim_and_barriers(nat, age, sas, pace_sec, is_dark):
    df = filter_df(nat, age, sas)
    fin_times = df.loc[df["is_finisher"], "temps_officiel_min"].dropna().to_numpy()
    n_fin = len(fin_times)
    pal = get_palette(is_dark)

    pace_sec = 330 if pace_sec is None else pace_sec
    pace_min = pace_sec / 60.0
    speed_kmh = 60.0 / pace_min
    est_time_min = pace_min * 42.195
    pace_str = f"{pace_sec // 60}:{pace_sec % 60:02d}"

    # 1. Rendu Simulateur (Allure + Vitesse km/h + Chrono + % battu)
    if n_fin == 0:
        sim_el = html.Div(
            className="sim-grid",
            children=[
                html.Div(className="sim-kpi", children=[
                    html.Div("Allure & Vitesse", className="sim-kpi-lbl"),
                    html.Div(f"{pace_str}/km · {fmt_dec(speed_kmh, 1)} km/h", className="sim-kpi-val"),
                ]),
                html.Div(className="sim-kpi", children=[
                    html.Div("Chrono estimé", className="sim-kpi-lbl"),
                    html.Div(fmt_min_to_hms(est_time_min), className="sim-kpi-val"),
                ]),
                html.Div(className="sim-kpi", children=[
                    html.Div("Peloton battu", className="sim-kpi-lbl"),
                    html.Div("—", className="sim-kpi-val"),
                ]),
                html.Div(className="sim-kpi", children=[
                    html.Div("Rang virtuel", className="sim-kpi-lbl"),
                    html.Div("Aucun finisher", className="sim-kpi-val"),
                ]),
            ],
        )
        return sim_el, empty_fig(is_dark=is_dark), ""

    beaten = int((fin_times > est_time_min).sum())
    pct_beaten = beaten / n_fin * 100.0
    rank_est = int((fin_times < est_time_min).sum()) + 1

    sim_el = html.Div([
        html.Div(
            className="sim-grid",
            children=[
                html.Div(className="sim-kpi", children=[
                    html.Div("Allure & Vitesse", className="sim-kpi-lbl"),
                    html.Div(f"{pace_str}/km · {fmt_dec(speed_kmh, 1)} km/h", className="sim-kpi-val"),
                ]),
                html.Div(className="sim-kpi", children=[
                    html.Div("Chrono projeté", className="sim-kpi-lbl"),
                    html.Div(fmt_min_to_hms(est_time_min), className="sim-kpi-val"),
                ]),
                html.Div(className="sim-kpi", children=[
                    html.Div("Tu battrais", className="sim-kpi-lbl"),
                    html.Div(fmt_pct(pct_beaten, 1), className="sim-kpi-val orange"),
                ]),
                html.Div(className="sim-kpi", children=[
                    html.Div("Rang virtuel", className="sim-kpi-lbl"),
                    html.Div(f"#{fmt_int(rank_est)} / {fmt_int(n_fin)}", className="sim-kpi-val"),
                ]),
            ],
        ),
        html.Div(
            className="sim-progress-track",
            children=html.Div(className="sim-progress-fill", style={"width": f"{round(pct_beaten, 1)}%"}),
        ),
    ])

    # 2. Histogramme des Barrières Psychologiques (pré-agrégé en NumPy)
    bins = np.floor(fin_times / 2.0) * 2.0
    bin_starts, counts = np.unique(bins, return_counts=True)
    bin_mids = bin_starts + 1.0

    is_spike = (
        ((bin_starts >= 176) & (bin_starts < 180))
        | ((bin_starts >= 206) & (bin_starts < 210))
        | ((bin_starts >= 236) & (bin_starts < 240))
        | ((bin_starts >= 266) & (bin_starts < 270))
    )
    colors = np.where(is_spike, pal["orange"], pal["blue"])
    pcts = counts / n_fin * 100.0

    hover_txt = [
        f"<b>{fmt_min_to_hm(b)} – {fmt_min_to_hm(b + 2)}</b><br>"
        f"Finishers : <b>{fmt_int(c)}</b> ({fmt_pct(p, 2)})"
        + ("<br><span style='color:#FF8A3D;'>⚡ Pic de sprint sous barrière</span>" if sp else "")
        for b, c, p, sp in zip(bin_starts, counts, pcts, is_spike)
    ]

    barriers = [180, 210, 240, 270]
    barrier_labels = ["3h00", "3h30", "4h00", "4h30"]

    shapes = [
        {
            "type": "line", "x0": b, "x1": b, "y0": 0, "y1": 1, "yref": "paper",
            "line": {"color": pal["rule"], "width": 1.3, "dash": "dot"},
        }
        for b in barriers
    ]
    annotations = [
        {
            "x": b, "y": 1.05, "yref": "paper",
            "text": f"<b>{lbl}</b>",
            "showarrow": False,
            "font": {"family": "JetBrains Mono", "size": 10.5, "color": pal["orange"]},
            "bgcolor": "rgba(255,91,26,0.16)" if is_dark else "rgba(252,76,2,0.10)",
            "borderpad": 3,
        }
        for b, lbl in zip(barriers, barrier_labels)
    ]

    x_min_plot = max(120, int(np.floor(bin_starts.min() / 30) * 30))
    x_max_plot = min(420, int(np.ceil(bin_starts.max() / 30) * 30))
    if x_min_plot <= est_time_min <= x_max_plot:
        shapes.append({
            "type": "line", "x0": est_time_min, "x1": est_time_min,
            "y0": 0, "y1": 0.93, "yref": "paper",
            "line": {"color": pal["gold"], "width": 2.6},
        })
        annotations.append({
            "x": est_time_min, "y": 0.93, "yref": "paper",
            "text": f"<b>TOI · {fmt_min_to_hm(est_time_min)}</b>",
            "showarrow": False,
            "yanchor": "bottom",
            "font": {"family": "JetBrains Mono", "size": 10, "color": "#FFFFFF"},
            "bgcolor": pal["gold"],
            "borderpad": 3,
        })

    tick_vals = list(range(120, 421, 30))

    fig = go.Figure(
        go.Bar(
            x=bin_mids,
            y=counts,
            width=1.85,
            marker={"color": colors, "line": {"width": 0}},
            hovertext=hover_txt,
            hoverinfo="text",
            showlegend=False,
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 48, "r": 16, "t": 32, "b": 42},
        xaxis={
            "title": {"text": "Temps officiel d'arrivée", "font": {"size": 12, "color": pal["muted"]}},
            "tickvals": tick_vals,
            "ticktext": [fmt_min_to_hm(t) for t in tick_vals],
            "tickfont": {"family": "JetBrains Mono", "size": 10.5, "color": pal["muted"]},
            "gridcolor": pal["grid"],
            "zeroline": False,
        },
        yaxis={
            "title": {"text": "Finishers", "font": {"size": 12, "color": pal["muted"]}},
            "tickfont": {"family": "JetBrains Mono", "size": 10.5, "color": pal["muted"]},
            "gridcolor": pal["grid"],
            "zeroline": False,
        },
        shapes=shapes,
        annotations=annotations,
        hoverlabel={
            "bgcolor": pal["hover"],
            "bordercolor": pal["orange"],
            "font": {"family": "Inter", "size": 12, "color": "#FFFFFF"},
        },
    )

    mins_floor, mins_counts = np.unique(np.floor(fin_times), return_counts=True)
    peak_idx = int(np.argmax(mins_counts))
    q1, q3 = np.quantile(fin_times, [0.25, 0.75])

    insight = html.Div(
        className="strava-insight blue",
        children=[
            html.Strong("Heure de pointe Avenue Foch : "),
            "pic à ",
            html.Strong(f"{fmt_int(mins_counts[peak_idx])} arrivées/min", className="mono"),
            " autour de ",
            html.Span(fmt_min_to_hm(mins_floor[peak_idx]), className="mono"),
            " · 50 % du peloton termine entre ",
            html.Span(fmt_min_to_hm(q1), className="mono"),
            " et ",
            html.Span(fmt_min_to_hm(q3), className="mono"),
            ".",
        ],
    )

    return sim_el, fig, insight


@app.callback(
    Output("plot-pacing", "figure"),
    Output("pacing-insight", "children"),
    Input("filter-nat", "value"),
    Input("filter-age", "value"),
    Input("filter-sas", "value"),
    Input("pacing-view", "value"),
    Input("dark-mode-switch", "value"),
)
def update_pacing(nat, age, sas, view, is_dark):
    df = filter_df(nat, age, sas)
    fin = df.loc[df["is_finisher"] & df["gestion_course"].notna() & (df["gestion_course"] != "Abandon")]
    if fin.empty:
        return empty_fig(is_dark=is_dark), ""

    pal = get_palette(is_dark)
    strat_order = [
        "Negative Split (Accélération)",
        "Allure régulière",
        "Positive Split (Mur du 30e km)",
    ]
    strat_colors = {
        "Negative Split (Accélération)":  pal["pr"],
        "Allure régulière":               pal["blue"],
        "Positive Split (Mur du 30e km)": pal["orange"],
    }
    strat_short = {
        "Negative Split (Accélération)":  "Negative Split",
        "Allure régulière":               "Allure régulière",
        "Positive Split (Mur du 30e km)": "Mur du 30e km",
    }

    by_sex = fin.loc[fin["sexe"].isin(["Femme", "Homme"])].groupby(["sexe", "gestion_course"]).size().reset_index(name="n")
    by_sex = by_sex.rename(columns={"sexe": "groupe"})
    glob = fin.groupby("gestion_course").size().reset_index(name="n")
    glob["groupe"] = "Global"

    summary = pd.concat([by_sex, glob], ignore_index=True)
    summary["total"] = summary.groupby("groupe")["n"].transform("sum")
    summary["pct"] = summary["n"] / summary["total"] * 100.0

    if view == "donut":
        sub = summary.loc[summary["groupe"] == "Global"].copy()
        sub["ord"] = sub["gestion_course"].map({s: i for i, s in enumerate(strat_order)})
        sub = sub.sort_values("ord")

        hover = [
            f"<b>{r['gestion_course']}</b><br>Finishers : <b>{fmt_int(r['n'])}</b> ({fmt_pct(r['pct'], 1)})"
            for _, r in sub.iterrows()
        ]

        fig = go.Figure(
            go.Pie(
                labels=[strat_short.get(s, s) for s in sub["gestion_course"]],
                values=sub["n"],
                hole=0.62,
                sort=False,
                direction="clockwise",
                text=[f"{r['pct']:.1f}%" for _, r in sub.iterrows()],
                textinfo="text",
                textfont={"family": "JetBrains Mono", "size": 11.5, "color": "#FFFFFF"},
                hovertext=hover,
                hoverinfo="text",
                marker={
                    "colors": [strat_colors.get(s, pal["slate"]) for s in sub["gestion_course"]],
                    "line": {"color": pal["card"], "width": 2.5},
                },
            )
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin={"l": 8, "r": 8, "t": 12, "b": 44},
            legend={
                "orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.08,
                "font": {"family": "Inter", "size": 11.5, "color": pal["muted"]},
            },
            annotations=[{
                "text": f"<span style='font-size:18px;font-weight:700;font-family:JetBrains Mono;'>{fmt_int(sub['n'].sum())}</span>"
                        f"<br><span style='font-size:11px;color:{pal['muted']};'>Finishers</span>",
                "x": 0.5, "y": 0.5, "showarrow": False,
                "font": {"color": pal["ink"]},
            }],
            hoverlabel={
                "bgcolor": pal["hover"], "bordercolor": pal["orange"],
                "font": {"family": "Inter", "size": 12, "color": "#FFFFFF"},
            },
        )
    else:
        fig = go.Figure()
        for st in strat_order:
            sub = summary.loc[summary["gestion_course"] == st]
            if sub.empty:
                continue
            fig.add_trace(
                go.Bar(
                    x=sub["pct"],
                    y=sub["groupe"],
                    name=strat_short[st],
                    orientation="h",
                    marker={"color": strat_colors[st], "line": {"color": pal["card"], "width": 1.5}},
                    text=[f"{p:.1f}%" if p >= 9 else "" for p in sub["pct"]],
                    textposition="inside",
                    insidetextanchor="middle",
                    textfont={"family": "JetBrains Mono", "size": 11.5, "color": "#FFFFFF"},
                    hovertext=[
                        f"<b>{r['groupe']} · {st}</b><br>"
                        f"Part : <b>{fmt_pct(r['pct'], 1)}</b><br>"
                        f"Coureurs : {fmt_int(r['n'])} / {fmt_int(r['total'])}"
                        for _, r in sub.iterrows()
                    ],
                    hoverinfo="text",
                )
            )
        fig.update_layout(
            barmode="stack",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin={"l": 64, "r": 14, "t": 14, "b": 48},
            xaxis={
                "title": "", "range": [0, 100], "ticksuffix": "%",
                "tickfont": {"family": "JetBrains Mono", "size": 10.5, "color": pal["muted"]},
                "gridcolor": pal["grid"], "zeroline": False,
            },
            yaxis={
                "title": "",
                "tickfont": {"family": "Inter", "size": 12, "color": pal["ink"]},
                "categoryorder": "array",
                "categoryarray": ["Global", "Homme", "Femme"],
            },
            legend={
                "orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.17,
                "font": {"family": "Inter", "size": 11.5, "color": pal["muted"]},
            },
            hoverlabel={
                "bgcolor": pal["hover"], "bordercolor": pal["orange"],
                "font": {"family": "Inter", "size": 12, "color": "#FFFFFF"},
            },
        )

    w_row = summary.loc[(summary["groupe"] == "Femme") & (summary["gestion_course"] == "Positive Split (Mur du 30e km)"), "pct"]
    m_row = summary.loc[(summary["groupe"] == "Homme") & (summary["gestion_course"] == "Positive Split (Mur du 30e km)"), "pct"]
    if len(w_row) == 1 and len(m_row) == 1:
        w_val, m_val = float(w_row.iloc[0]), float(m_row.iloc[0])
        diff = m_val - w_val
        if diff > 0.2:
            msg = [
                html.Strong("Gestion H/F : "),
                "les femmes résistent mieux au mur (",
                html.Strong(fmt_pct(w_val, 1), className="mono"),
                " vs ",
                html.Strong(fmt_pct(m_val, 1), className="mono"),
                " chez les hommes, soit ",
                html.Strong(f"-{fmt_dec(diff, 1)} pts", className="mono"),
                ").",
            ]
        elif diff < -0.2:
            msg = [
                html.Strong("Gestion H/F : "),
                "dans ce filtre, les hommes subissent moins le mur (",
                html.Strong(fmt_pct(m_val, 1), className="mono"),
                " vs ",
                html.Strong(fmt_pct(w_val, 1), className="mono"),
                ").",
            ]
        else:
            msg = [html.Strong("Gestion H/F : "), f"taux de mur quasi identique autour de {fmt_pct(w_val, 1)}."]
        insight = html.Div(msg, className="strava-insight")
    else:
        insight = ""

    return fig, insight


@app.callback(
    Output("plot-dnf", "figure"),
    Output("dnf-insight", "children"),
    Input("filter-nat", "value"),
    Input("filter-age", "value"),
    Input("filter-sas", "value"),
    Input("dnf-view", "value"),
    Input("dark-mode-switch", "value"),
)
def update_dnf(nat, age, sas, view, is_dark):
    df = filter_df(nat, age, sas)
    if df.empty:
        return empty_fig(is_dark=is_dark), ""

    n_dnf_tot = int(df["is_abandon"].sum())
    if n_dnf_tot == 0:
        return (
            empty_fig("Aucun abandon (0,0 % DNF) dans cette sélection.", is_dark=is_dark),
            html.Div([html.Strong("100 % de finishers "), "dans le sous-ensemble filtré."], className="strava-insight blue"),
        )

    pal = get_palette(is_dark)
    avg_dnf = n_dnf_tot / len(df) * 100.0

    if view == "troncon":
        seg_order = [
            "Avant le Semi (0 – 21,1 km)",
            "Entre le Semi et le 30e km",
            "Après le 30e km (30 – 42,2 km)",
        ]
        seg_short = {
            "Avant le Semi (0 – 21,1 km)":    "0 – 21,1 km",
            "Entre le Semi et le 30e km":     "21,1 – 30 km",
            "Après le 30e km (30 – 42,2 km)": "30 – 42,2 km",
        }
        seg_col = {
            "Avant le Semi (0 – 21,1 km)":    pal["slate"],
            "Entre le Semi et le 30e km":     pal["gold"],
            "Après le 30e km (30 – 42,2 km)": pal["orange"],
        }

        sub = df.loc[df["is_abandon"]].groupby("troncon_abandon").size().reindex(seg_order, fill_value=0).reset_index(name="n")
        sub = sub.loc[sub["n"] > 0]
        sub["pct"] = sub["n"] / n_dnf_tot * 100.0

        fig = go.Figure(
            go.Bar(
                x=[seg_short[s] for s in sub["troncon_abandon"]],
                y=sub["pct"],
                marker={"color": [seg_col[s] for s in sub["troncon_abandon"]]},
                text=[f"{fmt_dec(p, 1)}%<br>({fmt_int(n)})" for p, n in zip(sub["pct"], sub["n"])],
                textposition="outside",
                textfont={"family": "JetBrains Mono", "size": 11, "color": pal["ink"]},
                hovertext=[
                    f"<b>{s}</b><br>Abandons : <b>{fmt_int(n)}</b> ({fmt_pct(p, 1)} des DNF)"
                    for s, n, p in zip(sub["troncon_abandon"], sub["n"], sub["pct"])
                ],
                hoverinfo="text",
                showlegend=False,
            )
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin={"l": 46, "r": 16, "t": 28, "b": 46},
            xaxis={
                "title": {"text": "Tronçon estimé (selon temps intermédiaires)", "font": {"size": 11.5, "color": pal["muted"]}},
                "tickfont": {"family": "JetBrains Mono", "size": 11, "color": pal["ink"]},
                "categoryorder": "array",
                "categoryarray": list(seg_short.values()),
            },
            yaxis={
                "title": {"text": "Part des DNF (%)", "font": {"size": 11.5, "color": pal["muted"]}},
                "range": [0, max(float(sub["pct"].max()), 10.0) * 1.28],
                "ticksuffix": "%",
                "tickfont": {"family": "JetBrains Mono", "size": 10.5, "color": pal["muted"]},
                "gridcolor": pal["grid"],
                "zeroline": False,
            },
            hoverlabel={
                "bgcolor": pal["hover"], "bordercolor": pal["orange"],
                "font": {"family": "Inter", "size": 12, "color": "#FFFFFF"},
            },
        )
    else:
        col = "categorie_age" if view == "age" else "sas_depart"
        order_ref = list(reversed(CHOICES_AGE if view == "age" else CHOICES_SAS))

        grp = (
            df.dropna(subset=[col])
            .groupby(col, as_index=False)
            .agg(n_tot=("is_abandon", "size"), n_dnf=("is_abandon", "sum"))
        )
        if grp.empty:
            return empty_fig(is_dark=is_dark), ""

        grp["taux"] = grp["n_dnf"] / grp["n_tot"] * 100.0
        max_taux = float(grp["taux"].max())
        present_order = [x for x in order_ref if x in set(grp[col])] + [x for x in grp[col] if x not in order_ref]
        grp["ord"] = grp[col].map({x: i for i, x in enumerate(present_order)})
        grp = grp.sort_values("ord")

        bar_cols = [pal["orange"] if (t == max_taux and max_taux > 0) else pal["slate"] for t in grp["taux"]]

        fig = go.Figure(
            go.Bar(
                x=grp["taux"],
                y=grp[col],
                orientation="h",
                marker={"color": bar_cols},
                text=[f" {fmt_pct(t, 1)}" for t in grp["taux"]],
                textposition="outside",
                textfont={"family": "JetBrains Mono", "size": 10.5, "color": pal["ink"]},
                hovertext=[
                    f"<b>{r[col]}</b><br>"
                    f"Taux DNF : <b>{fmt_pct(r['taux'], 2)}</b><br>"
                    f"Abandons : {fmt_int(r['n_dnf'])} / {fmt_int(r['n_tot'])} partants"
                    for _, r in grp.iterrows()
                ],
                hoverinfo="text",
                showlegend=False,
            )
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin={"l": 128, "r": 44, "t": 26, "b": 38},
            xaxis={
                "title": {"text": "Taux d'abandon (%)", "font": {"size": 11.5, "color": pal["muted"]}},
                "range": [0, max(max_taux, avg_dnf, 1.0) * 1.32],
                "ticksuffix": "%",
                "tickfont": {"family": "JetBrains Mono", "size": 10.5, "color": pal["muted"]},
                "gridcolor": pal["grid"],
                "zeroline": False,
            },
            yaxis={
                "title": "",
                "tickfont": {"family": "Inter", "size": 11, "color": pal["ink"]},
                "categoryorder": "array",
                "categoryarray": present_order,
            },
            shapes=[{
                "type": "line", "x0": avg_dnf, "x1": avg_dnf, "y0": 0, "y1": 1, "yref": "paper",
                "line": {"color": pal["rule"], "width": 1.4, "dash": "dot"},
            }],
            annotations=[{
                "x": avg_dnf, "y": 1.06, "yref": "paper",
                "text": f"Moy. {fmt_pct(avg_dnf, 1)}",
                "showarrow": False,
                "font": {"family": "JetBrains Mono", "size": 10, "color": pal["muted"]},
            }],
            hoverlabel={
                "bgcolor": pal["hover"], "bordercolor": pal["orange"],
                "font": {"family": "Inter", "size": 12, "color": "#FFFFFF"},
            },
        )

    parts = [
        html.Strong("Bilan DNF : "),
        html.Strong(f"{fmt_int(n_dnf_tot)} abandons", className="mono"),
        " (",
        html.Span(fmt_pct(avg_dnf, 1), className="mono"),
        ")",
    ]

    sex_grp = df.loc[df["sexe"].isin(["Homme", "Femme"])].groupby("sexe")["is_abandon"].mean() * 100.0
    if "Homme" in sex_grp and "Femme" in sex_grp:
        parts += [
            " · H : ", html.Span(fmt_pct(sex_grp["Homme"], 1), className="mono"),
            " vs F : ", html.Span(fmt_pct(sex_grp["Femme"], 1), className="mono"),
        ]

    sas_grp = df.dropna(subset=["sas_depart"]).groupby("sas_depart").agg(n=("is_abandon", "size"), r=("is_abandon", "mean"))
    sas_grp = sas_grp.loc[sas_grp["n"] >= 10]
    if not sas_grp.empty:
        top_sas = sas_grp["r"].idxmax()
        parts += [
            " · Pic dans ", html.Strong(top_sas),
            " (", html.Span(fmt_pct(sas_grp.loc[top_sas, "r"] * 100.0, 1), className="mono"), ")",
        ]
    parts.append(".")

    return fig, html.Div(parts, className="strava-insight")


@app.callback(
    Output("plot-shoes", "figure"),
    Output("shoes-insight", "children"),
    Input("filter-nat", "value"),
    Input("filter-age", "value"),
    Input("filter-sas", "value"),
    Input("shoes-sort", "value"),
    Input("dark-mode-switch", "value"),
)
def update_shoes(nat, age, sas, sort_by, is_dark):
    df = filter_df(nat, age, sas).dropna(subset=["marque_chaussures"])
    if df.empty:
        return empty_fig(is_dark=is_dark), ""

    pal = get_palette(is_dark)
    n_all = len(df)
    fin_df = df.loc[df["is_finisher"]]

    pop = df.groupby("marque_chaussures", as_index=False).agg(
        n_total=("is_finisher", "size"),
        n_fin=("is_finisher", "sum"),
    )
    spd = fin_df.groupby("marque_chaussures", as_index=False).agg(
        temps_moy=("temps_officiel_min", "mean"),
        allure_moy=("allure_moyenne", "mean"),
        delta_sas=("delta_vs_sas", "mean"),
    )
    sh = pop.merge(spd, on="marque_chaussures", how="left")
    sh["part_marche"] = sh["n_total"] / n_all * 100.0
    sh["speed_rank"] = sh["temps_moy"].rank(method="min", ascending=True)

    if sort_by == "speed":
        sh = sh.sort_values("temps_moy", ascending=False, na_position="first")
    else:
        sh = sh.sort_values("n_total", ascending=True)

    brands = sh["marque_chaussures"].tolist()
    max_n = max(int(sh["n_total"].max()), 1)

    x_stems, y_stems = [], []
    for _, r in sh.iterrows():
        x_stems.extend([0, r["n_total"], None])
        y_stems.extend([r["marque_chaussures"], r["marque_chaussures"], None])

    dot_cols, labels, hovers = [], [], []
    for _, r in sh.iterrows():
        rk = r["speed_rank"]
        if rk == 1:
            dot_cols.append(pal["orange"])
            badge = "#1 · "
        elif rk == 2:
            dot_cols.append(pal["gold"])
            badge = "#2 · "
        else:
            dot_cols.append(pal["blue"])
            badge = ""

        if pd.isna(r["temps_moy"]):
            labels.append(f"{fmt_int(r['n_total'])} coureurs")
        else:
            labels.append(f"{badge}{fmt_min_to_hms(r['temps_moy'])} ({fmt_pace(r['allure_moy'])})")

        top_tag = " · <span style='color:#FF8A3D;'>★ Top Vitesse</span>" if (pd.notna(rk) and rk <= 2) else ""
        hovers.append(
            f"<b>{r['marque_chaussures']}</b>{top_tag}<br>"
            f"Coureurs : <b>{fmt_int(r['n_total'])}</b> ({fmt_pct(r['part_marche'], 1)})<br>"
            f"Temps moyen : <b>{fmt_min_to_hms(r['temps_moy'])}</b> ({fmt_pace(r['allure_moy'])})<br>"
            f"Écart moyen à sas égal : <b>{fmt_signed_min(r['delta_sas'])}</b><br>"
            f"Taux Finishers : {fmt_pct(r['n_fin'] / r['n_total'] * 100.0, 1)}"
        )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_stems,
            y=y_stems,
            mode="lines",
            line={"color": pal["stem"], "width": 3},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sh["n_total"],
            y=sh["marque_chaussures"],
            mode="markers",
            marker={"size": 15, "color": dot_cols, "line": {"color": pal["card"], "width": 2.5}},
            hovertext=hovers,
            hoverinfo="text",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sh["n_total"] + max_n * 0.03,
            y=sh["marque_chaussures"],
            mode="text",
            text=labels,
            textposition="middle right",
            textfont={"family": "JetBrains Mono", "size": 10.5, "color": pal["ink"]},
            hoverinfo="skip",
            showlegend=False,
        )
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"l": 105, "r": 18, "t": 14, "b": 38},
        xaxis={
            "title": {"text": "Nombre de coureurs équipés", "font": {"size": 11.5, "color": pal["muted"]}},
            "range": [0, max_n * 1.66],
            "tickfont": {"family": "JetBrains Mono", "size": 10.5, "color": pal["muted"]},
            "gridcolor": pal["grid"],
            "zeroline": False,
        },
        yaxis={
            "title": "",
            "tickfont": {"family": "Inter", "size": 12, "color": pal["ink"]},
            "categoryorder": "array",
            "categoryarray": brands,
        },
        hoverlabel={
            "bgcolor": pal["hover"], "bordercolor": pal["orange"],
            "font": {"family": "Inter", "size": 12, "color": "#FFFFFF"},
        },
    )

    valid_spd = sh.dropna(subset=["temps_moy"])
    if not valid_spd.empty:
        top_pop = sh.loc[sh["n_total"].idxmax()]
        top_spd = valid_spd.loc[valid_spd["temps_moy"].idxmin()]
        insight = html.Div(
            className="strava-insight blue",
            children=[
                html.Strong("Volume vs Vitesse : "),
                html.Strong(top_pop["marque_chaussures"]),
                " domine en volume (",
                html.Span(fmt_pct(top_pop["part_marche"], 1), className="mono"),
                "), tandis que ",
                html.Strong(top_spd["marque_chaussures"]),
                " signe la meilleure moyenne (",
                html.Span(fmt_min_to_hms(top_spd["temps_moy"]), className="mono"),
                " · écart à sas égal : ",
                html.Span(fmt_signed_min(top_spd["delta_sas"]), className="mono"),
                ").",
            ],
        )
    else:
        insight = ""

    return fig, insight


# ==============================================================================
# 6. LANCEMENT
# ==============================================================================

if __name__ == "__main__":
    app.run(debug=True)