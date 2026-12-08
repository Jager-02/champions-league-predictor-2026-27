"""Dashboard público de resultados para el predictor de Champions League."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
METRICS_FILE = ROOT / "data" / "processed" / "ucl_metricas_holdout_2025_2026.json"
TOP8_FILE = OUTPUTS / "probabilidad_top8.csv"
MATCHES_FILE = OUTPUTS / "predicciones_partidos.csv"
METADATA_FILE = OUTPUTS / "actualizacion_ucl_metadata.json"

COLORS = {
    "mint": "#25835F",
    "mint_dark": "#39795C",
    "sage": "#91A68F",
    "gold": "#B68A42",
    "rose": "#B66B61",
    "ink": "#26332A",
    "muted": "#68746A",
    "grid": "rgba(47, 66, 49, 0.12)",
    "panel": "#FFFFFF",
}


st.set_page_config(
    page_title="Predictor Champions League 2026/27",
    layout="wide",
    initial_sidebar_state="collapsed",
)


st.markdown(
    """
    <style>
      :root {color-scheme: light;}
      [data-testid="stAppViewContainer"] {
        background:
          radial-gradient(ellipse at 8% 8%, rgba(203, 218, 198, .2), transparent 34%),
          radial-gradient(ellipse at 94% 10%, rgba(230, 216, 190, .2), transparent 32%),
          linear-gradient(145deg, #ffffff 0%, #fbfcf9 54%, #f8faf6 100%);
        background-attachment: fixed;
      }
      .block-container {max-width: 1440px; padding: 1.5rem clamp(1rem, 3vw, 2.5rem) 3rem;}
      [data-testid="stHeader"] {background: rgba(255, 255, 255, .78); backdrop-filter: blur(18px);}
      [data-testid="stSidebar"] {
        background: linear-gradient(155deg, rgba(255, 255, 255, .94), rgba(248, 250, 246, .9));
        border-right: 1px solid rgba(58, 79, 57, .12);
        backdrop-filter: blur(28px) saturate(125%);
      }
      [data-testid="stMetric"] {
        min-height: 108px;
        background: linear-gradient(145deg, rgba(255, 255, 255, .88), rgba(249, 251, 247, .76));
        border: 1px solid rgba(72, 95, 69, .15);
        box-shadow: 0 14px 32px rgba(44, 63, 43, .08), inset 0 1px 0 rgba(255, 255, 255, .95);
        backdrop-filter: blur(24px) saturate(125%);
        padding: .95rem 1.05rem;
        border-radius: 20px;
      }
      [data-testid="stMetricLabel"] p {color: #68746a; font-size: .8rem; line-height: 1.25; white-space: normal;}
      [data-testid="stMetricValue"] {color: #26332a;}
      [data-testid="stMetricValue"] div {font-size: clamp(1.25rem, 2vw, 1.9rem); white-space: normal; overflow-wrap: anywhere;}
      [data-testid="stMetricDelta"] {font-size: .76rem;}
      .ucl-eyebrow {color:#39795c; font-size:.73rem; letter-spacing:.15em; font-weight:700; text-transform:uppercase;}
      .ucl-title {color:#26332a; font-size:clamp(2rem, 4vw, 3.15rem); line-height:1.06; font-weight:760; letter-spacing:-.035em; margin:.35rem 0 .7rem 0;}
      .ucl-subtitle {color:#566258; font-size:1.02rem; line-height:1.65; max-width:760px;}
      .ucl-hero {
        position: relative;
        overflow: hidden;
        isolation: isolate;
        background: radial-gradient(circle at 12% 5%, rgba(255, 255, 255, .9), transparent 36%),
                    linear-gradient(120deg, rgba(255, 255, 255, .78), rgba(250, 252, 248, .72) 54%, rgba(246, 249, 242, .84));
        border: 1px solid rgba(73, 96, 67, .16);
        border-radius: 28px;
        padding: clamp(1.35rem, 3vw, 2.3rem);
        margin: .4rem 0 1.25rem 0;
        box-shadow: 0 22px 54px rgba(47, 64, 43, .09), inset 0 1px 0 rgba(255, 255, 255, .98), inset 0 -1px 0 rgba(68, 91, 62, .04);
        backdrop-filter: blur(30px) saturate(125%);
      }
      .ucl-hero::before {content:""; position:absolute; inset:0; z-index:-1; background:linear-gradient(112deg, rgba(255,255,255,.72), transparent 30%, transparent 70%, rgba(231,221,194,.12)); pointer-events:none;}
      .ucl-pill {display:inline-block; color:#35634a; background:rgba(255,255,255,.72); border:1px solid rgba(70,103,74,.16); border-radius:999px; padding:.42rem .8rem; font-size:.78rem; margin-top:1rem; box-shadow:inset 0 1px 0 rgba(255,255,255,.95), 0 5px 16px rgba(45,65,42,.045); backdrop-filter:blur(18px);}
      .ucl-note {color:#68746a; font-size:.88rem; line-height:1.6;}
      .ucl-section-kicker {color:#39795c; font-size:.72rem; letter-spacing:.14em; text-transform:uppercase; font-weight:700; margin-bottom:.35rem;}
      div[data-testid="stTabs"] [data-baseweb="tab-list"] {gap:.35rem; border:1px solid rgba(57,91,60,.13); padding:.34rem; border-radius:999px; background:rgba(255,255,255,.78); box-shadow:inset 0 1px 0 rgba(255,255,255,.98), 0 8px 20px rgba(40,58,38,.055); backdrop-filter:blur(22px);}
      div[data-testid="stTabs"] button {font-weight:650; color:#59665c; border:1px solid transparent; border-radius:999px; padding:.68rem .95rem; transition:background .2s ease, box-shadow .2s ease;}
      div[data-testid="stTabs"] button[aria-selected="true"] {background:linear-gradient(135deg, rgba(224,237,222,.78), rgba(247,246,238,.92)); color:#28593f; border-color:rgba(66,105,68,.16); box-shadow:inset 0 1px 0 rgba(255,255,255,.98), 0 4px 12px rgba(47,66,43,.06);}
      div[data-testid="stAlert"] {border-radius:16px; border:1px solid rgba(57,91,60,.14); backdrop-filter:blur(14px);}
      [data-testid="stSelectbox"] [data-baseweb="select"] > div {background:rgba(255,255,255,.86); border-color:rgba(64,87,63,.18); border-radius:14px; box-shadow:inset 0 1px 0 rgba(255,255,255,.98), 0 3px 10px rgba(44,62,42,.035); backdrop-filter:blur(20px);}
      [data-testid="stDataFrame"] {border:1px solid rgba(64,87,63,.14); border-radius:16px; overflow:hidden; background:rgba(255,255,255,.78); backdrop-filter:blur(16px);}
      [data-testid="stPlotlyChart"] {border:1px solid rgba(64,87,63,.12); border-radius:20px; background:rgba(255,255,255,.66); box-shadow:inset 0 1px 0 rgba(255,255,255,.95), 0 10px 26px rgba(43,60,39,.045); backdrop-filter:blur(18px);}
      .ucl-leaders {display:grid; gap:.48rem; margin:.75rem 0 1rem;}
      .ucl-leader {display:grid; grid-template-columns:2rem minmax(0, 1fr) auto; align-items:center; gap:.55rem; padding:.63rem .72rem; border:1px solid rgba(65,93,62,.14); border-radius:15px; background:linear-gradient(120deg, rgba(255,255,255,.9), rgba(248,250,246,.75) 58%, rgba(245,242,231,.62)); box-shadow:inset 0 1px 0 rgba(255,255,255,.98), 0 6px 16px rgba(43,60,39,.045); backdrop-filter:blur(22px); transition:transform .18s ease, border-color .18s ease;}
      .ucl-leader:hover {transform:translateY(-1px); border-color:rgba(65,103,67,.28);}
      .ucl-leader-rank {color:#7a857a; font-size:.78rem; font-variant-numeric:tabular-nums;}
      .ucl-leader-team {color:#26332a; font-weight:600; font-size:.88rem; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;}
      .ucl-leader-prob {color:#287953; font-weight:700; font-size:.86rem; font-variant-numeric:tabular-nums;}
      .ucl-explain {padding:.95rem 1rem; border-radius:16px; border:1px solid rgba(65,93,62,.13); background:rgba(255,255,255,.76); color:#465349; line-height:1.6; box-shadow:inset 0 1px 0 rgba(255,255,255,.98), 0 6px 18px rgba(43,60,39,.04); backdrop-filter:blur(16px);}
      a {color:#39795c !important; text-decoration-color:rgba(57,121,92,.45);}
      a:hover {color:#24593f !important; text-decoration-color:#24593f;}
      @media (max-width: 720px) {
        .block-container {padding-top:1rem;}
        .ucl-hero {border-radius:22px;}
        div[data-testid="stTabs"] button {padding:.62rem .65rem; font-size:.83rem;}
        [data-testid="stMetric"] {padding:.8rem .85rem; min-height:96px;}
      }
      footer {visibility:hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=300, show_spinner=False)
def load_dashboard_data() -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    """Carga las salidas precomputadas del proyecto y las métricas del holdout."""
    required_paths = (TOP8_FILE, MATCHES_FILE, METADATA_FILE, METRICS_FILE)
    missing = [str(path.relative_to(ROOT)) for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Faltan archivos de datos: " + ", ".join(missing))

    ranking = pd.read_csv(TOP8_FILE)
    matches = pd.read_csv(MATCHES_FILE)
    with METADATA_FILE.open(encoding="utf-8") as file:
        metadata = json.load(file)
    with METRICS_FILE.open(encoding="utf-8") as file:
        metrics = json.load(file)

    required_ranking = {"equipo", "probabilidad_top8_pct", "posicion_actual_uefa", "puntos_actuales"}
    required_matches = {
        "fecha", "jornada", "equipo_local", "equipo_visitante",
        "goles_esperados_locales", "goles_esperados_visitantes",
        "probabilidad_victoria_local", "probabilidad_empate",
        "probabilidad_victoria_visitante", "marcador_mas_probable",
    }
    missing_ranking = required_ranking.difference(ranking.columns)
    missing_matches = required_matches.difference(matches.columns)
    if missing_ranking or missing_matches:
        details = []
        if missing_ranking:
            details.append("ranking: " + ", ".join(sorted(missing_ranking)))
        if missing_matches:
            details.append("partidos: " + ", ".join(sorted(missing_matches)))
        raise ValueError("Las columnas de salida no coinciden con lo esperado (" + "; ".join(details) + ").")

    ranking["probabilidad_top8_pct"] = pd.to_numeric(
        ranking["probabilidad_top8_pct"], errors="coerce"
    )
    matches["fecha"] = pd.to_datetime(matches["fecha"], errors="coerce")
    for column in (
        "goles_esperados_locales", "goles_esperados_visitantes",
        "probabilidad_victoria_local", "probabilidad_empate",
        "probabilidad_victoria_visitante", "jornada",
    ):
        matches[column] = pd.to_numeric(matches[column], errors="coerce")
    for column in ("posicion_actual_uefa", "puntos_actuales", "partidos_jugados"):
        if column in ranking.columns:
            ranking[column] = pd.to_numeric(ranking[column], errors="coerce")
    if "projected_order" in ranking.columns:
        ranking["projected_order"] = pd.to_numeric(ranking["projected_order"], errors="coerce")
    if "monte_carlo_95pct_margin_pp" in ranking.columns:
        ranking["monte_carlo_95pct_margin_pp"] = pd.to_numeric(
            ranking["monte_carlo_95pct_margin_pp"], errors="coerce"
        )

    ranking = ranking.dropna(subset=["equipo", "probabilidad_top8_pct"]).copy()
    matches = matches.dropna(subset=["equipo_local", "equipo_visitante", "fecha"]).copy()
    probability_max = matches[[
        "probabilidad_victoria_local", "probabilidad_empate", "probabilidad_victoria_visitante"
    ]].max().max()
    if pd.notna(probability_max) and probability_max <= 1.0001:
        for column in (
            "probabilidad_victoria_local", "probabilidad_empate",
            "probabilidad_victoria_visitante",
        ):
            matches[column] = matches[column] * 100

    ranking = ranking.sort_values(
        "probabilidad_top8_pct", ascending=False, kind="stable"
    ).reset_index(drop=True)
    matches = matches.sort_values(["fecha", "jornada"], kind="stable").reset_index(drop=True)
    return ranking, matches, metadata, metrics


def format_date(value: object, pattern: str = "%d/%m/%Y") -> str:
    parsed = pd.to_datetime(value, errors="coerce")
    return parsed.strftime(pattern) if pd.notna(parsed) else "Sin fecha"


def format_guatemala_timestamp(value: str | None) -> str:
    if not value:
        return "No disponible"
    timestamp = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(timestamp):
        return "No disponible"
    local = timestamp.tz_convert("America/Guatemala")
    return local.strftime("%d/%m/%Y %H:%M") + " (Guatemala)"


def percent(value: object, decimals: int = 1) -> str:
    number = pd.to_numeric(value, errors="coerce")
    return "—" if pd.isna(number) else f"{number:.{decimals}f}%"


def make_plot_layout(fig: go.Figure, height: int = 460) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="rgba(255,255,255,0)",
        font={"family": "Inter, Segoe UI, sans-serif", "color": COLORS["ink"], "size": 12},
        margin={"l": 8, "r": 12, "t": 18, "b": 8},
        height=height,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        hoverlabel={"bgcolor": "#FFFFFF", "bordercolor": "#DDE4DA", "font_color": COLORS["ink"]},
    )
    fig.update_xaxes(gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"], linecolor=COLORS["grid"])
    fig.update_yaxes(gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"], linecolor=COLORS["grid"])
    return fig


def render_dashboard() -> None:
    try:
        ranking, matches, metadata, metrics = load_dashboard_data()
    except (FileNotFoundError, ValueError, json.JSONDecodeError, pd.errors.ParserError) as exc:
        st.error(f"No se pudo cargar el tablero: {exc}")
        st.markdown(
            "<div class='ucl-explain'>La página necesita los archivos generados por <code>update_ucl_predictions.py</code> y el JSON de evaluación guardado en <code>data/processed/</code>.</div>",
            unsafe_allow_html=True,
        )
        st.stop()

    result_info = metadata.get("resultados", {})
    simulation_info = metadata.get("simulacion", {})
    model_info = metadata.get("modelo", {})
    last_finished = metadata.get("fecha_ultimo_partido_finalizado")
    last_update = format_guatemala_timestamp(metadata.get("actualizado_utc"))
    season = metadata.get("temporada", "2026/27")
    played = result_info.get("partidos_finalizados", len(matches))
    total_matches = result_info.get("partidos_fase_liga", 144)
    pending = result_info.get("partidos_pendientes", len(matches))
    team_count = result_info.get("equipos", len(ranking))
    simulations = simulation_info.get("iteraciones", 10_000)
    data_cut = format_date(last_finished)

    with st.sidebar:
        st.markdown("### Predictor UCL")
        st.caption("Temporada " + str(season))
        st.markdown("---")
        st.markdown("**Corte de resultados**")
        st.write(data_cut)
        st.markdown("**Actualización del archivo**")
        st.write(last_update)
        st.markdown("---")
        st.caption("Esta página muestra archivos ya guardados. No consulta datos en vivo ni necesita la clave de API.")

    st.markdown(
        f"""
        <section class="ucl-hero">
          <div class="ucl-eyebrow">Champions League · Fase de liga · {escape(str(season))}</div>
          <div class="ucl-title">¿Quién llegará entre los ocho primeros?</div>
          <div class="ucl-subtitle">Explora cómo va la tabla y qué puede pasar en los próximos partidos. Las cifras se basan en el historial de la competición y en los resultados guardados hasta la fecha indicada.</div>
          <div class="ucl-pill">Corte de resultados: {escape(data_cut)} &nbsp;·&nbsp; Actualizado: {escape(last_update)}</div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    today_guatemala = pd.Timestamp.now(tz=ZoneInfo("America/Guatemala")).date()
    matches_still_pending = matches[matches["fecha"].dt.date <= today_guatemala]
    if not matches_still_pending.empty:
        st.warning(
            f"Los archivos todavía muestran {len(matches_still_pending)} partidos con fecha de hoy o anterior como pendientes. "
            "Revisa los resultados y actualiza el tablero antes de tomar estas cifras como actuales."
        )

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Clubes", f"{team_count}", help="Equipos incluidos en la fase de liga.")
    kpi2.metric("Partidos jugados", f"{played} de {total_matches}", help="Partidos ya disputados de los 144 de la fase de liga.")
    kpi3.metric("Por jugar", f"{pending}", help="Partidos que el archivo de predicciones marca como pendientes.")
    kpi4.metric("Simulaciones", f"{int(simulations):,}", help="Temporadas posibles sorteadas para estimar la clasificación final.")

    tab_rank, tab_matches, tab_model = st.tabs(["Clasificación", "Partidos", "Cómo funciona"])

    with tab_rank:
        st.markdown('<div class="ucl-section-kicker">Pronóstico de posiciones</div>', unsafe_allow_html=True)
        st.subheader("La pelea por los ocho primeros")
        col_chart, col_leaders = st.columns([1.65, 1])
        with col_chart:
            view_options = {"Top 12": 12, "Top 24": 24, "Todos los clubes": len(ranking)}
            view_label = st.selectbox("Equipos en el gráfico", list(view_options), index=0)
            chart_data = ranking.head(view_options[view_label]).copy()
            colors = [COLORS["mint"] if value >= 40 else COLORS["sage"] if value >= 20 else "#C4CBC2"
                      for value in chart_data["probabilidad_top8_pct"]]
            fig = go.Figure(go.Bar(
                x=chart_data["probabilidad_top8_pct"],
                y=chart_data["equipo"],
                orientation="h",
                marker={"color": colors, "line": {"width": 0}},
                hovertemplate="%{y}<br>Probabilidad top 8: %{x:.2f}%<extra></extra>",
            ))
            fig.update_layout(showlegend=False, xaxis_title="Probabilidad de top 8", yaxis_title="")
            fig.update_xaxes(range=[0, 100], ticksuffix="%", dtick=20)
            fig.update_yaxes(autorange="reversed")
            make_plot_layout(fig, height=max(440, min(850, 34 * len(chart_data))))
            st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
            st.caption("Cada barra muestra en cuántas simulaciones el club acabó entre los ocho primeros.")

        with col_leaders:
            st.markdown("#### Así va el top 8")
            leaders = ranking.head(8).copy()
            leader_rows = "".join(
                "<div class='ucl-leader'>"
                f"<span class='ucl-leader-rank'>{position:02d}</span>"
                f"<span class='ucl-leader-team'>{escape(str(row['equipo']))}</span>"
                f"<span class='ucl-leader-prob'>{percent(row['probabilidad_top8_pct'], 1)}</span>"
                "</div>"
                for position, (_, row) in enumerate(leaders.iterrows(), start=1)
            )
            st.markdown(f"<div class='ucl-leaders'>{leader_rows}</div>", unsafe_allow_html=True)
            st.caption("Probabilidad estimada de acabar entre los ocho primeros.")
            st.markdown("#### Cómo leer la cifra")
            st.markdown(
                "<div class='ucl-explain'>Un 60% quiere decir que el club terminó entre los ocho primeros en unas 6 de cada 10 temporadas simuladas. No es una garantía.</div>",
                unsafe_allow_html=True,
            )
            if "monte_carlo_95pct_margin_pp" in ranking.columns:
                margin = ranking.iloc[0]["monte_carlo_95pct_margin_pp"]
                if pd.notna(margin):
                    st.caption(
                        f"El margen Monte Carlo del primer club es ±{margin:.2f} puntos porcentuales; refleja el tamaño de la simulación, no toda la incertidumbre del modelo."
                    )

        st.markdown("#### Tabla completa")
        table = ranking.copy()
        table["Prob. top 8"] = table["probabilidad_top8_pct"].round(2)
        if "probabilidad_top24_pct" in table.columns:
            table["Prob. top 24"] = pd.to_numeric(table["probabilidad_top24_pct"], errors="coerce").round(2)
        display_columns = [
            column for column in (
                "projected_order", "equipo", "posicion_actual_uefa", "partidos_jugados",
                "puntos_actuales", "Prob. top 8", "Prob. top 24",
            ) if column in table.columns
        ]
        table = table[display_columns].rename(columns={
            "projected_order": "Orden por probabilidad",
            "equipo": "Club",
            "posicion_actual_uefa": "Posición actual",
            "partidos_jugados": "Jugados",
            "puntos_actuales": "Puntos",
        })
        st.dataframe(
            table,
            width="stretch",
            hide_index=True,
            column_config={
                "Prob. top 8": st.column_config.ProgressColumn(
                    "Prob. top 8", min_value=0, max_value=100, format="%.2f%%", color=COLORS["mint"]
                ),
                "Prob. top 24": st.column_config.NumberColumn("Prob. top 24", format="%.2f%%"),
                "Orden por probabilidad": st.column_config.NumberColumn("Orden", format="%d"),
                "Posición actual": st.column_config.NumberColumn("Pos. actual", format="%d"),
                "Jugados": st.column_config.NumberColumn("Jugados", format="%d"),
                "Puntos": st.column_config.NumberColumn("Puntos", format="%d"),
            },
        )
        st.caption("Las probabilidades de top 8 de los 36 clubes suman ocho plazas esperadas; por eso su suma es 800%, no 100%.")

    with tab_matches:
        st.markdown('<div class="ucl-section-kicker">Partido a partido</div>', unsafe_allow_html=True)
        st.subheader("Próximos partidos")
        rounds = sorted(int(value) for value in matches["jornada"].dropna().unique())
        default_round = rounds[0] if rounds else None
        filter_cols = st.columns([1, 1.5, 1])
        if rounds:
            round_labels = ["Todas las jornadas"] + [f"Jornada {value}" for value in rounds]
            round_choice = filter_cols[0].selectbox(
                "Jornada", round_labels, index=1 if default_round is not None else 0
            )
        else:
            round_choice = "Todas las jornadas"
            filter_cols[0].selectbox("Jornada", [round_choice], disabled=True)
        teams = sorted(set(matches["equipo_local"].dropna()) | set(matches["equipo_visitante"].dropna()))
        team_choice = filter_cols[1].selectbox("Equipo", ["Todos los equipos"] + teams)
        sort_choice = filter_cols[2].selectbox("Orden", ["Fecha", "Más probables", "Más parejos"])

        filtered = matches.copy()
        if round_choice != "Todas las jornadas":
            selected_round = int(round_choice.split()[-1])
            filtered = filtered[filtered["jornada"] == selected_round]
        if team_choice != "Todos los equipos":
            filtered = filtered[
                (filtered["equipo_local"] == team_choice) | (filtered["equipo_visitante"] == team_choice)
            ]
        probability_columns = [
            "probabilidad_victoria_local", "probabilidad_empate", "probabilidad_victoria_visitante"
        ]
        if sort_choice == "Más probables":
            filtered = filtered.assign(_max=filtered[probability_columns].max(axis=1)).sort_values(
                "_max", ascending=False
            ).drop(columns="_max")
        elif sort_choice == "Más parejos":
            filtered = filtered.assign(_max=filtered[probability_columns].max(axis=1)).sort_values(
                "_max", ascending=True
            ).drop(columns="_max")
        else:
            filtered = filtered.sort_values(["fecha", "jornada"])
        filtered = filtered.reset_index(drop=True)

        if filtered.empty:
            st.markdown(
                "<div class='ucl-explain'>No hay partidos que coincidan con estos filtros.</div>",
                unsafe_allow_html=True,
            )
        else:
            st.caption(f"Hay {len(filtered)} partidos con estos filtros. Las probabilidades corresponden al corte de datos indicado arriba.")
            show_chart = filtered.copy()
            show_chart["Encuentro"] = show_chart.apply(
                lambda row: f"{row['equipo_local']}  —  {row['equipo_visitante']}", axis=1
            )
            fig = go.Figure()
            for column, label, color in (
                ("probabilidad_victoria_local", "Gana local", COLORS["mint_dark"]),
                ("probabilidad_empate", "Empate", COLORS["gold"]),
                ("probabilidad_victoria_visitante", "Gana visitante", COLORS["rose"]),
            ):
                fig.add_trace(go.Bar(
                    name=label,
                    y=show_chart["Encuentro"],
                    x=show_chart[column],
                    orientation="h",
                    marker_color=color,
                    hovertemplate=f"{label}: %{{x:.1f}}%<extra></extra>",
                ))
            fig.update_layout(barmode="stack", xaxis_title="Probabilidad 1X2", yaxis_title="")
            fig.update_xaxes(range=[0, 100], ticksuffix="%", dtick=20)
            fig.update_yaxes(autorange="reversed")
            make_plot_layout(fig, height=max(390, min(950, 34 * len(show_chart))))
            st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})
            st.caption("Verde: gana el local · dorado: empate · coral: gana el visitante.")

            if len(filtered) > 1:
                st.markdown("#### Mira un partido de cerca")
                selected_index = st.selectbox(
                    "Selecciona un encuentro",
                    options=list(range(len(filtered))),
                    format_func=lambda idx: (
                        f"J{int(filtered.iloc[idx]['jornada'])} · "
                        f"{format_date(filtered.iloc[idx]['fecha'])} · "
                        f"{filtered.iloc[idx]['equipo_local']} vs {filtered.iloc[idx]['equipo_visitante']}"
                    ),
                )
            else:
                selected_index = 0
            selected = filtered.iloc[selected_index]
            st.markdown(
                "#### Probabilidades para este partido\n\n"
                f"**Jornada {int(selected['jornada'])} · {format_date(selected['fecha'])}**  "
                f"\n\n{selected['equipo_local']} vs {selected['equipo_visitante']} · "
                f"Marcador modal **{selected['marcador_mas_probable']}**"
            )
            result_cols = st.columns(3)
            result_cols[0].metric(
                f"Victoria {selected['equipo_local']}", percent(selected["probabilidad_victoria_local"], 1)
            )
            result_cols[1].metric("Empate", percent(selected["probabilidad_empate"], 1))
            result_cols[2].metric(
                f"Victoria {selected['equipo_visitante']}", percent(selected["probabilidad_victoria_visitante"], 1)
            )
            goals_cols = st.columns(2)
            goals_cols[0].metric("Goles esperados · local", f"{selected['goles_esperados_locales']:.2f}")
            goals_cols[1].metric("Goles esperados · visitante", f"{selected['goles_esperados_visitantes']:.2f}")

            display = filtered.copy()
            display["Fecha"] = display["fecha"].dt.strftime("%d/%m/%Y")
            display["Prob. local"] = display["probabilidad_victoria_local"].round(1)
            display["Prob. empate"] = display["probabilidad_empate"].round(1)
            display["Prob. visitante"] = display["probabilidad_victoria_visitante"].round(1)
            display["Goles esp. local"] = display["goles_esperados_locales"].round(2)
            display["Goles esp. visitante"] = display["goles_esperados_visitantes"].round(2)
            display = display[[
                "Fecha", "jornada", "equipo_local", "equipo_visitante",
                "Goles esp. local", "Goles esp. visitante", "marcador_mas_probable",
                "Prob. local", "Prob. empate", "Prob. visitante",
            ]].rename(columns={
                "jornada": "Jornada",
                "equipo_local": "Local",
                "equipo_visitante": "Visitante",
                "marcador_mas_probable": "Marcador modal",
            })
            st.markdown("#### Todos los partidos de la selección")
            st.dataframe(
                display,
                width="stretch",
                hide_index=True,
                column_config={
                    "Prob. local": st.column_config.NumberColumn("Prob. local", format="%.1f%%"),
                    "Prob. empate": st.column_config.NumberColumn("Prob. empate", format="%.1f%%"),
                    "Prob. visitante": st.column_config.NumberColumn("Prob. visitante", format="%.1f%%"),
                    "Jornada": st.column_config.NumberColumn("Jornada", format="%d"),
                },
            )

    with tab_model:
        st.markdown('<div class="ucl-section-kicker">La prueba detrás del pronóstico</div>', unsafe_allow_html=True)
        st.subheader("¿Qué tal le fue cuando lo pusimos a prueba?")
        model_metrics = metrics.get("model", {}).get("metrics", {})
        baseline_metrics = metrics.get("baseline", {}).get("metrics", {})
        model_1x2 = model_metrics.get("result_1x2", {})
        baseline_1x2 = baseline_metrics.get("result_1x2", {})
        model_goals = model_metrics.get("goals", {})

        metric_cols = st.columns(4)
        metric_cols[0].metric(
            "Acierto 1X2", percent(100 * model_1x2.get("accuracy", 0), 1),
            delta=f"{100 * (model_1x2.get('accuracy', 0) - baseline_1x2.get('accuracy', 0)):+.1f} p.p. vs referencia",
            help="Porcentaje de partidos en que acertó si ganaba el local, había empate o ganaba el visitante.",
        )
        metric_cols[1].metric(
            "Log loss", f"{model_1x2.get('log_loss', float('nan')):.3f}",
            delta=f"{model_1x2.get('log_loss', float('nan')) - baseline_1x2.get('log_loss', float('nan')):+.3f} vs referencia",
            delta_color="inverse",
            help="Mide qué tan buenas fueron las probabilidades; más bajo es mejor y penaliza los errores con exceso de confianza.",
        )
        metric_cols[2].metric(
            "Brier score", f"{model_1x2.get('brier_score', float('nan')):.3f}",
            delta=f"{model_1x2.get('brier_score', float('nan')) - baseline_1x2.get('brier_score', float('nan')):+.3f} vs referencia",
            delta_color="inverse",
            help="Otra forma de medir la calidad de las probabilidades; más bajo es mejor.",
        )
        mae_home = model_goals.get("home_mae", float("nan"))
        mae_away = model_goals.get("away_mae", float("nan"))
        metric_cols[3].metric(
            "Error de goles", f"{mae_home:.2f} / {mae_away:.2f}",
            help="Diferencia absoluta media entre los goles esperados y los reales. Orden: local / visitante.",
        )

        evaluation = metrics.get("evaluation_design", {})
        st.caption(
            f"La prueba usó {evaluation.get('train_matches', '—')} partidos de "
            f"{evaluation.get('train_season', '—')} para entrenar y otros "
            f"{evaluation.get('test_matches', '—')} de {evaluation.get('test_season', '—')} para evaluar. "
            "Después se ajustó la versión que genera estos pronósticos con las dos temporadas."
        )
        comparison = pd.DataFrame([
            {"Métrica": "Acierto 1X2 · más alto es mejor", "Modelo": f"{100 * model_1x2.get('accuracy', 0):.1f}%", "Referencia": f"{100 * baseline_1x2.get('accuracy', 0):.1f}%"},
            {"Métrica": "Log loss · más bajo es mejor", "Modelo": f"{model_1x2.get('log_loss', float('nan')):.3f}", "Referencia": f"{baseline_1x2.get('log_loss', float('nan')):.3f}"},
            {"Métrica": "Brier score · más bajo es mejor", "Modelo": f"{model_1x2.get('brier_score', float('nan')):.3f}", "Referencia": f"{baseline_1x2.get('brier_score', float('nan')):.3f}"},
            {"Métrica": "F1 macro · más alto es mejor", "Modelo": f"{model_1x2.get('f1_macro', float('nan')):.3f}", "Referencia": f"{baseline_1x2.get('f1_macro', float('nan')):.3f}"},
            {"Métrica": "MAE goles local · más bajo es mejor", "Modelo": f"{model_goals.get('home_mae', float('nan')):.3f}", "Referencia": f"{baseline_metrics.get('goals', {}).get('home_mae', float('nan')):.3f}"},
            {"Métrica": "MAE goles visitante · más bajo es mejor", "Modelo": f"{model_goals.get('away_mae', float('nan')):.3f}", "Referencia": f"{baseline_metrics.get('goals', {}).get('away_mae', float('nan')):.3f}"},
        ])
        st.dataframe(
            comparison,
            width="stretch",
            hide_index=True,
        )
        st.caption("Log loss y Brier valoran la calidad de las probabilidades. MAE mide cuánto se alejó, en promedio, la predicción de goles del resultado real.")

        chi = model_1x2.get("chi_square_aggregate", {})
        chi_cols = st.columns([1, 2])
        chi_cols[0].metric("Chi-cuadrado (χ²)", f"{chi.get('statistic', float('nan')):.2f}")
        chi_cols[0].metric("p-valor aproximado", f"{chi.get('p_value_approx', float('nan')):.3f}")
        chi_cols[1].markdown(
            "<div class='ucl-explain'>Esta prueba compara cuántas veces se esperaba cada resultado (local, empate o visitante) con lo que ocurrió. El p-valor no dice qué tan probable es que el modelo tenga razón ni cuántos partidos acierta.</div>",
            unsafe_allow_html=True,
        )

        st.markdown("#### De dónde salen las probabilidades")
        st.markdown(
            "Primero estima los goles de cada equipo por separado con una regresión Poisson. Luego combina "
            "esas estimaciones para calcular las opciones de victoria local, empate y victoria visitante. "
            "El cálculo supone que los goles de ambos equipos son independientes."
        )
        st.markdown(
            "Para estimar la tabla final, sorteamos los resultados pendientes **10,000 veces** y contamos "
            "cuántas veces cada club acaba en el top 8 o en el top 24. Los partidos ya jugados se mantienen "
            "como están. En cada simulación se conservan las mismas estimaciones de goles; no se recalculan "
            "la forma ni el Elo después de cada marcador sorteado."
        )
        st.warning(
            "La prueba cubre una sola temporada (144 partidos). El modelo superó por poco a una referencia sencilla, "
            "pero no señaló el empate como resultado más probable en esos partidos. Toma las cifras como estimaciones, no como garantías."
        )

    st.markdown("---")
    footer_left, footer_right = st.columns([2, 1])
    footer_left.caption(
        f"Entrenamiento: {', '.join(model_info.get('temporadas_entrenamiento', []))} · "
        f"{model_info.get('partidos_entrenamiento_final', '—')} partidos históricos · "
        f"Corte: {data_cut}"
    )
    footer_right.markdown(
        "[Código fuente en GitHub](https://github.com/Jager-02/champions-league-predictor-2026-27)"
    )


render_dashboard()
