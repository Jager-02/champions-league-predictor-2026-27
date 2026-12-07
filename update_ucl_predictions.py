"""Actualiza predicciones y probabilidades top 8 de Champions 2026/27.

Por defecto trabaja con los JSON UEFA locales y no accede a internet. Para
refrescar el calendario y la tabla de la temporada vigente, se puede ejecutar
con --refresh; el refresco usa únicamente 2026/27, guarda una copia fechada y
después regenera variables, predicciones y simulación top 8.

Ejemplos desde la carpeta del proyecto:
    python update_ucl_predictions.py
    python update_ucl_predictions.py --refresh
    python update_ucl_predictions.py --simulaciones 2000 --semilla 12345
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

import complete_phase3_features as fase3
import download_uefa_data as downloader
import simulate_ucl_top8 as fase5


# ---------------------------------------------------------------------------
# Rutas de entrada y salida
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
UEFA_RAW = ROOT / "data" / "raw" / "uefa"
SNAPSHOTS = UEFA_RAW / "snapshots"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"

FIXTURES_JSON = UEFA_RAW / "ucl_matches_2026_2027_offset_0.json"
FIXTURES_META = UEFA_RAW / "ucl_matches_2026_2027_offset_0.meta.json"
STANDINGS_JSON = UEFA_RAW / "ucl_standings_2026_2027.json"
STANDINGS_META = UEFA_RAW / "ucl_standings_2026_2027.meta.json"
HISTORICAL_FEATURES = PROCESSED / "ucl_features_prepartido_2024_2026.csv"
MODEL_FILE = MODELS / "ucl_poisson_modelo_2024_2026.joblib"

MATCH_OUTPUT = OUTPUTS / "predicciones_partidos.csv"
TOP8_OUTPUT = OUTPUTS / "probabilidad_top8.csv"
METADATA_OUTPUT = OUTPUTS / "actualizacion_ucl_metadata.json"

SEASON_YEAR = 2027  # UEFA identifica 2026/27 por el año de cierre: 2027.
DEFAULT_SIMULATIONS = 10_000
DEFAULT_SEED = 20261207


def exigir(condition: bool, message: str) -> None:
    """Detiene el flujo si un dato esencial falta o no pasa validación."""
    if not condition:
        raise ValueError(message)


def leer_json(path: Path):
    """Carga un JSON local sin modificar su contenido."""
    exigir(path.exists(), f"No se encontró el archivo requerido: {path}.")
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def guardar_json(path: Path, content) -> None:
    """Escribe metadatos legibles en UTF-8."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(content, file, ensure_ascii=False, indent=2)
        file.write("\n")


def refrescar_datos_2026_2027() -> dict:
    """Descarga solo fixtures y standings 2026/27 y guarda snapshots fechados."""
    descargados = []
    offset = 0
    while True:
        page, _ = downloader.descargar_pagina(
            offset=offset,
            anio_final=SEASON_YEAR,
            refrescar=True,
        )
        descargados.extend(page)
        if len(page) < downloader.LIMITE_PAGINA:
            break
        offset += downloader.LIMITE_PAGINA

    standings, _ = downloader.descargar_clasificacion(
        anio_final=SEASON_YEAR,
        refrescar=True,
    )
    exigir(isinstance(descargados, list) and descargados,
           "La descarga UEFA no devolvió fixtures.")
    exigir(isinstance(standings, list) and len(standings) == 1,
           "La descarga UEFA no devolvió una tabla con el formato esperado.")

    # Preserva cada corte descargado para comparar resultados de distintas fechas.
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    copied = []
    for source in (FIXTURES_JSON, FIXTURES_META, STANDINGS_JSON, STANDINGS_META):
        exigir(source.exists(), f"Falta la respuesta o metadato descargado: {source}.")
        target = SNAPSHOTS / f"{timestamp}_{source.name}"
        shutil.copy2(source, target)
        copied.append(str(target.relative_to(ROOT)))

    return {
        "downloaded_fixture_records": len(descargados),
        "season_year_requested": SEASON_YEAR,
        "snapshots": copied,
    }


def ejecutar_actualizacion(simulaciones: int, semilla: int, refrescar: bool) -> dict:
    """Reconstruye el estado actual, pronostica fixtures y exporta dos CSV."""
    exigir(simulaciones > 0, "El número de simulaciones debe ser mayor a cero.")
    refresh_info = None
    if refrescar:
        refresh_info = refrescar_datos_2026_2027()
    else:
        # Sin --refresh no hay consultas de red; se leen los JSON locales.
        exigir(FIXTURES_JSON.exists() and STANDINGS_JSON.exists(),
               "Faltan datos locales. Ejecuta con --refresh para descargarlos.")

    # Recalcula forma, Elo y features prepartido desde el historial finalizado,
    # de modo que resultados nuevos entren una sola vez y no se mezclen con
    # partidos pendientes.
    fase3.main()

    raw_matches, fixtures, lookup = fase5.construir_mapa_y_fixtures()
    official = fase5.leer_tabla_oficial(lookup)
    team_ids = sorted(
        {game["home_team_id"] for game in fixtures}
        | {game["away_team_id"] for game in fixtures}
    )
    current_table, opponents = fase5.construir_tabla_real(
        team_ids, fixtures, official
    )
    future = fase5.validar_features_futuras(fixtures, team_ids)

    exigir(MODEL_FILE.exists(), f"No se encontró el modelo entrenado: {MODEL_FILE}.")
    model_bundle = joblib.load(MODEL_FILE)
    predictions, lambda_home, lambda_away = fase5.predecir_partidos(
        future, model_bundle
    )
    top8, _ = fase5.simular_temporadas(
        team_ids=team_ids,
        current_table=current_table,
        opponents=opponents,
        future=future,
        lambda_home=lambda_home,
        lambda_away=lambda_away,
        n_simulations=simulaciones,
        seed=semilla,
    )

    now_utc = datetime.now(timezone.utc).isoformat()
    latest_finished_date = max(
        game["date"] for game in fixtures if game["status"] == "FINISHED"
    )
    fixture_meta = leer_json(FIXTURES_META)
    standings_meta = leer_json(STANDINGS_META)
    historical = pd.read_csv(HISTORICAL_FEATURES, encoding="utf-8-sig")
    training_matches = len(historical)
    training_seasons = model_bundle.get("training_seasons", [])
    exigir(training_matches == 288,
           f"El histórico para el modelo tiene {training_matches} filas, no 288.")

    # Se guardan los campos pedidos por el plan, más IDs, fecha de corte y
    # métricas auxiliares para que cada fila sea trazable.
    match_export = predictions.rename(
        columns={
            "date": "fecha",
            "matchday": "jornada",
            "home_team_id": "equipo_local_id",
            "home_team": "equipo_local",
            "away_team_id": "equipo_visitante_id",
            "away_team": "equipo_visitante",
            "expected_home_goals": "goles_esperados_locales",
            "expected_away_goals": "goles_esperados_visitantes",
            "prob_home_win": "probabilidad_victoria_local",
            "prob_draw": "probabilidad_empate",
            "prob_away_win": "probabilidad_victoria_visitante",
            "most_likely_score": "marcador_mas_probable",
        }
    ).copy()
    match_export.insert(0, "temporada", "2026/27")
    match_export["fecha_corte_resultados"] = latest_finished_date
    match_export["fecha_actualizacion_utc"] = now_utc

    top8_export = top8.rename(
        columns={
            "team_id": "equipo_id",
            "team": "equipo",
            "current_rank_uefa": "posicion_actual_uefa",
            "played": "partidos_jugados",
            "current_points": "puntos_actuales",
            "current_goal_difference": "diferencia_goles_actual",
            "current_goals_for": "goles_favor_actuales",
            "probability_top8": "probabilidad_top8",
            "probability_top8_pct": "probabilidad_top8_pct",
            "probability_top24": "probabilidad_top24",
            "probability_top24_pct": "probabilidad_top24_pct",
            "mean_final_points": "puntos_finales_esperados",
            "mean_final_rank": "posicion_final_media",
            "median_final_rank": "posicion_final_mediana",
            "rank_p10": "posicion_percentil_10",
            "rank_p90": "posicion_percentil_90",
        }
    ).copy()
    top8_export.insert(0, "temporada", "2026/27")
    top8_export["fecha_corte_resultados"] = latest_finished_date
    top8_export["fecha_actualizacion_utc"] = now_utc

    # Verificaciones finales antes de reemplazar las salidas de la actualización.
    exigir(len(match_export) == sum(g["status"] == "UPCOMING" for g in fixtures),
           "La exportación no incluye todos y solo los partidos pendientes.")
    exigir(len(top8_export) == 36 and top8_export["equipo_id"].is_unique,
           "La exportación top 8 debe contener 36 equipos sin duplicados.")
    prob_sum = float(top8_export["probabilidad_top8"].sum())
    exigir(abs(prob_sum - 8.0) < 1e-9,
           f"La suma de probabilidades top 8 debe ser 8; se obtuvo {prob_sum}.")
    probability_columns = [
        "probabilidad_victoria_local",
        "probabilidad_empate",
        "probabilidad_victoria_visitante",
    ]
    exigir(
        ((match_export[probability_columns].sum(axis=1) - 1).abs() < 1e-9).all(),
        "Hay partidos cuyas probabilidades 1X2 no suman 100%.",
    )

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    match_export.to_csv(MATCH_OUTPUT, index=False, encoding="utf-8-sig")
    top8_export.to_csv(TOP8_OUTPUT, index=False, encoding="utf-8-sig")

    finished_count = sum(g["status"] == "FINISHED" for g in fixtures)
    pending_count = sum(g["status"] == "UPCOMING" for g in fixtures)
    report = {
        "temporada": "2026/27",
        "actualizado_utc": now_utc,
        "fecha_ultimo_partido_finalizado": latest_finished_date,
        "fuente_datos": "Feed y tabla local UEFA; refresco de red opcional con --refresh.",
        "modo_datos": "refresh_uefa_2026_2027" if refrescar else "cache_local",
        "resultados": {
            "partidos_fase_liga": len(fixtures),
            "partidos_finalizados": finished_count,
            "partidos_pendientes": pending_count,
            "equipos": len(team_ids),
            "orden_actual_coincide_con_uefa": True,
        },
        "modelo": {
            "archivo": str(MODEL_FILE.relative_to(ROOT)),
            "temporadas_entrenamiento": training_seasons,
            "partidos_entrenamiento_final": training_matches,
        },
        "simulacion": {
            "iteraciones": simulaciones,
            "semilla": semilla,
            "suma_probabilidad_top8": prob_sum,
        },
        "fuentes_locales": {
            "fixtures_descargados_utc": fixture_meta.get("descargado_utc"),
            "tabla_descargada_utc": standings_meta.get("descargado_utc"),
            "features_futuras": str(
                (PROCESSED / "ucl_features_prepartido_2026_2027_pendientes.csv").relative_to(ROOT)
            ),
        },
        "refresco": refresh_info,
        "salidas": {
            "predicciones_partidos": str(MATCH_OUTPUT.relative_to(ROOT)),
            "probabilidad_top8": str(TOP8_OUTPUT.relative_to(ROOT)),
        },
        "limitaciones": [
            "La simulación mantiene fijas las medias de goles de cada fixture durante la corrida; no actualiza Elo ni forma según marcadores simulados.",
            "Los goles local y visitante siguen distribuciones Poisson independientes.",
            "La fecha de corte y las temporadas de entrenamiento se incluyen para poder interpretar cada exportación.",
        ],
    }
    guardar_json(METADATA_OUTPUT, report)
    return report


def actualizar_jornada(
    descargar: bool = False,
    simulaciones: int = DEFAULT_SIMULATIONS,
    semilla: int = DEFAULT_SEED,
) -> dict:
    """Entrada reutilizable: usa caché local o refresca la única temporada vigente."""
    return ejecutar_actualizacion(
        simulaciones=simulaciones,
        semilla=semilla,
        refrescar=descargar,
    )


def main() -> None:
    """Expone actualización local como opción por defecto y refresco explícito."""
    parser = argparse.ArgumentParser(
        description="Actualiza CSV de partidos y probabilidad top 8 2026/27."
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Descarga fixtures y standings UEFA solo de 2026/27; guarda snapshot fechado.",
    )
    parser.add_argument(
        "--simulaciones",
        type=int,
        default=DEFAULT_SIMULATIONS,
        help=f"Iteraciones Monte Carlo (predeterminado: {DEFAULT_SIMULATIONS}).",
    )
    parser.add_argument(
        "--semilla",
        type=int,
        default=DEFAULT_SEED,
        help=f"Semilla reproducible (predeterminado: {DEFAULT_SEED}).",
    )
    args = parser.parse_args()

    report = actualizar_jornada(
        simulaciones=args.simulaciones,
        semilla=args.semilla,
        descargar=args.refresh,
    )
    print(f"Modo: {report['modo_datos']}")
    print(
        "Datos: "
        f"{report['resultados']['partidos_finalizados']} finalizados, "
        f"{report['resultados']['partidos_pendientes']} pendientes, "
        f"{report['resultados']['equipos']} equipos."
    )
    print(f"Corte: {report['fecha_ultimo_partido_finalizado']}")
    print(
        f"Entrenamiento: {report['modelo']['partidos_entrenamiento_final']} partidos "
        f"({', '.join(report['modelo']['temporadas_entrenamiento'])})."
    )
    print(
        f"Simulaciones: {report['simulacion']['iteraciones']:,}; "
        f"semilla: {report['simulacion']['semilla']}; "
        f"suma top 8: {report['simulacion']['suma_probabilidad_top8']:.1f}."
    )
    print(f"Predicciones: {MATCH_OUTPUT}")
    print(f"Top 8: {TOP8_OUTPUT}")
    print(f"Metadatos: {METADATA_OUTPUT}")
    print("\nOcho equipos con mayor probabilidad de top 8:")
    cols = ["equipo", "puntos_actuales", "probabilidad_top8_pct"]
    print(
        pd.read_csv(TOP8_OUTPUT, encoding="utf-8-sig")[cols]
        .head(8)
        .to_string(index=False, formatters={
            "probabilidad_top8_pct": "{:.1f}%".format,
        })
    )


if __name__ == "__main__":
    main()
