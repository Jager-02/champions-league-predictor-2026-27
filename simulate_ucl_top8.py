"""Simula 10,000 finales de la fase de liga 2026/27 y estima el top 8.

El script utiliza el modelo Poisson entrenado en la fase 4, las variables
prepartido de los 54 fixtures pendientes y los 90 resultados oficiales ya
jugados. Cada simulación conserva el historial real y sortea los goles de los
partidos pendientes con dos distribuciones Poisson independientes.

Los desempates 1 a 8 se recalculan con cada tabla simulada. El valor disciplinario
se mantiene en el nivel oficial de la fecha de corte porque no existe un modelo
de tarjetas; el coeficiente UEFA de clubes se considera fijo. Estos supuestos
quedan anotados en el JSON de salida.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import complete_phase3_features as phase3
import train_ucl_poisson_model as entrenamiento


# ---------------------------------------------------------------------------
# Rutas y configuración reproducible
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
RAW_UEFA = ROOT / "data" / "raw" / "uefa"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"

FIXTURES_JSON = RAW_UEFA / "ucl_matches_2026_2027_offset_0.json"
FIXTURES_META = RAW_UEFA / "ucl_matches_2026_2027_offset_0.meta.json"
STANDINGS_JSON = RAW_UEFA / "ucl_standings_2026_2027.json"
STANDINGS_META = RAW_UEFA / "ucl_standings_2026_2027.meta.json"
FUTURE_FEATURES_CSV = (
    PROCESSED / "ucl_features_prepartido_2026_2027_pendientes.csv"
)
MODEL_FILE = MODELS / "ucl_poisson_modelo_2024_2026.joblib"

PREDICTIONS_CSV = OUTPUTS / "predicciones_partidos_2026_2027.csv"
TOP8_CSV = OUTPUTS / "probabilidad_top8_2026_2027.csv"
REPORT_JSON = OUTPUTS / "resumen_simulacion_top8_2026_2027.json"

N_SIMULATIONS = 10_000
RANDOM_SEED = 20261207
CURRENT_SEASON = "2026/27"


def exigir(condition: bool, message: str) -> None:
    """Falla temprano si un supuesto importante de los datos no se cumple."""
    if not condition:
        raise ValueError(message)


def leer_json(path: Path):
    """Lee un JSON UTF-8 local y mantiene los datos originales intactos."""
    exigir(path.exists(), f"No se encontró el archivo requerido: {path}.")
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def construir_mapa_y_fixtures():
    """Normaliza nombres UEFA y usa el mapa interno que se preparó en fase 3."""
    raw_matches = leer_json(FIXTURES_JSON)
    league_matches = [
        item
        for item in raw_matches
        if item.get("round", {}).get("secondaryType") == "GROUP_PHASE"
    ]
    exigir(league_matches, "El feed UEFA no contiene partidos de fase de liga.")

    # La función de fase 3 aplica las equivalencias documentadas y conserva IDs
    # internos estables tanto para equipos históricos como para los nuevos.
    source_names = {
        item[side]["translations"]["displayName"]["EN"]
        for item in league_matches
        for side in ("homeTeam", "awayTeam")
    }
    _, lookup = phase3.cargar_y_extender_mapa(source_names)
    fixtures = phase3.leer_fixtures_2026_2027(lookup)

    status_counts = pd.Series([item["status"] for item in fixtures]).value_counts()
    exigir(len(fixtures) == 144, f"Se esperaban 144 partidos; hay {len(fixtures)}.")
    exigir(status_counts.to_dict() == {"FINISHED": 90, "UPCOMING": 54},
           f"Estados inesperados en fixtures: {status_counts.to_dict()}.")
    exigir(len({item["match_key"] for item in fixtures}) == 144,
           "Hay match_key duplicadas en el calendario UEFA.")

    por_jornada = pd.Series(
        [item["matchday"] for item in fixtures]
    ).value_counts().to_dict()
    exigir(por_jornada == {jornada: 18 for jornada in range(1, 9)},
           f"Cada jornada debe tener 18 partidos; se encontró {por_jornada}.")

    return raw_matches, fixtures, lookup


def leer_tabla_oficial(lookup):
    """Lee standings UEFA para validar la tabla y completar desempates 9 y 10."""
    raw = leer_json(STANDINGS_JSON)
    exigir(len(raw) == 1, "Se esperaba una tabla UEFA para la fase de liga.")
    entries = raw[0].get("items", [])
    exigir(len(entries) == 36, f"Se esperaban 36 equipos en UEFA; hay {len(entries)}.")

    official = {}
    for row in entries:
        source_name = row["team"]["translations"]["displayName"]["EN"]
        name_key = phase3.normalizar_nombre(source_name)
        exigir(name_key in lookup, f"No se pudo mapear el equipo UEFA {source_name!r}.")
        team_id = lookup[name_key]["team_id"]
        exigir(team_id not in official, f"Equipo repetido en standings: {team_id}.")
        official[team_id] = {
            "rank": int(row["rank"]),
            "team_name": lookup[name_key]["canonical_team"],
            "played": int(row["played"]),
            "points": int(row["points"]),
            "wins": int(row["won"]),
            "draws": int(row["drawn"]),
            "losses": int(row["lost"]),
            "goals_for": int(row["goalsFor"]),
            "goals_against": int(row["goalsAgainst"]),
            "goal_difference": int(row["goalDifference"]),
            "away_goals": int(row["goalsForAway"]),
            "away_wins": int(row["wonAway"]),
            "opponentsPoints": int(row["opponentsPoints"]),
            "opponentsGoalDifference": int(row["opponentsGoalDifference"]),
            "opponentsGoalScored": int(row["opponentsGoalScored"]),
            # UEFA publica estos valores en standings. El disciplinario está
            # observado solo hasta la fecha de corte; no se simulan tarjetas.
            "discipline_points_as_of_cutoff": float(
                row["groupFairPlayCoefficient"]
            ),
            "club_coefficient": float(row["rankingCoefficient"]),
            "team_code": str(row["team"].get("teamCode", source_name)),
            "source_name": source_name,
        }

    return official


def construir_tabla_real(team_ids, fixtures, official):
    """Calcula la tabla desde marcadores y la contrasta con la tabla de UEFA."""
    stats = {
        team_id: {
            "played": 0,
            "points": 0,
            "wins": 0,
            "draws": 0,
            "losses": 0,
            "goals_for": 0,
            "goals_against": 0,
            "away_goals": 0,
            "away_wins": 0,
        }
        for team_id in team_ids
    }
    opponents = {team_id: set() for team_id in team_ids}
    played_opponents = {team_id: set() for team_id in team_ids}

    for game in fixtures:
        home_id = game["home_team_id"]
        away_id = game["away_team_id"]
        opponents[home_id].add(away_id)
        opponents[away_id].add(home_id)

        if game["status"] != "FINISHED":
            continue

        # La tabla parcial de UEFA muestra las estadísticas de los rivales ya
        # enfrentados. Para la clasificación final simulada se usarán los ocho.
        played_opponents[home_id].add(away_id)
        played_opponents[away_id].add(home_id)

        home_goals = int(game["home_goals"])
        away_goals = int(game["away_goals"])
        home = stats[home_id]
        away = stats[away_id]
        home["played"] += 1
        away["played"] += 1
        home["goals_for"] += home_goals
        home["goals_against"] += away_goals
        away["goals_for"] += away_goals
        away["goals_against"] += home_goals
        away["away_goals"] += away_goals

        if home_goals > away_goals:
            home["points"] += 3
            home["wins"] += 1
            away["losses"] += 1
        elif home_goals == away_goals:
            home["points"] += 1
            away["points"] += 1
            home["draws"] += 1
            away["draws"] += 1
        else:
            away["points"] += 3
            away["wins"] += 1
            away["away_wins"] += 1
            home["losses"] += 1

    exigir(len(official) == len(team_ids),
           "Los 36 IDs de fixtures no coinciden con los 36 de standings UEFA.")
    exigir(all(len(opponents[t]) == 8 for t in team_ids),
           "Cada equipo debe tener ocho rivales distintos en la fase de liga.")

    # Recalcula la suma colectiva de puntos y goles de los ocho rivales actuales.
    # Esta comprobación detecta IDs o partidos omitidos antes de simular.
    for team_id in team_ids:
        actual = stats[team_id]
        uefa = official[team_id]
        actual["goal_difference"] = actual["goals_for"] - actual["goals_against"]
        actual["opponents_points"] = sum(
            stats[opp]["points"] for opp in played_opponents[team_id]
        )
        actual["opponents_goal_difference"] = sum(
            stats[opp]["goals_for"] - stats[opp]["goals_against"]
            for opp in played_opponents[team_id]
        )
        actual["opponents_goals_for"] = sum(
            stats[opp]["goals_for"] for opp in played_opponents[team_id]
        )

        fields = {
            "played": "played",
            "points": "points",
            "wins": "wins",
            "draws": "draws",
            "losses": "losses",
            "goals_for": "goals_for",
            "goals_against": "goals_against",
            "goal_difference": "goal_difference",
            "away_goals": "away_goals",
            "away_wins": "away_wins",
            "opponents_points": "opponentsPoints",
            "opponents_goal_difference": "opponentsGoalDifference",
            "opponents_goals_for": "opponentsGoalScored",
        }
        for local_field, official_field in fields.items():
            exigir(
                int(actual[local_field]) == int(uefa[official_field]),
                f"La tabla derivada no coincide con UEFA para {team_id}: "
                f"{local_field}={actual[local_field]}, "
                f"{official_field}={uefa[official_field]}.",
            )

        exigir(actual["played"] == 5,
               f"{team_id} tiene {actual['played']} partidos; se esperaban cinco.")
        actual["official_rank"] = uefa["rank"]
        actual["team_name"] = uefa["team_name"]
        actual["discipline_points_as_of_cutoff"] = uefa[
            "discipline_points_as_of_cutoff"
        ]
        actual["club_coefficient"] = uefa["club_coefficient"]
        actual["team_code"] = uefa["team_code"]

    return stats, opponents


def clave_desempate(stats, opponent_stats):
    """Devuelve criterios UEFA en orden, con valores descendentes salvo disciplina."""
    return (
        -stats["points"],
        -stats["goal_difference"],
        -stats["goals_for"],
        -stats["away_goals"],
        -stats["wins"],
        -stats["away_wins"],
        -opponent_stats["points"],
        -opponent_stats["goal_difference"],
        -opponent_stats["goals_for"],
        stats["discipline_points_as_of_cutoff"],
        -stats["club_coefficient"],
        stats["team_code"].casefold(),
    )


def validar_features_futuras(fixtures, team_ids):
    """Asegura que hay una fila de features para cada uno de los 54 pendientes."""
    exigir(FUTURE_FEATURES_CSV.exists(),
           f"No se encontró el CSV de features: {FUTURE_FEATURES_CSV}.")
    future = pd.read_csv(
        FUTURE_FEATURES_CSV,
        encoding="utf-8-sig",
        dtype={
            "season": "string",
            "fixture_id": "string",
            "match_key": "string",
            "home_team_id": "string",
            "away_team_id": "string",
            "status": "string",
        },
    )
    pending = {game["match_key"]: game for game in fixtures if game["status"] == "UPCOMING"}
    exigir(len(future) == 54, f"Se esperaban 54 filas futuras; hay {len(future)}.")
    exigir(future["match_key"].is_unique, "Las features tienen match_key duplicadas.")
    exigir(set(future["match_key"].astype(str)) == set(pending),
           "Los fixtures UPCOMING y las 54 filas de features no coinciden.")
    exigir(future["status"].eq("UPCOMING").all(),
           "El archivo de features contiene partidos que no están pendientes.")
    exigir(future["home_goals"].isna().all() and future["away_goals"].isna().all(),
           "El archivo de futuros contiene marcadores; se detiene para evitar fuga.")

    for row in future.to_dict(orient="records"):
        fixture = pending[str(row["match_key"])]
        for side in ("home", "away"):
            exigir(str(row[f"{side}_team_id"]) == fixture[f"{side}_team_id"],
                   f"ID de equipo no coincide en {row['match_key']} ({side}).")
            exigir(str(row[f"{side}_team"]) == fixture[f"{side}_team"],
                   f"Nombre de equipo no coincide en {row['match_key']} ({side}).")
    exigir(set(future["home_team_id"].astype(str)) | set(future["away_team_id"].astype(str))
           == set(team_ids), "Las features pendientes no cubren los 36 equipos.")

    pendientes_por_equipo = defaultdict(int)
    for game in pending.values():
        pendientes_por_equipo[game["home_team_id"]] += 1
        pendientes_por_equipo[game["away_team_id"]] += 1
    exigir(all(pendientes_por_equipo[team_id] == 3 for team_id in team_ids),
           "Cada equipo debe tener tres fixtures pendientes.")

    future["date"] = pd.to_datetime(future["date"], errors="raise")
    future["matchday"] = pd.to_numeric(future["matchday"], errors="raise").astype(int)
    future = future.sort_values(["date", "matchday", "match_key"]).reset_index(drop=True)
    return future


def predecir_partidos(future, model_bundle):
    """Obtiene goles esperados y probabilidades 1X2 con el modelo de fase 4."""
    feature_columns = list(model_bundle["feature_columns"])
    exigir(feature_columns == entrenamiento.FEATURE_COLUMNS,
           "Las features del modelo no coinciden con las definidas en fase 4.")
    missing = set(feature_columns).difference(future.columns)
    exigir(not missing, f"Faltan variables para el modelo: {sorted(missing)}.")

    x = future[feature_columns].apply(pd.to_numeric, errors="raise")
    exigir(np.isfinite(x.to_numpy(dtype=float)).all(),
           "Hay variables no finitas en los fixtures futuros.")
    lambda_home = np.asarray(model_bundle["home_goals_model"].predict(x), dtype=float)
    lambda_away = np.asarray(model_bundle["away_goals_model"].predict(x), dtype=float)
    exigir(np.isfinite(lambda_home).all() and np.isfinite(lambda_away).all(),
           "El modelo devolvió goles esperados no finitos.")
    exigir((lambda_home > 0).all() and (lambda_away > 0).all(),
           "El modelo devolvió una media Poisson no positiva.")

    probabilities, modal_scores = entrenamiento.calcular_predicciones(
        lambda_home, lambda_away
    )
    predictions = future[
        [
            "match_key",
            "date",
            "matchday",
            "home_team_id",
            "home_team",
            "away_team_id",
            "away_team",
        ]
    ].copy()
    predictions["expected_home_goals"] = lambda_home
    predictions["expected_away_goals"] = lambda_away
    predictions["prob_home_win"] = probabilities[:, 0]
    predictions["prob_draw"] = probabilities[:, 1]
    predictions["prob_away_win"] = probabilities[:, 2]
    predictions["most_likely_score"] = modal_scores
    predictions["model_training_seasons"] = ", ".join(
        model_bundle.get("training_seasons", [])
    )
    predictions["feature_cutoff"] = future["feature_as_of_date"].astype(str)

    probability_sum = predictions[
        ["prob_home_win", "prob_draw", "prob_away_win"]
    ].sum(axis=1)
    exigir(np.allclose(probability_sum, 1.0, atol=1e-9),
           "Las probabilidades 1X2 no suman 1.")
    return predictions, lambda_home, lambda_away


def simular_temporadas(
    team_ids,
    current_table,
    opponents,
    future,
    lambda_home,
    lambda_away,
    n_simulations,
    seed,
):
    """Muestrea marcadores, calcula tablas finales y estima frecuencia top 8."""
    team_ids = list(team_ids)
    team_index = {team_id: idx for idx, team_id in enumerate(team_ids)}
    rng = np.random.default_rng(seed)
    n_teams = len(team_ids)
    n_matches = len(future)

    # Genera cada marcador como dos Poisson independientes, condicionadas a las
    # medias del modelo. La semilla fija hace que la corrida sea reproducible.
    simulated_home = rng.poisson(lambda_home, size=(n_simulations, n_matches))
    simulated_away = rng.poisson(lambda_away, size=(n_simulations, n_matches))

    base_fields = [
        "points",
        "goals_for",
        "goals_against",
        "wins",
        "away_goals",
        "away_wins",
    ]
    final = {
        field: np.tile(
            np.array([current_table[team_id][field] for team_id in team_ids], dtype=np.int64),
            (n_simulations, 1),
        )
        for field in base_fields
    }

    for match_no, row in enumerate(future.to_dict(orient="records")):
        home_idx = team_index[str(row["home_team_id"])]
        away_idx = team_index[str(row["away_team_id"])]
        hg = simulated_home[:, match_no]
        ag = simulated_away[:, match_no]
        home_win = hg > ag
        draw = hg == ag
        away_win = hg < ag

        final["goals_for"][:, home_idx] += hg
        final["goals_against"][:, home_idx] += ag
        final["goals_for"][:, away_idx] += ag
        final["goals_against"][:, away_idx] += hg
        final["away_goals"][:, away_idx] += ag
        final["wins"][:, home_idx] += home_win
        final["wins"][:, away_idx] += away_win
        final["away_wins"][:, away_idx] += away_win
        final["points"][:, home_idx] += 3 * home_win + draw
        final["points"][:, away_idx] += 3 * away_win + draw

    goal_difference = final["goals_for"] - final["goals_against"]

    # Los criterios de rendimiento colectivo de rivales (6 a 8 del artículo 18)
    # se calculan en cada temporada simulada con los puntos y goles finales.
    opponent_points = np.zeros((n_simulations, n_teams), dtype=np.int64)
    opponent_goal_difference = np.zeros_like(opponent_points)
    opponent_goals_for = np.zeros_like(opponent_points)
    for team_id, idx in team_index.items():
        other_indices = [team_index[opp] for opp in opponents[team_id]]
        opponent_points[:, idx] = final["points"][:, other_indices].sum(axis=1)
        opponent_goal_difference[:, idx] = goal_difference[:, other_indices].sum(axis=1)
        opponent_goals_for[:, idx] = final["goals_for"][:, other_indices].sum(axis=1)

    rank_counts = np.zeros((n_teams, n_teams), dtype=np.int32)
    ranks = np.arange(1, n_teams + 1, dtype=np.int64)
    for sim_no in range(n_simulations):
        # El orden implementa puntos y criterios UEFA del 1 al 10. Si todos
        # siguen igualados, el código UEFA alfabético da un orden estable.
        def sort_key(idx):
            team_id = team_ids[idx]
            current = current_table[team_id]
            return (
                -int(final["points"][sim_no, idx]),
                -int(goal_difference[sim_no, idx]),
                -int(final["goals_for"][sim_no, idx]),
                -int(final["away_goals"][sim_no, idx]),
                -int(final["wins"][sim_no, idx]),
                -int(final["away_wins"][sim_no, idx]),
                -int(opponent_points[sim_no, idx]),
                -int(opponent_goal_difference[sim_no, idx]),
                -int(opponent_goals_for[sim_no, idx]),
                float(current["discipline_points_as_of_cutoff"]),
                -float(current["club_coefficient"]),
                str(current["team_code"]).casefold(),
            )

        order = sorted(range(n_teams), key=sort_key)
        rank_counts[np.asarray(order), ranks - 1] += 1

    # Si las salidas son válidas, cada temporada asigna exactamente ocho plazas.
    top8_counts = rank_counts[:, :8].sum(axis=1)
    top24_counts = rank_counts[:, :24].sum(axis=1)
    exigir(int(top8_counts.sum()) == n_simulations * 8,
           "La simulación no asignó exactamente ocho plazas top 8 por temporada.")
    exigir(int(top24_counts.sum()) == n_simulations * 24,
           "La simulación no asignó exactamente 24 plazas top 24 por temporada.")

    summary_rows = []
    for idx, team_id in enumerate(team_ids):
        distribution = rank_counts[idx]
        cumulative = np.cumsum(distribution)

        def rank_quantile(q):
            return int(np.searchsorted(cumulative, q * n_simulations, side="left") + 1)

        p_top8 = top8_counts[idx] / n_simulations
        standard_error = np.sqrt(p_top8 * (1.0 - p_top8) / n_simulations)
        current = current_table[team_id]
        summary_rows.append(
            {
                "team_id": team_id,
                "team": current["team_name"],
                "current_rank_uefa": current["official_rank"],
                "played": current["played"],
                "current_points": current["points"],
                "current_goal_difference": current["goal_difference"],
                "current_goals_for": current["goals_for"],
                "probability_top8": p_top8,
                "probability_top24": top24_counts[idx] / n_simulations,
                "monte_carlo_95pct_margin": min(1.0, 1.96 * standard_error),
                "mean_final_points": float(final["points"][:, idx].mean()),
                "mean_final_goal_difference": float(goal_difference[:, idx].mean()),
                "mean_final_rank": float(
                    (distribution * ranks).sum() / n_simulations
                ),
                "median_final_rank": rank_quantile(0.50),
                "rank_p10": rank_quantile(0.10),
                "rank_p90": rank_quantile(0.90),
            }
        )

    summary = pd.DataFrame(summary_rows).sort_values(
        ["probability_top8", "current_points", "current_goal_difference"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    summary.insert(0, "projected_order", np.arange(1, len(summary) + 1))
    summary["probability_top8_pct"] = 100 * summary["probability_top8"]
    summary["probability_top24_pct"] = 100 * summary["probability_top24"]
    summary["monte_carlo_95pct_margin_pp"] = (
        100 * summary["monte_carlo_95pct_margin"]
    )
    return summary, rank_counts


def guardar_salidas(predictions, summary, rank_counts, current_table, fixtures, official):
    """Exporta pronósticos, probabilidades top 8 y metadatos auditables."""
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(PREDICTIONS_CSV, index=False, encoding="utf-8-sig")
    summary.to_csv(TOP8_CSV, index=False, encoding="utf-8-sig")

    fixture_meta = leer_json(FIXTURES_META)
    standings_meta = leer_json(STANDINGS_META)
    latest_finished = max(
        game["date"] for game in fixtures if game["status"] == "FINISHED"
    )
    current_order = sorted(
        current_table,
        key=lambda team_id: current_table[team_id]["official_rank"],
    )
    current_rank_rebuilt = sorted(
        current_table,
        key=lambda team_id: clave_desempate(
            current_table[team_id],
            {
                "points": current_table[team_id]["opponents_points"],
                "goal_difference": current_table[team_id]["opponents_goal_difference"],
                "goals_for": current_table[team_id]["opponents_goals_for"],
            },
        ),
    )
    current_rank_matches = current_order == current_rank_rebuilt

    report = {
        "season": CURRENT_SEASON,
        "as_of_date_last_finished_match": latest_finished,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "simulation": {
            "iterations": N_SIMULATIONS,
            "random_seed": RANDOM_SEED,
            "draw_model": "Independent Poisson for home and away goals",
            "expected_goals": "Fixed per fixture from the saved phase 4 model and current pre-match features",
        },
        "data_quality": {
            "league_phase_matches": len(fixtures),
            "finished_matches": sum(g["status"] == "FINISHED" for g in fixtures),
            "pending_matches": sum(g["status"] == "UPCOMING" for g in fixtures),
            "teams": len(current_table),
            "played_per_team_at_cutoff": sorted(
                {int(row["played"]) for row in current_table.values()}
            ),
            "pending_per_team": 3,
            "round_match_counts": {
                str(day): sum(int(game["matchday"]) == day for game in fixtures)
                for day in range(1, 9)
            },
            "current_table_matches_official_uefa_order": current_rank_matches,
            "future_features_match_upcoming_fixtures": len(predictions) == 54,
            "sum_top8_probabilities": float(summary["probability_top8"].sum()),
        },
        "sources": {
            "fixtures_feed": fixture_meta.get("fuente"),
            "fixtures_downloaded_utc": fixture_meta.get("descargado_utc"),
            "standings_feed": standings_meta.get("fuente"),
            "standings_downloaded_utc": standings_meta.get("descargado_utc"),
            "model_file": str(MODEL_FILE.relative_to(ROOT)),
            "model_training_seasons": ["2024/25", "2025/26"],
            "future_features_file": str(FUTURE_FEATURES_CSV.relative_to(ROOT)),
        },
        "tie_breakers": [
            "Puntos totales",
            "Diferencia de goles",
            "Goles anotados",
            "Goles anotados como visitante",
            "Victorias",
            "Victorias como visitante",
            "Puntos finales colectivos de los ocho rivales",
            "Diferencia de goles final colectiva de los ocho rivales",
            "Goles finales colectivos anotados por los ocho rivales",
            "Menos puntos disciplinarios de UEFA observados al corte (congelados)",
            "Mayor coeficiente UEFA de clubes",
            "Código abreviado UEFA alfabético como orden determinista si persiste igualdad total",
        ],
        "limitations": [
            "Las medias de goles de los 54 partidos se calculan una vez con las features actuales; Elo y forma no se actualizan según marcadores simulados dentro de cada temporada.",
            "Los goles local y visitante se modelan como Poisson independientes.",
            "No se simulan tarjetas futuras; el valor disciplinario UEFA queda congelado al corte actual.",
            "La estimación depende de un modelo evaluado con 144 partidos de holdout y su ventaja sobre el baseline fue modesta.",
            "El margen Monte Carlo mide solo variación por las 10,000 simulaciones; no cubre incertidumbre del modelo ni de los datos.",
        ],
        "outputs": {
            "match_predictions_csv": str(PREDICTIONS_CSV.relative_to(ROOT)),
            "top8_probabilities_csv": str(TOP8_CSV.relative_to(ROOT)),
            "simulation_report_json": str(REPORT_JSON.relative_to(ROOT)),
        },
    }
    with REPORT_JSON.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    return report


def main():
    """Ejecuta validaciones, pronósticos de fixtures y las 10,000 temporadas."""
    raw_matches, fixtures, lookup = construir_mapa_y_fixtures()
    official = leer_tabla_oficial(lookup)
    team_ids = sorted(
        {game["home_team_id"] for game in fixtures}
        | {game["away_team_id"] for game in fixtures}
    )
    current_table, opponents = construir_tabla_real(team_ids, fixtures, official)
    future = validar_features_futuras(fixtures, team_ids)

    exigir(MODEL_FILE.exists(), f"No se encontró el modelo guardado: {MODEL_FILE}.")
    model_bundle = joblib.load(MODEL_FILE)
    predictions, lambda_home, lambda_away = predecir_partidos(future, model_bundle)
    summary, rank_counts = simular_temporadas(
        team_ids=team_ids,
        current_table=current_table,
        opponents=opponents,
        future=future,
        lambda_home=lambda_home,
        lambda_away=lambda_away,
        n_simulations=N_SIMULATIONS,
        seed=RANDOM_SEED,
    )
    report = guardar_salidas(
        predictions, summary, rank_counts, current_table, fixtures, official
    )

    print(f"Partidos UEFA: {len(raw_matches)} en el feed; fase de liga: {len(fixtures)}")
    print("Finalizados: 90 | Pendientes: 54 | Equipos: 36")
    print(f"Fecha del último resultado: {report['as_of_date_last_finished_match']}")
    print(f"Simulaciones: {N_SIMULATIONS:,} | Semilla: {RANDOM_SEED}")
    print(
        "Suma de probabilidades top 8 (debe ser 8.0): "
        f"{summary['probability_top8'].sum():.6f}"
    )
    print(f"Predicciones por partido: {PREDICTIONS_CSV}")
    print(f"Probabilidades top 8: {TOP8_CSV}")
    print(f"Metadatos y limitaciones: {REPORT_JSON}")
    print("\nTop 12 por probabilidad estimada de top 8:")
    print(
        summary[
            [
                "projected_order",
                "team",
                "current_points",
                "probability_top8_pct",
                "monte_carlo_95pct_margin_pp",
                "mean_final_points",
                "mean_final_rank",
            ]
        ].head(12).to_string(index=False, formatters={
            "probability_top8_pct": "{:.1f}%".format,
            "monte_carlo_95pct_margin_pp": "±{:.1f}".format,
            "mean_final_points": "{:.2f}".format,
            "mean_final_rank": "{:.2f}".format,
        })
    )


if __name__ == "__main__":
    main()
