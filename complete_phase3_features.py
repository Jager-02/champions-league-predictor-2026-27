"""Completa las salidas de la fase 3 para el histórico y los próximos fixtures.

El script:
- exporta a Parquet la tabla histórica de variables ya creada;
- carga el corte oficial UEFA de 2026/27;
- reutiliza los IDs e historial Elo/forma al cierre de 2025/26;
- procesa resultados finalizados de 2026/27 en orden temporal;
- calcula variables prepartido para fixtures UPCOMING;
- guarda salidas separadas, sin sobrescribir datos brutos ni el CSV histórico.

No entrena ni ejecuta el modelo. Las filas futuras dejan goles y resultado
vacíos para que nunca se confundan con observaciones ya jugadas.
"""

import json
import re
import unicodedata
from collections import defaultdict, deque
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
UEFA_RAW = ROOT / "data" / "raw" / "uefa"
MODELS = ROOT / "models"

HISTORICAL_FEATURES_CSV = (
    PROCESSED / "ucl_features_prepartido_2024_2026.csv"
)
HISTORICAL_FEATURES_PARQUET = (
    PROCESSED / "ucl_features_prepartido_2024_2026.parquet"
)
FUTURE_FEATURES_CSV = (
    PROCESSED / "ucl_features_prepartido_2026_2027_pendientes.csv"
)
FUTURE_FEATURES_PARQUET = (
    PROCESSED / "ucl_features_prepartido_2026_2027_pendientes.parquet"
)

BASE_TEAM_MAP = PROCESSED / "ucl_mapa_ids_equipos.csv"
EXTENDED_TEAM_MAP = PROCESSED / "ucl_mapa_ids_equipos_2024_2027.csv"
CURRENT_FIXTURES_JSON = UEFA_RAW / "ucl_matches_2026_2027_offset_0.json"
CURRENT_FIXTURES_META = (
    UEFA_RAW / "ucl_matches_2026_2027_offset_0.meta.json"
)
STATE_AFTER_2025_2026 = MODELS / "ucl_estado_elo_forma_2025_2026.json"
STATE_AFTER_CURRENT_RESULTS = (
    MODELS / "ucl_estado_elo_forma_2026_2027.json"
)


# ---------------------------------------------------------------------------
# Esquema común y parámetros Elo
# ---------------------------------------------------------------------------

FEATURE_COLUMNS = [
    "season",
    "fixture_id",
    "match_key",
    "date",
    "matchday",
    "home_team_id",
    "home_team",
    "away_team_id",
    "away_team",
    "home_gf_avg_l5",
    "home_ga_avg_l5",
    "away_gf_avg_l5",
    "away_ga_avg_l5",
    "home_history_count",
    "away_history_count",
    "elo_diff_home_adv",
    "elo_mean_pre",
    "elo_home_pre",
    "elo_away_pre",
    "feature_as_of_date",
    "home_goals",
    "away_goals",
    "result_1x2",
    "status",
]

ALIASES = {
    # Equivalencias ya usadas en las temporadas históricas.
    "bayern munich": "bayern munchen",
    "club brugge": "club brugge kv",
    "dortmund": "borussia dortmund",
    "b dortmund": "borussia dortmund",
    "leverkusen": "bayer leverkusen",
    "psv": "psv eindhoven",
    "paris": "paris saint germain",
    "atletico de madrid": "atletico madrid",
    "atleti": "atletico madrid",
    "copenhagen": "fc copenhagen",
    "kairat almaty": "fc kairat",
    "pafos": "pafos fc",
    "slavia praha": "slavia prague",
    "tottenham": "tottenham hotspur",
    "man city": "manchester city",
    "frankfurt": "eintracht frankfurt",
    "newcastle": "newcastle united",
    # Abreviaturas del feed UEFA 2026/27 frente al mapa histórico.
    "leipzig": "rb leipzig",
    "shakhtar": "shakhtar donetsk",
    "s bratislava": "slovan bratislava",
    "stuttgart": "vfb stuttgart",
    "man utd": "manchester united",
    "man united": "manchester united",
    # Variantes útiles para refrescos posteriores de la tabla de equipos.
    "como 1907": "como",
    "aek": "aek athens",
    "rc lens": "lens",
    "fc porto": "porto",
    "real betis balompie": "real betis",
    "as roma": "roma",
    "sabah fc": "sabah",
    "viking fk": "viking",
}

CANONICAL_NEW_TEAMS = {
    "aek athens": "AEK Athens",
    "como": "Como",
    "fenerbahce": "Fenerbahçe",
    "lask": "LASK",
    "lens": "Lens",
    "manchester united": "Manchester United",
    "porto": "Porto",
    "real betis": "Real Betis",
    "roma": "Roma",
    "sabah": "Sabah",
    "viking": "Viking",
}


def exigir(condition, message):
    """Detiene el proceso si una condición de datos no se cumple."""
    if not condition:
        raise ValueError(message)


def normalizar_nombre(name):
    """Normaliza un nombre para unir fuentes sin cambiar el nombre mostrado."""
    if pd.isna(name):
        raise ValueError("Se encontró un nombre de equipo vacío.")
    text = str(name).translate(
        str.maketrans(
            {
                "ø": "o",
                "Ø": "O",
                "æ": "ae",
                "Æ": "AE",
                "œ": "oe",
                "Œ": "OE",
                "ß": "ss",
            }
        )
    )
    text = unicodedata.normalize("NFKD", text)
    text = "".join(
        char for char in text if not unicodedata.combining(char)
    )
    text = " ".join(re.findall(r"[a-z0-9]+", text.casefold()))
    return ALIASES.get(text, text)


def resultado_1x2(home_goals, away_goals):
    """Traduce un marcador final a victoria local, empate o victoria visitante."""
    if home_goals > away_goals:
        return "H"
    if home_goals == away_goals:
        return "D"
    return "A"


# ---------------------------------------------------------------------------
# Extensión reproducible del mapa de IDs
# ---------------------------------------------------------------------------

def cargar_y_extender_mapa(team_names):
    """Reutiliza IDs conocidos y crea IDs internos estables para equipos nuevos."""
    source = EXTENDED_TEAM_MAP if EXTENDED_TEAM_MAP.exists() else BASE_TEAM_MAP
    exigir(source.exists(), f"No se encontró el mapa de equipos: {source}.")

    original = pd.read_csv(
        source,
        encoding="utf-8-sig",
        dtype="string",
    ).fillna("")

    required = {
        "team_id",
        "canonical_team",
        "api_team_id",
        "id_origin",
        "names_seen",
    }
    missing = required.difference(original.columns)
    exigir(not missing, f"Faltan columnas en el mapa: {sorted(missing)}.")

    records = {}
    lookup = {}

    # Indexa tanto el nombre canónico como las variantes ya documentadas.
    for row in original.to_dict(orient="records"):
        record = {
            "team_id": str(row["team_id"]).strip(),
            "canonical_team": str(row["canonical_team"]).strip(),
            "api_team_id": str(row["api_team_id"]).strip(),
            "id_origin": str(row["id_origin"]).strip(),
            "names_seen": [
                name.strip()
                for name in str(row["names_seen"]).split("|")
                if name.strip()
            ],
        }
        team_id = record["team_id"]
        exigir(team_id not in records, f"ID repetido en el mapa: {team_id}.")
        records[team_id] = record

        for name in [record["canonical_team"], *record["names_seen"]]:
            key = normalizar_nombre(name)
            previous = lookup.get(key)
            exigir(
                previous is None or previous["team_id"] == team_id,
                f"El nombre normalizado {key!r} apunta a IDs distintos.",
            )
            lookup[key] = record

    # Añade el nombre usado por UEFA y crea un ID interno si aún no existe.
    for source_name in sorted(set(team_names)):
        key = normalizar_nombre(source_name)
        record = lookup.get(key)

        if record is None:
            canonical = CANONICAL_NEW_TEAMS.get(key, str(source_name).strip())
            id_suffix = re.sub(r"[^A-Z0-9]+", "_", key.upper()).strip("_")
            new_id = f"NEW_{id_suffix}"
            existing = records.get(new_id)
            exigir(
                existing is None or existing["canonical_team"] == canonical,
                f"El ID interno {new_id} ya está asignado a otro equipo.",
            )
            if existing is None:
                record = {
                    "team_id": new_id,
                    "canonical_team": canonical,
                    "api_team_id": "",
                    "id_origin": "Asignado para 2026/27",
                    "names_seen": [],
                }
                records[new_id] = record
            else:
                record = existing
            lookup[key] = record
            lookup[normalizar_nombre(canonical)] = record

        if source_name not in record["names_seen"]:
            record["names_seen"].append(str(source_name).strip())

    # Vuelve a indexar todas las variantes añadidas y confirma que no haya
    # alias que apunten a más de un ID.
    lookup = {}
    for record in records.values():
        for name in [record["canonical_team"], *record["names_seen"]]:
            key = normalizar_nombre(name)
            previous = lookup.get(key)
            exigir(
                previous is None or previous["team_id"] == record["team_id"],
                f"Conflicto de alias para {key!r}.",
            )
            lookup[key] = record

    rows = []
    for record in sorted(
        records.values(), key=lambda item: item["canonical_team"].casefold()
    ):
        rows.append(
            {
                "team_id": record["team_id"],
                "canonical_team": record["canonical_team"],
                "api_team_id": record["api_team_id"],
                "id_origin": record["id_origin"],
                "names_seen": " | ".join(sorted(set(record["names_seen"]))),
            }
        )

    extended = pd.DataFrame(
        rows,
        columns=[
            "team_id",
            "canonical_team",
            "api_team_id",
            "id_origin",
            "names_seen",
        ],
    )
    exigir(extended["team_id"].is_unique, "Los IDs del mapa extendido no son únicos.")
    return extended, lookup


# ---------------------------------------------------------------------------
# Lectura y validación del corte de 2026/27
# ---------------------------------------------------------------------------

def leer_fixtures_2026_2027(team_lookup):
    """Carga fixtures de fase de liga, con IDs comunes y objetivos solo si acabaron."""
    exigir(
        CURRENT_FIXTURES_JSON.exists(),
        f"No se encontró el archivo UEFA: {CURRENT_FIXTURES_JSON}.",
    )
    with CURRENT_FIXTURES_JSON.open(encoding="utf-8") as file:
        raw = json.load(file)

    fixtures = []
    for item in raw:
        if item.get("round", {}).get("secondaryType") != "GROUP_PHASE":
            continue

        status = str(item.get("status", "")).upper()
        exigir(
            status in {"FINISHED", "UPCOMING"},
            f"Estado inesperado en 2026/27: {status!r}.",
        )

        date = pd.to_datetime(
            item["kickOffTime"]["date"], errors="raise"
        ).strftime("%Y-%m-%d")
        matchday = int(item["matchday"]["sequenceNumber"])
        home_source_name = item["homeTeam"]["translations"]["displayName"]["EN"]
        away_source_name = item["awayTeam"]["translations"]["displayName"]["EN"]

        home_record = team_lookup[normalizar_nombre(home_source_name)]
        away_record = team_lookup[normalizar_nombre(away_source_name)]

        if status == "FINISHED":
            score = item.get("score", {}).get("total", {})
            home_goals = score.get("home")
            away_goals = score.get("away")
            exigir(
                home_goals is not None and away_goals is not None,
                f"Partido finalizado sin marcador: {home_source_name} - {away_source_name}.",
            )
            home_goals = int(home_goals)
            away_goals = int(away_goals)
            result = resultado_1x2(home_goals, away_goals)
        else:
            # En partidos futuros nunca se usan posibles marcadores del feed.
            home_goals = pd.NA
            away_goals = pd.NA
            result = pd.NA

        home_id = home_record["team_id"]
        away_id = away_record["team_id"]
        fixture = {
            "season": "2026/27",
            # No se inventa un ID de API-Football. match_key identifica la fila.
            "fixture_id": pd.NA,
            "match_key": f"2026/27|{date}|{home_id}|{away_id}",
            "date": date,
            "matchday": matchday,
            "home_team_id": home_id,
            "home_team": home_record["canonical_team"],
            "away_team_id": away_id,
            "away_team": away_record["canonical_team"],
            "home_goals": home_goals,
            "away_goals": away_goals,
            "result_1x2": result,
            "status": status,
        }
        fixtures.append(fixture)

    exigir(len(fixtures) == 144, f"Se esperaban 144 fixtures; hay {len(fixtures)}.")
    exigir(
        len({row["match_key"] for row in fixtures}) == len(fixtures),
        "Hay claves repetidas en los fixtures 2026/27.",
    )
    exigir(
        len(
            {
                row["home_team_id"]
                for row in fixtures
            }
            | {
                row["away_team_id"]
                for row in fixtures
            }
        )
        == 36,
        "La fase de liga 2026/27 no contiene exactamente 36 equipos.",
    )

    for matchday in range(1, 9):
        count = sum(row["matchday"] == matchday for row in fixtures)
        exigir(count == 18, f"La jornada {matchday} tiene {count} fixtures, no 18.")

    return sorted(fixtures, key=lambda row: (row["date"], row["match_key"]))


# ---------------------------------------------------------------------------
# Forma y Elo prepartido para los fixtures futuros
# ---------------------------------------------------------------------------

def promedio(history, field):
    """Promedia los últimos valores existentes; ausencia de historial es NaN."""
    if not history:
        return float("nan")
    return sum(item[field] for item in history) / len(history)


def calcular_fixtures_futuros(fixtures, historical_state):
    """Actualiza el estado con partidos acabados y calcula features de upcoming."""
    params = historical_state["elo_parameters"]
    initial_elo = float(params["initial_rating"])
    k_factor = float(params["k_factor"])
    home_advantage = float(params["home_advantage_points"])

    # Reutiliza el Elo y los últimos partidos que ya estaban disponibles al
    # cierre de 25/26. Los equipos nuevos se inicializan en el rating base.
    elo = defaultdict(lambda: initial_elo)
    elo.update(
        {
            str(team_id): float(rating)
            for team_id, rating in historical_state["ratings"].items()
        }
    )
    history = defaultdict(lambda: deque(maxlen=5))
    for team_id, records in historical_state["last5_ucl_history"].items():
        history[str(team_id)] = deque(records, maxlen=5)

    future_rows = []
    finished_rows = [row for row in fixtures if row["status"] == "FINISHED"]
    upcoming_rows = [row for row in fixtures if row["status"] == "UPCOMING"]
    exigir(finished_rows and upcoming_rows, "Se requieren resultados y fixtures futuros.")

    latest_finished_date = max(row["date"] for row in finished_rows)
    exigir(
        all(row["date"] > latest_finished_date for row in upcoming_rows),
        "Hay fixtures UPCOMING fechados antes o el mismo día del último resultado. "
        "Revisa reprogramaciones antes de calcular las variables.",
    )

    # Agrupa por fecha para que todos los partidos del mismo día usen solo
    # resultados previos a esa fecha, ya que el esquema no tiene hora de inicio.
    by_date = defaultdict(list)
    for fixture in fixtures:
        by_date[fixture["date"]].append(fixture)

    for date in sorted(by_date):
        games = sorted(by_date[date], key=lambda row: row["match_key"])
        teams_today = [
            row["home_team_id"] for row in games
        ] + [
            row["away_team_id"] for row in games
        ]
        exigir(
            len(teams_today) == len(set(teams_today)),
            f"Un equipo aparece en más de un fixture el {date}.",
        )

        # Guarda ratings prepartido para calcular features y actualizaciones.
        snapshots = []
        for game in games:
            home_history = list(history[game["home_team_id"]])
            away_history = list(history[game["away_team_id"]])
            home_elo_pre = float(elo[game["home_team_id"]])
            away_elo_pre = float(elo[game["away_team_id"]])

            feature_values = {
                "home_gf_avg_l5": promedio(home_history, "gf"),
                "home_ga_avg_l5": promedio(home_history, "ga"),
                "away_gf_avg_l5": promedio(away_history, "gf"),
                "away_ga_avg_l5": promedio(away_history, "ga"),
                "home_history_count": len(home_history),
                "away_history_count": len(away_history),
                "elo_diff_home_adv": (
                    home_elo_pre + home_advantage - away_elo_pre
                ),
                "elo_mean_pre": (home_elo_pre + away_elo_pre) / 2.0,
                "elo_home_pre": home_elo_pre,
                "elo_away_pre": away_elo_pre,
                "feature_as_of_date": date,
            }
            snapshots.append((game, feature_values, home_elo_pre, away_elo_pre))

            # Solo se exportan las filas futuras como entrada para predicción.
            if game["status"] == "UPCOMING":
                future_rows.append({**game, **feature_values})

        # Actualiza historiales y Elo después de calcular todos los snapshots
        # del día. Los fixtures UPCOMING no actualizan el estado.
        for game, _, home_elo_pre, away_elo_pre in snapshots:
            if game["status"] != "FINISHED":
                continue

            home_goals = int(game["home_goals"])
            away_goals = int(game["away_goals"])
            history[game["home_team_id"]].append(
                {
                    "gf": home_goals,
                    "ga": away_goals,
                    "date": date,
                }
            )
            history[game["away_team_id"]].append(
                {
                    "gf": away_goals,
                    "ga": home_goals,
                    "date": date,
                }
            )

            actual_home = (
                1.0 if home_goals > away_goals
                else 0.5 if home_goals == away_goals
                else 0.0
            )
            expected_home = 1.0 / (
                1.0
                + 10.0
                ** (
                    (
                        away_elo_pre
                        - (home_elo_pre + home_advantage)
                    )
                    / 400.0
                )
            )
            change = k_factor * (actual_home - expected_home)
            elo[game["home_team_id"]] = home_elo_pre + change
            elo[game["away_team_id"]] = away_elo_pre - change

    future = pd.DataFrame(future_rows, columns=FEATURE_COLUMNS)
    exigir(len(future) == len(upcoming_rows), "No se generaron todas las filas futuras.")
    exigir(future["match_key"].is_unique, "match_key futura no es única.")
    exigir(future["status"].eq("UPCOMING").all(), "La salida incluye partidos no futuros.")
    exigir(
        future["home_goals"].isna().all()
        and future["away_goals"].isna().all()
        and future["result_1x2"].isna().all(),
        "La salida futura contiene objetivos o marcadores.",
    )
    exigir(
        future[["elo_diff_home_adv", "elo_mean_pre", "elo_home_pre", "elo_away_pre"]]
        .notna()
        .all()
        .all(),
        "Hay valores Elo vacíos en fixtures futuros.",
    )

    current_state = {
        "as_of_date": latest_finished_date,
        "source": "UEFA official match feed",
        "source_downloaded_utc": None,
        "elo_parameters": {
            "initial_rating": initial_elo,
            "k_factor": k_factor,
            "home_advantage_points": home_advantage,
        },
        "ratings": {
            team_id: round(float(rating), 6)
            for team_id, rating in sorted(elo.items())
        },
        "last5_ucl_history": {
            team_id: list(records)
            for team_id, records in sorted(history.items())
        },
    }
    return future, current_state, latest_finished_date


# ---------------------------------------------------------------------------
# Guardado tipado: CSV para lectura y Parquet para análisis
# ---------------------------------------------------------------------------

def guardar_parquet_historico():
    """Convierte el CSV histórico a Parquet con columnas de fecha tipadas."""
    exigir(
        HISTORICAL_FEATURES_CSV.exists(),
        f"No se encontró el CSV histórico: {HISTORICAL_FEATURES_CSV}.",
    )
    historical = pd.read_csv(
        HISTORICAL_FEATURES_CSV,
        encoding="utf-8-sig",
        dtype={
            "season": "string",
            "fixture_id": "string",
            "match_key": "string",
            "home_team_id": "string",
            "away_team_id": "string",
            "result_1x2": "string",
            "status": "string",
        },
        parse_dates=["date", "feature_as_of_date"],
    )
    exigir(len(historical) == 288, "El histórico debe tener 288 filas.")
    exigir(historical["match_key"].is_unique, "El histórico tiene match_key repetidas.")
    exigir(
        historical["status"].eq("FINISHED").all(),
        "El histórico debe contener solo partidos finalizados.",
    )
    historical.to_parquet(
        HISTORICAL_FEATURES_PARQUET,
        engine="pyarrow",
        index=False,
        compression="snappy",
    )

    # Lee el archivo guardado para comprobar que Parquet conserva forma y fechas.
    saved = pd.read_parquet(HISTORICAL_FEATURES_PARQUET, engine="pyarrow")
    exigir(
        saved.shape == historical.shape
        and list(saved.columns) == list(historical.columns),
        "La lectura de control de Parquet no conserva filas o columnas.",
    )
    exigir(
        pd.api.types.is_datetime64_any_dtype(saved["date"]),
        "Parquet no guardó date como fecha.",
    )
    return historical, saved


def guardar_salidas(future, state, source_downloaded_utc):
    """Guarda CSV/Parquet futuros, el mapa extendido y el estado actual."""
    future = future.copy()

    # Conserva IDs como texto y goles futuros como enteros anulables vacíos.
    for column in (
        "season",
        "fixture_id",
        "match_key",
        "home_team_id",
        "home_team",
        "away_team_id",
        "away_team",
        "result_1x2",
        "status",
    ):
        future[column] = future[column].astype("string")
    future["date"] = pd.to_datetime(future["date"], errors="raise")
    future["feature_as_of_date"] = pd.to_datetime(
        future["feature_as_of_date"], errors="raise"
    )
    future["matchday"] = pd.to_numeric(
        future["matchday"], errors="raise"
    ).astype("int64")
    future["home_goals"] = pd.array(future["home_goals"], dtype="Int64")
    future["away_goals"] = pd.array(future["away_goals"], dtype="Int64")

    # CSV mantiene una copia sencilla de inspeccionar; Parquet conserva tipos.
    future.to_csv(
        FUTURE_FEATURES_CSV,
        index=False,
        encoding="utf-8",
        na_rep="",
    )
    future.to_parquet(
        FUTURE_FEATURES_PARQUET,
        engine="pyarrow",
        index=False,
        compression="snappy",
    )

    future_saved = pd.read_parquet(
        FUTURE_FEATURES_PARQUET, engine="pyarrow"
    )
    exigir(
        len(future_saved) == len(future)
        and list(future_saved.columns) == FEATURE_COLUMNS,
        "La lectura de control de Parquet futuro no conserva el esquema.",
    )
    exigir(
        future_saved["status"].eq("UPCOMING").all()
        and future_saved["home_goals"].isna().all()
        and future_saved["away_goals"].isna().all(),
        "El Parquet futuro contiene estados o goles incorrectos.",
    )

    EXTENDED_TEAM_MAP.parent.mkdir(parents=True, exist_ok=True)
    # La tabla extendida ya fue construida por main y se guarda allí.

    state["source_downloaded_utc"] = source_downloaded_utc
    STATE_AFTER_CURRENT_RESULTS.parent.mkdir(parents=True, exist_ok=True)
    with STATE_AFTER_CURRENT_RESULTS.open("w", encoding="utf-8") as file:
        json.dump(state, file, ensure_ascii=False, indent=2)
    return future


def main():
    """Ejecuta las dos salidas pendientes para cerrar la preparación de datos."""
    PROCESSED.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    # PyArrow ya está instalado en el entorno del proyecto; por eso Parquet es
    # el formato tipado principal y los CSV se conservan para inspección manual.
    historical, historical_saved = guardar_parquet_historico()

    # Lee el mapa base y asigna IDs internos estables a equipos nuevos de 26/27.
    with CURRENT_FIXTURES_JSON.open(encoding="utf-8") as file:
        raw_fixtures = json.load(file)
    current_names = [
        item[side]["translations"]["displayName"]["EN"]
        for item in raw_fixtures
        if item.get("round", {}).get("secondaryType") == "GROUP_PHASE"
        for side in ("homeTeam", "awayTeam")
    ]
    extended_map, lookup = cargar_y_extender_mapa(current_names)
    extended_map.to_csv(
        EXTENDED_TEAM_MAP,
        index=False,
        encoding="utf-8",
    )

    fixtures = leer_fixtures_2026_2027(lookup)
    with STATE_AFTER_2025_2026.open(encoding="utf-8") as file:
        historical_state = json.load(file)

    future, current_state, latest_finished_date = calcular_fixtures_futuros(
        fixtures, historical_state
    )

    # Conserva el corte de descarga de UEFA en el estado actualizado.
    source_downloaded_utc = None
    if CURRENT_FIXTURES_META.exists():
        with CURRENT_FIXTURES_META.open(encoding="utf-8") as file:
            source_downloaded_utc = json.load(file).get("descargado_utc")

    future = guardar_salidas(future, current_state, source_downloaded_utc)

    # El Parquet histórico se relee arriba; esta comprobación resume su esquema.
    matchday_counts = (
        future.groupby("matchday").size().sort_index().to_dict()
    )
    new_ids = extended_map[
        extended_map["id_origin"].eq("Asignado para 2026/27")
    ]
    print(f"Histórico Parquet: {HISTORICAL_FEATURES_PARQUET}")
    print(
        f"Histórico: {historical_saved.shape[0]} filas, "
        f"{historical_saved.shape[1]} columnas"
    )
    print(f"Fixtures futuros CSV: {FUTURE_FEATURES_CSV}")
    print(f"Fixtures futuros Parquet: {FUTURE_FEATURES_PARQUET}")
    print(f"Fixtures futuros preparados: {len(future)}")
    print(f"Jornadas pendientes: {matchday_counts}")
    print(
        "Historial previo disponible por equipo en los fixtures futuros "
        f"(local): {future['home_history_count'].value_counts().sort_index().to_dict()}"
    )
    print(
        "Historial previo disponible por equipo en los fixtures futuros "
        f"(visitante): {future['away_history_count'].value_counts().sort_index().to_dict()}"
    )
    print(f"IDs nuevos añadidos al mapa: {len(new_ids)}")
    print(
        "Nuevos equipos: "
        + ", ".join(new_ids["canonical_team"].astype(str).tolist())
    )
    print(f"Mapa extendido: {EXTENDED_TEAM_MAP}")
    print(f"Estado Elo/forma al {latest_finished_date}: {STATE_AFTER_CURRENT_RESULTS}")
    print(f"Fuente UEFA descargada UTC: {source_downloaded_utc}")


if __name__ == "__main__":
    main()
