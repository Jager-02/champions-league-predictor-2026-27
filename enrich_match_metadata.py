"""Agrega jornada y estado a los partidos históricos de la fase de liga.

Lee el CSV unificado como entrada, usa las fuentes originales para recuperar
la jornada y el estado, valida cada unión y guarda un archivo nuevo. Los
archivos fuente y el CSV unificado no se sobrescriben.
"""

import json
import re
import unicodedata
from pathlib import Path

import pandas as pd


# Usa la carpeta de este script como raíz para que las rutas no dependan de
# desde dónde se ejecute.
CARPETA_PROYECTO = Path(__file__).resolve().parent
CARPETA_PROCESADOS = CARPETA_PROYECTO / "data" / "processed"
CARPETA_API = CARPETA_PROYECTO / "data" / "raw" / "api_football"
CARPETA_UEFA = CARPETA_PROYECTO / "data" / "raw" / "uefa"

# El archivo unificado contiene los resultados y los IDs comunes de equipos.
ARCHIVO_BASE = CARPETA_PROCESADOS / "ucl_partidos_2024_2026_unificado.csv"

# API-Football sí incluye jornada y estado para 24/25.
ARCHIVO_API_24_25 = CARPETA_API / "ucl_fixtures_2024_2025.json"

# Kaggle no incluye jornada ni estado para 25/26. UEFA aporta esos metadatos y
# también sirve para comprobar fechas, equipos y marcadores de los 144 juegos.
ARCHIVO_UEFA_25_26 = CARPETA_UEFA / "ucl_matches_2025_2026_offset_0.json"

# Se genera un archivo separado para que el original siga disponible.
ARCHIVO_SALIDA = (
    CARPETA_PROCESADOS / "ucl_partidos_2024_2026_con_jornada_estado.csv"
)

# Equivalencias observadas entre los nombres de Kaggle y UEFA. La normalización
# previa ya elimina diferencias de mayúsculas, tildes y puntuación.
ALIAS_EQUIPOS = {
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
}

# El archivo final conserva el ID real del proveedor cuando existe y añade una
# clave interna que identifica todos los registros, incluso los de 25/26.
COLUMNAS_SALIDA = [
    "season",
    "fixture_id",
    "match_key",
    "date",
    "matchday",
    "home_team_id",
    "home_team",
    "away_team_id",
    "away_team",
    "home_goals",
    "away_goals",
    "status",
]


def exigir(condicion, mensaje):
    """Detiene el proceso con una explicación si una regla no se cumple."""
    if not condicion:
        raise ValueError(mensaje)


def normalizar_nombre_equipo(nombre):
    """Prepara los nombres para comparar las dos fuentes sin alterar la salida."""
    if pd.isna(nombre):
        raise ValueError("Se encontró un nombre de equipo vacío.")

    # Algunos caracteres no se separan como tildes durante la normalización.
    texto = str(nombre).translate(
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
    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join(
        caracter for caracter in texto if not unicodedata.combining(caracter)
    )
    texto = " ".join(re.findall(r"[a-z0-9]+", texto.casefold()))

    # Resuelve los nombres alternativos específicos de estas dos fuentes.
    return ALIAS_EQUIPOS.get(texto, texto)


def normalizar_fecha(fecha):
    """Devuelve la fecha en formato ISO YYYY-MM-DD, sin hora ni zona horaria."""
    if pd.isna(fecha):
        raise ValueError("Se encontró una fecha vacía.")
    return pd.to_datetime(fecha, utc=True, errors="raise").strftime("%Y-%m-%d")


def leer_base():
    """Carga el CSV común y conserva IDs como texto y vacíos como nulos."""
    exigir(ARCHIVO_BASE.exists(), f"No se encontró el archivo {ARCHIVO_BASE}.")

    partidos = pd.read_csv(
        ARCHIVO_BASE,
        encoding="utf-8-sig",
        dtype={
            "season": "string",
            "fixture_id": "string",
            "home_team_id": "string",
            "away_team_id": "string",
        },
    )
    partidos = partidos.dropna(how="all").copy()

    columnas_requeridas = {
        "season",
        "fixture_id",
        "date",
        "home_team_id",
        "home_team",
        "away_team_id",
        "away_team",
        "home_goals",
        "away_goals",
    }
    faltantes = columnas_requeridas.difference(partidos.columns)
    exigir(not faltantes, f"Faltan columnas en el CSV base: {sorted(faltantes)}")

    # Normaliza la fecha sin modificar los nombres originales de los equipos.
    partidos["date"] = partidos["date"].map(normalizar_fecha)
    exigir(len(partidos) == 288, f"Se esperaban 288 filas; hay {len(partidos)}.")

    conteo_temporadas = partidos["season"].value_counts().to_dict()
    exigir(
        conteo_temporadas == {"2024/25": 144, "2025/26": 144},
        f"Cobertura inesperada por temporada: {conteo_temporadas}",
    )
    return partidos


def cargar_metadata_api_24_25():
    """Lee la jornada y el estado de los partidos 24/25 por fixture_id."""
    exigir(
        ARCHIVO_API_24_25.exists(),
        f"No se encontró el archivo {ARCHIVO_API_24_25}.",
    )
    with ARCHIVO_API_24_25.open(encoding="utf-8") as archivo:
        respuesta = json.load(archivo).get("response", [])

    metadata = {}
    patron_jornada = re.compile(r"League Stage - ([1-8])")

    for partido in respuesta:
        ronda = partido.get("league", {}).get("round", "")
        coincidencia = patron_jornada.fullmatch(ronda)
        if not coincidencia:
            # Descarta clasificatorias, eliminatorias y otras fases.
            continue

        fixture = partido.get("fixture", {})
        id_fixture = str(fixture.get("id", ""))
        estado_origen = fixture.get("status", {}).get("short", "")
        exigir(id_fixture, "API-Football devolvió un partido sin fixture_id.")
        exigir(
            estado_origen == "FT",
            f"Se esperaba un partido finalizado en 24/25; estado: {estado_origen!r}.",
        )
        exigir(id_fixture not in metadata, f"fixture_id duplicado en API: {id_fixture}.")

        metadata[id_fixture] = {
            "matchday": int(coincidencia.group(1)),
            "status": "FINISHED",
            "home_team_id": str(partido["teams"]["home"]["id"]),
            "away_team_id": str(partido["teams"]["away"]["id"]),
            "home_goals": int(partido["goals"]["home"]),
            "away_goals": int(partido["goals"]["away"]),
        }

    exigir(
        len(metadata) == 144,
        f"Se esperaban 144 partidos de liga en API-Football; hay {len(metadata)}.",
    )
    return metadata


def clave_partido_uefa(partido):
    """Construye una clave temporal para cruzar fecha y nombres con UEFA."""
    fecha = normalizar_fecha(partido["date"])
    local = normalizar_nombre_equipo(partido["home"])
    visitante = normalizar_nombre_equipo(partido["away"])
    return fecha, local, visitante


def cargar_metadata_uefa_25_26():
    """Lee jornada y estado UEFA para validar y enriquecer los partidos 25/26."""
    exigir(
        ARCHIVO_UEFA_25_26.exists(),
        f"No se encontró el archivo {ARCHIVO_UEFA_25_26}.",
    )
    with ARCHIVO_UEFA_25_26.open(encoding="utf-8") as archivo:
        respuesta = json.load(archivo)

    metadata = {}
    for partido in respuesta:
        # GROUP_PHASE identifica solo la fase de liga en el feed de UEFA.
        if partido.get("round", {}).get("secondaryType") != "GROUP_PHASE":
            continue

        estado_origen = partido.get("status", "")
        exigir(
            estado_origen == "FINISHED",
            f"Se esperaba un partido finalizado en 25/26; estado: {estado_origen!r}.",
        )
        numero_jornada = partido.get("matchday", {}).get("sequenceNumber")
        exigir(numero_jornada is not None, "UEFA devolvió un partido sin jornada.")

        clave = clave_partido_uefa(
            {
                "date": partido["kickOffTime"]["date"],
                "home": partido["homeTeam"]["translations"]["displayName"]["EN"],
                "away": partido["awayTeam"]["translations"]["displayName"]["EN"],
            }
        )
        exigir(clave not in metadata, f"Partido duplicado en el feed UEFA: {clave}.")

        metadata[clave] = {
            "matchday": int(numero_jornada),
            "status": "FINISHED",
            "home_goals": int(partido["score"]["total"]["home"]),
            "away_goals": int(partido["score"]["total"]["away"]),
        }

    exigir(
        len(metadata) == 144,
        f"Se esperaban 144 partidos de liga en UEFA; hay {len(metadata)}.",
    )
    return metadata


def enriquecer_partidos(partidos, metadata_api, metadata_uefa):
    """Asigna jornada/estado y comprueba los datos contra la fuente elegida."""
    jornadas = []
    estados = []
    claves = []

    for _, fila in partidos.iterrows():
        temporada = str(fila["season"])

        if temporada == "2024/25":
            # API-Football tiene un fixture_id; se aprovecha para unir sin
            # depender de la escritura de los nombres.
            exigir(
                not pd.isna(fila["fixture_id"]),
                "Un partido 24/25 no tiene fixture_id de API-Football.",
            )
            id_fixture = str(fila["fixture_id"])
            detalle = metadata_api.get(id_fixture)
            exigir(detalle is not None, f"No se encontró en API el fixture {id_fixture}.")

            # Evita anexar metadatos a un ID que no corresponda a estos equipos
            # o a este marcador.
            exigir(
                str(fila["home_team_id"]) == detalle["home_team_id"]
                and str(fila["away_team_id"]) == detalle["away_team_id"],
                f"Los IDs de equipo no coinciden para fixture {id_fixture}.",
            )
            exigir(
                int(fila["home_goals"]) == detalle["home_goals"]
                and int(fila["away_goals"]) == detalle["away_goals"],
                f"El marcador no coincide para fixture {id_fixture}.",
            )

        elif temporada == "2025/26":
            # Kaggle no trae fixture_id. Se une por fecha y equipos una vez
            # normalizadas las variantes de nombres.
            clave_uefa = clave_partido_uefa(
                {
                    "date": fila["date"],
                    "home": fila["home_team"],
                    "away": fila["away_team"],
                }
            )
            detalle = metadata_uefa.get(clave_uefa)
            exigir(
                detalle is not None,
                f"No se encontró en UEFA el partido 25/26: {clave_uefa}.",
            )
            exigir(
                int(fila["home_goals"]) == detalle["home_goals"]
                and int(fila["away_goals"]) == detalle["away_goals"],
                f"El marcador Kaggle/UEFA no coincide: {clave_uefa}.",
            )
        else:
            raise ValueError(f"Temporada no contemplada: {temporada!r}.")

        # Una clave interna se genera para todas las filas. Así cada partido
        # tiene identidad aunque fixture_id solo esté disponible en 24/25.
        match_key = "|".join(
            [
                temporada,
                str(fila["date"]),
                str(fila["home_team_id"]),
                str(fila["away_team_id"]),
            ]
        )
        jornadas.append(detalle["matchday"])
        estados.append(detalle["status"])
        claves.append(match_key)

    resultado = partidos.copy()
    resultado["match_key"] = pd.Series(claves, dtype="string")
    resultado["matchday"] = pd.Series(jornadas, dtype="int64")
    resultado["status"] = pd.Series(estados, dtype="string")

    return resultado


def validar_salida(partidos):
    """Comprueba cobertura, jornadas, estados y claves antes de guardar."""
    exigir(len(partidos) == 288, f"La salida debe tener 288 filas; tiene {len(partidos)}.")
    exigir(partidos["matchday"].notna().all(), "Hay jornadas vacías en la salida.")
    exigir(partidos["status"].notna().all(), "Hay estados vacíos en la salida.")
    exigir(
        partidos["status"].eq("FINISHED").all(),
        "El archivo histórico contiene un partido que no figura finalizado.",
    )
    exigir(
        partidos["match_key"].is_unique,
        "La clave interna match_key no es única.",
    )

    # La fase de liga tiene ocho jornadas, con 18 partidos en cada una.
    for temporada, grupo in partidos.groupby("season"):
        conteo = grupo["matchday"].value_counts().sort_index().to_dict()
        esperado = {jornada: 18 for jornada in range(1, 9)}
        exigir(
            conteo == esperado,
            f"Jornadas inesperadas en {temporada}: {conteo}",
        )

    # Los IDs 24/25 son del proveedor; los de 25/26 permanecen vacíos porque
    # no hay IDs de API-Football para esa temporada.
    faltantes_por_temporada = partidos.groupby("season")["fixture_id"].apply(
        lambda valores: int(valores.isna().sum())
    ).to_dict()
    exigir(
        faltantes_por_temporada == {"2024/25": 0, "2025/26": 144},
        f"Faltantes de fixture_id inesperados: {faltantes_por_temporada}",
    )


def main():
    """Carga fuentes, enriquece y escribe un nuevo CSV revisable."""
    partidos = leer_base()
    metadata_api = cargar_metadata_api_24_25()
    metadata_uefa = cargar_metadata_uefa_25_26()

    salida = enriquecer_partidos(partidos, metadata_api, metadata_uefa)
    salida = salida[COLUMNAS_SALIDA]
    salida = salida.sort_values(
        ["date", "season", "matchday", "home_team"], kind="stable"
    ).reset_index(drop=True)
    validar_salida(salida)

    CARPETA_PROCESADOS.mkdir(parents=True, exist_ok=True)
    salida.to_csv(ARCHIVO_SALIDA, index=False, encoding="utf-8", na_rep="")

    # Resumen visible para revisar el resultado de cada ejecución.
    print(f"Archivo generado: {ARCHIVO_SALIDA}")
    print(f"Dimensiones: {salida.shape}")
    print("Partidos por temporada:")
    print(salida.groupby("season").size().to_string())
    print("Partidos por jornada y temporada:")
    print(salida.groupby(["season", "matchday"]).size().to_string())
    print("Estados:")
    print(salida["status"].value_counts().to_string())
    print("fixture_id vacíos por temporada:")
    print(
        salida.groupby("season")["fixture_id"]
        .apply(lambda valores: int(valores.isna().sum()))
        .to_string()
    )
    print(f"match_key únicos: {salida['match_key'].nunique()}")


if __name__ == "__main__":
    main()
