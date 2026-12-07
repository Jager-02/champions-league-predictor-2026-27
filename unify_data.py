import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import pandas as pd


# Usa la ubicación de este script como raíz para que las rutas funcionen
# aunque se ejecute desde otra carpeta.
CARPETA_PROYECTO = Path(__file__).resolve().parent
CARPETA_PROCESADOS = CARPETA_PROYECTO / "data" / "processed"

# Archivos limpios de entrada, uno por temporada.
ARCHIVO_24_25 = CARPETA_PROCESADOS / "ucl_partidos_2024_2025_liga.csv"
ARCHIVO_25_26 = CARPETA_PROCESADOS / "ucl_partidos_2025_2026_liga.csv"

# Archivos nuevos de salida. Los archivos limpios originales se conservan.
SALIDA_24_25 = CARPETA_PROCESADOS / "ucl_partidos_2024_2025_unificado.csv"
SALIDA_25_26 = CARPETA_PROCESADOS / "ucl_partidos_2025_2026_unificado.csv"
SALIDA_COMBINADA = CARPETA_PROCESADOS / "ucl_partidos_2024_2026_unificado.csv"
SALIDA_MAPA_EQUIPOS = CARPETA_PROCESADOS / "ucl_mapa_ids_equipos.csv"

# Algunas fuentes escriben el mismo equipo con nombres distintos.
# Las claves y valores se normalizan más abajo, por lo que no dependen
# de mayúsculas, tildes o signos de puntuación.
ALIAS_EQUIPOS = {
    "bayern munich": "bayern munchen",
    "club brugge": "club brugge kv",
    "dortmund": "borussia dortmund",
    "leverkusen": "bayer leverkusen",
    "psv": "psv eindhoven",
}

# Las dos salidas por temporada y el archivo combinado usan estas columnas
# en el mismo orden.
COLUMNAS_COMUNES = [
    "season",
    "fixture_id",
    "date",
    "home_team_id",
    "home_team",
    "away_team_id",
    "away_team",
    "home_goals",
    "away_goals",
]


def normalizar_nombre(nombre):
    """Pasa un nombre de equipo a una forma comparable entre fuentes."""
    if pd.isna(nombre):
        raise ValueError("Se encontró un nombre de equipo vacío.")

    # Quita tildes, convierte a minúsculas y elimina signos de puntuación.
    texto = str(nombre).translate(
        str.maketrans({"ø": "o", "Ø": "O", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE", "ß": "ss"})
    )
    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join(caracter for caracter in texto if not unicodedata.combining(caracter))
    texto = texto.casefold()
    texto = " ".join(re.findall(r"[a-z0-9]+", texto))

    # Aplica equivalencias conocidas entre los nombres de las dos fuentes.
    return ALIAS_EQUIPOS.get(texto, texto)


def exigir_columnas(dataframe, columnas, nombre_archivo):
    """Detiene el proceso con un mensaje claro si falta una columna esperada."""
    faltantes = [columna for columna in columnas if columna not in dataframe.columns]
    if faltantes:
        raise ValueError(
            f"Faltan columnas en {nombre_archivo}: {', '.join(faltantes)}"
        )


def leer_archivos():
    """Lee las dos temporadas y comprueba que tengan las columnas necesarias."""
    if not ARCHIVO_24_25.exists():
        raise FileNotFoundError(f"No se encontró el archivo: {ARCHIVO_24_25}")
    if not ARCHIVO_25_26.exists():
        raise FileNotFoundError(f"No se encontró el archivo: {ARCHIVO_25_26}")

    # Mantiene los IDs de API como texto para que no se conviertan a decimales.
    temporada_24_25 = pd.read_csv(
        ARCHIVO_24_25,
        dtype={
            "fixture.id": "string",
            "teams.home.id": "string",
            "teams.away.id": "string",
        },
    )
    temporada_25_26 = pd.read_csv(ARCHIVO_25_26)

    # Descarta filas vacías que pueden quedar al exportar un CSV con pandas.
    temporada_24_25 = temporada_24_25.dropna(how="all").reset_index(drop=True)
    temporada_25_26 = temporada_25_26.dropna(how="all").reset_index(drop=True)

    exigir_columnas(
        temporada_24_25,
        [
            "fixture.id",
            "fixture.date",
            "teams.home.id",
            "teams.home.name",
            "teams.away.id",
            "teams.away.name",
            "goals.home",
            "goals.away",
        ],
        ARCHIVO_24_25.name,
    )
    exigir_columnas(
        temporada_25_26,
        ["date", "home_team", "away_team"],
        ARCHIVO_25_26.name,
    )

    # Acepta el archivo ya procesado por clean_data.py o el CSV original de Kaggle.
    tiene_goles_separados = {"home_goals", "away_goals"}.issubset(
        temporada_25_26.columns
    )
    if not tiene_goles_separados and "score" not in temporada_25_26.columns:
        raise ValueError(
            f"{ARCHIVO_25_26.name} debe contener home_goals/away_goals o score."
        )

    return temporada_24_25, temporada_25_26


def crear_mapa_de_equipos(temporada_24_25, temporada_25_26):
    """Reutiliza IDs de API 24/25 y asigna IDs internos a equipos nuevos."""
    equipos = {}
    nombres_por_equipo = defaultdict(set)

    # Usa como referencia los nombres e IDs oficiales del CSV de API-Football.
    for lado in ("home", "away"):
        columna_nombre = f"teams.{lado}.name"
        columna_id = f"teams.{lado}.id"

        for nombre, id_equipo in zip(
            temporada_24_25[columna_nombre], temporada_24_25[columna_id]
        ):
            if pd.isna(nombre) or pd.isna(id_equipo):
                raise ValueError("24/25 contiene un equipo sin nombre o sin ID.")

            nombre_original = str(nombre).strip()
            id_api = str(id_equipo).strip()
            clave = normalizar_nombre(nombre_original)

            # Un mismo nombre no debe apuntar a IDs distintos.
            if clave in equipos and equipos[clave]["team_id"] != id_api:
                raise ValueError(
                    f"El nombre {nombre_original!r} tiene más de un ID en 24/25."
                )

            # Un ID de API tampoco debe representar nombres distintos.
            for otra_clave, datos in equipos.items():
                if datos["team_id"] == id_api and otra_clave != clave:
                    raise ValueError(
                        f"El ID {id_api} aparece asociado a nombres distintos en 24/25."
                    )

            equipos[clave] = {
                "team_id": id_api,
                "canonical_team": nombre_original,
                "api_team_id": id_api,
                "id_origin": "API-Football 2024/25",
            }
            nombres_por_equipo[clave].add(nombre_original)

    # Recoge los nombres usados por Kaggle y detecta cuáles no están en 24/25.
    claves_nuevas = {}
    for lado in ("home", "away"):
        columna_nombre = f"{lado}_team"
        for nombre in temporada_25_26[columna_nombre].dropna().astype(str):
            nombre_original = nombre.strip()
            clave = normalizar_nombre(nombre_original)
            nombres_por_equipo[clave].add(nombre_original)

            if clave not in equipos:
                claves_nuevas.setdefault(clave, set()).add(nombre_original)

    # Crea IDs internos descriptivos y estables que no colisionan con IDs numéricos
    # de API-Football. El nombre normalizado hace que el ID se repita al regenerarlo.
    for clave in sorted(claves_nuevas):
        id_nuevo = "NEW_" + clave.replace(" ", "_").upper()
        nombre_canonico = sorted(claves_nuevas[clave])[0]

        if any(datos["team_id"] == id_nuevo for datos in equipos.values()):
            raise ValueError(f"El ID interno {id_nuevo} ya está en uso.")

        equipos[clave] = {
            "team_id": id_nuevo,
            "canonical_team": nombre_canonico,
            "api_team_id": "",
            "id_origin": "Asignado para 2025/26",
        }

    return equipos, nombres_por_equipo


def validar_goles(dataframe, contexto):
    """Comprueba que las columnas de goles sean enteros y no tengan vacíos."""
    for columna in ("home_goals", "away_goals"):
        dataframe[columna] = pd.to_numeric(dataframe[columna], errors="coerce")

    if dataframe[["home_goals", "away_goals"]].isna().any().any():
        raise ValueError(f"Hay goles vacíos o no numéricos en {contexto}.")

    dataframe["home_goals"] = dataframe["home_goals"].astype("int64")
    dataframe["away_goals"] = dataframe["away_goals"].astype("int64")
    return dataframe


def normalizar_24_25(temporada_24_25, equipos):
    """Renombra y ordena los datos de 24/25 con el esquema común."""
    fechas = pd.to_datetime(
        temporada_24_25["fixture.date"], errors="coerce", utc=True
    )
    if fechas.isna().any():
        raise ValueError("24/25 contiene fechas vacías o con formato no reconocido.")

    salida = pd.DataFrame(
        {
            "season": "2024/25",
            "fixture_id": temporada_24_25["fixture.id"].astype("string"),
            # Se conserva la fecha UTC en formato YYYY-MM-DD para igualar Kaggle.
            "date": fechas.dt.strftime("%Y-%m-%d"),
            "home_team_id": temporada_24_25["teams.home.id"].astype("string"),
            "home_team": temporada_24_25["teams.home.name"].astype("string").str.strip(),
            "away_team_id": temporada_24_25["teams.away.id"].astype("string"),
            "away_team": temporada_24_25["teams.away.name"].astype("string").str.strip(),
            "home_goals": temporada_24_25["goals.home"],
            "away_goals": temporada_24_25["goals.away"],
        }
    )

    # Comprueba que los IDs originales coincidan con el mapa maestro de equipos.
    for lado in ("home", "away"):
        columna_nombre = f"{lado}_team"
        columna_id = f"{lado}_team_id"
        ids_esperados = salida[columna_nombre].map(
            lambda nombre: equipos[normalizar_nombre(nombre)]["team_id"]
        )
        if not ids_esperados.astype("string").equals(salida[columna_id].astype("string")):
            raise ValueError(f"Los IDs del lado {lado} no coinciden con el mapa 24/25.")

    return validar_goles(salida, "24/25")[COLUMNAS_COMUNES]


def normalizar_25_26(temporada_25_26, equipos):
    """Convierte el marcador de Kaggle y asigna los IDs del mapa maestro."""
    if {"home_goals", "away_goals"}.issubset(temporada_25_26.columns):
        # clean_data.py ya separó los goles; aquí se fuerzan a valores numéricos.
        home_goals = pd.to_numeric(temporada_25_26["home_goals"], errors="coerce")
        away_goals = pd.to_numeric(temporada_25_26["away_goals"], errors="coerce")
    else:
        # El CSV original de Kaggle escribe el marcador con guion normal o largo.
        goles = temporada_25_26["score"].astype("string").str.extract(
            r"^\s*(\d+)\s*[–-]\s*(\d+)\s*$"
        )
        if goles.isna().any().any():
            raise ValueError("25/26 contiene algún marcador con formato no reconocido.")

        home_goals = pd.to_numeric(goles[0], errors="coerce")
        away_goals = pd.to_numeric(goles[1], errors="coerce")

    fechas = pd.to_datetime(
        temporada_25_26["date"], errors="coerce", utc=True
    )
    if fechas.isna().any():
        raise ValueError("25/26 contiene fechas vacías o con formato no reconocido.")

    # Convierte cada nombre de Kaggle al nombre canónico y al ID correspondiente.
    def datos_equipo(nombre):
        clave = normalizar_nombre(nombre)
        if clave not in equipos:
            raise ValueError(f"No se pudo asignar un ID al equipo {nombre!r}.")
        return equipos[clave]

    info_local = temporada_25_26["home_team"].map(datos_equipo)
    info_visitante = temporada_25_26["away_team"].map(datos_equipo)

    salida = pd.DataFrame(
        {
            "season": "2025/26",
            # Kaggle no proporciona el ID de fixture, por eso queda vacío.
            "fixture_id": pd.Series(pd.NA, index=temporada_25_26.index, dtype="string"),
            "date": fechas.dt.strftime("%Y-%m-%d"),
            "home_team_id": info_local.map(lambda info: info["team_id"]).astype("string"),
            "home_team": info_local.map(lambda info: info["canonical_team"]),
            "away_team_id": info_visitante.map(lambda info: info["team_id"]).astype("string"),
            "away_team": info_visitante.map(lambda info: info["canonical_team"]),
            "home_goals": home_goals,
            "away_goals": away_goals,
        }
    )

    return validar_goles(salida, "25/26")[COLUMNAS_COMUNES]


def crear_archivo_mapa(equipos, nombres_por_equipo):
    """Crea un archivo para revisar IDs, nombres canónicos y alias usados."""
    filas = []
    for clave, datos in equipos.items():
        filas.append(
            {
                "team_id": datos["team_id"],
                "canonical_team": datos["canonical_team"],
                "api_team_id": datos["api_team_id"],
                "id_origin": datos["id_origin"],
                "names_seen": " | ".join(sorted(nombres_por_equipo[clave])),
            }
        )

    return pd.DataFrame(filas).sort_values(
        ["id_origin", "canonical_team"], ignore_index=True
    )


def main():
    """Prepara las dos temporadas, las exporta y crea el histórico combinado."""
    # Lee los archivos de entrada y confirma que tengan el esquema esperado.
    temporada_24_25, temporada_25_26 = leer_archivos()

    # Construye IDs comunes a partir de los IDs de API y los nombres de Kaggle.
    equipos, nombres_por_equipo = crear_mapa_de_equipos(
        temporada_24_25, temporada_25_26
    )

    # Normaliza ambas temporadas con las mismas columnas y tipos de goles.
    partidos_24_25 = normalizar_24_25(temporada_24_25, equipos)
    partidos_25_26 = normalizar_25_26(temporada_25_26, equipos)

    # Une las temporadas ya normalizadas para facilitar el entrenamiento del modelo.
    partidos_combinados = pd.concat(
        [partidos_24_25, partidos_25_26], ignore_index=True
    )[COLUMNAS_COMUNES]

    # Guarda archivos nuevos sin sobrescribir los CSV limpios originales.
    partidos_24_25.to_csv(SALIDA_24_25, index=False, encoding="utf-8-sig")
    partidos_25_26.to_csv(SALIDA_25_26, index=False, encoding="utf-8-sig")
    partidos_combinados.to_csv(
        SALIDA_COMBINADA, index=False, encoding="utf-8-sig"
    )
    crear_archivo_mapa(equipos, nombres_por_equipo).to_csv(
        SALIDA_MAPA_EQUIPOS, index=False, encoding="utf-8-sig"
    )

    # Informa cuántos partidos y equipos quedaron preparados.
    print(f"24/25: {len(partidos_24_25)} partidos exportados a {SALIDA_24_25}")
    print(f"25/26: {len(partidos_25_26)} partidos exportados a {SALIDA_25_26}")
    print(f"Total: {len(partidos_combinados)} partidos en {SALIDA_COMBINADA}")
    print(f"Equipos en el mapa de IDs: {len(equipos)} ({SALIDA_MAPA_EQUIPOS})")


if __name__ == "__main__":
    main()
