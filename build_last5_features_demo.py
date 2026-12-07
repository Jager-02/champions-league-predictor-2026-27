"""Demuestra cómo calcular forma de los últimos cinco partidos de Champions.

Este archivo está pensado para estudiar la lógica antes de integrarla al
proyecto. Cuando se ejecute, lee la tabla enriquecida, calcula cuatro
promedios de forma y guarda una salida de demostración separada. No entrena
ningún modelo ni modifica el CSV de entrada.
"""

from collections import defaultdict, deque
from pathlib import Path

import pandas as pd


# La raíz se basa en la ubicación de este script, no en la carpeta desde la que
# se ejecute en la terminal.
CARPETA_PROYECTO = Path(__file__).resolve().parent
CARPETA_PROCESADOS = CARPETA_PROYECTO / "data" / "processed"

# La entrada ya contiene las temporadas, los IDs comunes, la jornada y el
# estado. Es la versión enriquecida creada en el paso anterior.
ARCHIVO_ENTRADA = (
    CARPETA_PROCESADOS / "ucl_partidos_2024_2026_con_jornada_estado.csv"
)

# Si el usuario ejecuta este ejemplo, se crea un archivo separado. El dataset
# original queda intacto y el sufijo demo distingue esta salida.
ARCHIVO_SALIDA = (
    CARPETA_PROCESADOS / "ucl_partidos_2024_2026_forma_l5_demo.csv"
)

# Estas columnas describen cada partido. Los goles actuales se usarán después
# para actualizar el historial, pero nunca para calcular la forma de ese mismo
# partido.
COLUMNAS_REQUERIDAS = {
    "match_key",
    "date",
    "season",
    "matchday",
    "home_team_id",
    "away_team_id",
    "home_team",
    "away_team",
    "home_goals",
    "away_goals",
    "status",
}


def leer_partidos():
    """Lee y valida la tabla antes de construir las variables."""
    if not ARCHIVO_ENTRADA.exists():
        raise FileNotFoundError(
            f"No se encontró la entrada: {ARCHIVO_ENTRADA}. "
            "Primero debe existir el CSV enriquecido de la fase 3."
        )

    # Se leen las claves como texto: un ID identifica un equipo o partido, no
    # es una cantidad matemática.
    partidos = pd.read_csv(
        ARCHIVO_ENTRADA,
        encoding="utf-8-sig",
        dtype={
            "match_key": "string",
            "season": "string",
            "home_team_id": "string",
            "away_team_id": "string",
        },
    )

    # Avisa enseguida si cambió el esquema o falta un campo que la lógica usa.
    faltantes = COLUMNAS_REQUERIDAS.difference(partidos.columns)
    if faltantes:
        raise ValueError(f"Faltan columnas requeridas: {sorted(faltantes)}")

    if partidos["match_key"].isna().any() or not partidos["match_key"].is_unique:
        raise ValueError("match_key debe estar completo y ser único por partido.")

    # Las variables históricas solo se actualizan con partidos ya finalizados.
    if not partidos["status"].eq("FINISHED").all():
        raise ValueError("La entrada debe contener solo partidos FINISHED.")

    # Convierte las fechas para ordenarlas cronológicamente. Como el archivo
    # conserva fechas sin hora, más adelante se procesará cada día en bloque.
    partidos["date"] = pd.to_datetime(partidos["date"], errors="raise").dt.normalize()

    # Asegura que los marcadores sean números enteros y no tengan vacíos.
    for columna in ("home_goals", "away_goals"):
        partidos[columna] = pd.to_numeric(partidos[columna], errors="raise")
        if partidos[columna].isna().any():
            raise ValueError(f"La columna {columna} tiene goles vacíos.")
        if not partidos[columna].mod(1).eq(0).all():
            raise ValueError(f"La columna {columna} debe contener goles enteros.")
        partidos[columna] = partidos[columna].astype("int64")

    # Orden estable: la fecha define qué partidos son anteriores. Jornada y
    # match_key solo hacen reproducible la salida dentro del mismo día.
    return partidos.sort_values(
        ["date", "matchday", "match_key"], kind="stable"
    ).reset_index(drop=True)


def promedio_goles(historial, campo):
    """Calcula el promedio disponible; si no hay historial, devuelve NaN."""
    if not historial:
        # NaN significa que no hay historial conocido; no equivale a cero goles.
        return float("nan")
    return sum(partido[campo] for partido in historial) / len(historial)


def calcular_forma(partidos):
    """Calcula promedios previos sin usar resultados de la fecha actual."""
    # Cada equipo conserva como máximo sus cinco partidos europeos más
    # recientes. Cada registro guarda goles a favor y en contra desde la
    # perspectiva de ese equipo.
    historial_por_equipo = defaultdict(lambda: deque(maxlen=5))
    variables = []

    # Procesa un día completo cada vez. La tabla solo trae fecha, no hora de
    # inicio; por eso ningún partido del mismo día debe alimentar a otro.
    for fecha, partidos_del_dia in partidos.groupby("date", sort=True):
        variables_del_dia = []

        # Primera pasada: toma una foto del historial anterior y calcula las
        # variables para cada partido de la fecha. Aquí todavía no se agrega
        # ningún marcador de esa fecha al historial.
        for partido in partidos_del_dia.itertuples(index=False):
            historial_local = list(historial_por_equipo[partido.home_team_id])
            historial_visitante = list(
                historial_por_equipo[partido.away_team_id]
            )

            variables_del_dia.append(
                {
                    "match_key": partido.match_key,
                    "home_gf_avg_l5": promedio_goles(historial_local, "gf"),
                    "home_ga_avg_l5": promedio_goles(historial_local, "ga"),
                    "away_gf_avg_l5": promedio_goles(
                        historial_visitante, "gf"
                    ),
                    "away_ga_avg_l5": promedio_goles(
                        historial_visitante, "ga"
                    ),
                    # Aclara si el promedio usa cinco juegos o menos. En las
                    # primeras jornadas puede ser 0, 1, 2, etc.
                    "home_history_count": len(historial_local),
                    "away_history_count": len(historial_visitante),
                }
            )

        # Segunda pasada: solo después de calcular TODAS las variables del día
        # se anexan sus resultados. Así, un marcador de hoy no se filtra en
        # las variables de otro partido que también se juega hoy.
        for partido in partidos_del_dia.itertuples(index=False):
            historial_por_equipo[partido.home_team_id].append(
                {
                    "gf": int(partido.home_goals),
                    "ga": int(partido.away_goals),
                }
            )
            historial_por_equipo[partido.away_team_id].append(
                {
                    "gf": int(partido.away_goals),
                    "ga": int(partido.home_goals),
                }
            )

        variables.extend(variables_del_dia)

    # Une las variables por match_key para conservar la identidad correcta de
    # cada fila. No se empareja por número u orden de fila.
    tabla_variables = pd.DataFrame(variables)
    resultado = partidos.merge(
        tabla_variables,
        on="match_key",
        how="left",
        validate="one_to_one",
    )

    # Devuelve la fecha a YYYY-MM-DD para que el CSV conserve su formato legible.
    resultado["date"] = resultado["date"].dt.strftime("%Y-%m-%d")
    return resultado


def main():
    """Ejecuta la demostración y guarda una salida independiente."""
    partidos = leer_partidos()
    resultado = calcular_forma(partidos)

    # Comprobaciones sencillas para detectar una unión incompleta antes de guardar.
    if len(resultado) != len(partidos):
        raise ValueError("La cantidad de filas cambió al agregar las variables.")
    if resultado["home_history_count"].isna().any():
        raise ValueError("Hay conteos de historial local sin calcular.")
    if resultado["away_history_count"].isna().any():
        raise ValueError("Hay conteos de historial visitante sin calcular.")

    # Guarda una copia de demostración. No reemplaza el archivo enriquecido.
    resultado.to_csv(ARCHIVO_SALIDA, index=False, encoding="utf-8", na_rep="")

    columnas_de_revision = [
        "season",
        "date",
        "matchday",
        "home_team",
        "away_team",
        "home_history_count",
        "home_gf_avg_l5",
        "home_ga_avg_l5",
        "away_history_count",
        "away_gf_avg_l5",
        "away_ga_avg_l5",
    ]
    print(f"Archivo de demostración: {ARCHIVO_SALIDA}")
    print(f"Filas: {len(resultado)}")
    print("Ejemplo de las primeras filas:")
    print(resultado[columnas_de_revision].head(12).to_string(index=False))


if __name__ == "__main__":
    main()
