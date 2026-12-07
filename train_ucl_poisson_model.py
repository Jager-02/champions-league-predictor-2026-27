"""Entrena una primera versión de goles esperados y probabilidades 1X2.

El script está comentado para explicar cada etapa:
1. Crear forma de últimos cinco partidos y Elo antes de cada juego.
2. Entrenar solo con 2024/25 y evaluar en 2025/26 en orden temporal.
3. Convertir los goles esperados en probabilidades de marcador y 1X2.
4. Comparar con una referencia simple y guardar métricas, predicciones,
   modelos finales y el estado Elo/forma para continuar en temporadas futuras.

La evaluación es walk-forward: para un partido de prueba se pueden usar los
resultados de partidos anteriores de 2025/26, porque ya se conocerían en esa
fecha. El modelo no se reentrena con la temporada de prueba.
"""

import json
import math
from collections import defaultdict, deque
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import chi2
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_poisson_deviance,
    mean_squared_error,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Rutas y parámetros iniciales
# ---------------------------------------------------------------------------

CARPETA_PROYECTO = Path(__file__).resolve().parent
CARPETA_PROCESADOS = CARPETA_PROYECTO / "data" / "processed"
CARPETA_MODELOS = CARPETA_PROYECTO / "models"

ARCHIVO_ENTRADA = (
    CARPETA_PROCESADOS / "ucl_partidos_2024_2026_con_jornada_estado.csv"
)
ARCHIVO_FEATURES = (
    CARPETA_PROCESADOS / "ucl_features_prepartido_2024_2026.csv"
)
ARCHIVO_PREDICCIONES = (
    CARPETA_PROCESADOS / "ucl_predicciones_holdout_2025_2026.csv"
)
ARCHIVO_METRICAS = (
    CARPETA_PROCESADOS / "ucl_metricas_holdout_2025_2026.json"
)
ARCHIVO_MODELO = CARPETA_MODELOS / "ucl_poisson_modelo_2024_2026.joblib"
ARCHIVO_ESTADO = CARPETA_MODELOS / "ucl_estado_elo_forma_2025_2026.json"

TEMPORADA_ENTRENAMIENTO = "2024/25"
TEMPORADA_PRUEBA = "2025/26"

# Elo parte de 1500 para todo equipo sin historial previo. K y la ventaja local
# son valores iniciales transparentes; luego pueden validarse con más temporadas.
ELO_INICIAL = 1500.0
ELO_K = 20.0
VENTAJA_LOCAL_ELO = 60.0

# Regularización L2 para limitar ajustes excesivos con solo 144 partidos de train.
ALPHA_POISSON = 1.0
MAX_ITER_POISSON = 2000

# Los resultados 1X2 siempre usan el mismo orden de probabilidades.
CLASES_1X2 = ["H", "D", "A"]
NOMBRE_CLASE = {
    "H": "home_win",
    "D": "draw",
    "A": "away_win",
}

# Las IDs sirven para unir historiales; las variables predictoras son estadísticas.
FEATURE_COLUMNS = [
    "home_gf_avg_l5",
    "home_ga_avg_l5",
    "away_gf_avg_l5",
    "away_ga_avg_l5",
    "home_history_count",
    "away_history_count",
    "elo_diff_home_adv",
    "elo_mean_pre",
]


def exigir(condicion, mensaje):
    """Interrumpe el proceso si una condición importante no se cumple."""
    if not condicion:
        raise ValueError(mensaje)


def leer_y_validar_partidos():
    """Carga el CSV histórico y revisa sus condiciones básicas."""
    exigir(ARCHIVO_ENTRADA.exists(), f"No existe el archivo {ARCHIVO_ENTRADA}.")

    partidos = pd.read_csv(
        ARCHIVO_ENTRADA,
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

    columnas = {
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
    }
    faltantes = columnas.difference(partidos.columns)
    exigir(not faltantes, f"Faltan columnas requeridas: {sorted(faltantes)}.")
    exigir(len(partidos) == 288, f"Se esperaban 288 filas; hay {len(partidos)}.")
    exigir(
        partidos["match_key"].notna().all() and partidos["match_key"].is_unique,
        "match_key debe estar completo y ser único.",
    )
    exigir(
        partidos["status"].eq("FINISHED").all(),
        "El conjunto de entrenamiento debe incluir solo partidos finalizados.",
    )

    # Parsear a fecha permite ordenar y agrupar cada día. No se inventan horas.
    partidos["date"] = pd.to_datetime(partidos["date"], errors="raise").dt.normalize()

    # Los goles son objetivos de entrenamiento; se validan como conteos enteros.
    for columna in ("home_goals", "away_goals"):
        partidos[columna] = pd.to_numeric(partidos[columna], errors="raise")
        exigir(partidos[columna].notna().all(), f"Hay valores vacíos en {columna}.")
        exigir(
            partidos[columna].ge(0).all()
            and partidos[columna].mod(1).eq(0).all(),
            f"{columna} debe contener enteros no negativos.",
        )
        partidos[columna] = partidos[columna].astype("int64")

    conteo_temporadas = partidos["season"].value_counts().to_dict()
    exigir(
        conteo_temporadas == {
            TEMPORADA_ENTRENAMIENTO: 144,
            TEMPORADA_PRUEBA: 144,
        },
        f"Cobertura inesperada por temporada: {conteo_temporadas}.",
    )

    # Comprueba que cada temporada conserve sus ocho jornadas de 18 juegos.
    for temporada, grupo in partidos.groupby("season"):
        jornadas = grupo["matchday"].value_counts().sort_index().to_dict()
        esperado = {jornada: 18 for jornada in range(1, 9)}
        exigir(
            jornadas == esperado,
            f"Jornadas inesperadas en {temporada}: {jornadas}.",
        )

    partidos = partidos.sort_values(
        ["date", "season", "matchday", "match_key"], kind="stable"
    ).reset_index(drop=True)
    return partidos


def promedio(historial, campo):
    """Promedia los valores previos disponibles; sin historial devuelve NaN."""
    if not historial:
        # La ausencia de partidos previos no equivale a cero goles.
        return float("nan")
    return sum(registro[campo] for registro in historial) / len(historial)


def calcular_variables_prepartido(partidos):
    """Crea forma L5 y Elo prepartido usando solo información pasada."""
    historial = defaultdict(lambda: deque(maxlen=5))
    elo = defaultdict(lambda: ELO_INICIAL)
    registros_features = []

    # La tabla conserva fecha, no hora. Por eso todos los partidos de un mismo
    # día reciben variables calculadas antes de incorporar cualquier resultado
    # de ese día.
    for fecha, juegos_del_dia in partidos.groupby("date", sort=True):
        juegos_del_dia = juegos_del_dia.sort_values("match_key", kind="stable")
        equipos_del_dia = list(juegos_del_dia["home_team_id"]) + list(
            juegos_del_dia["away_team_id"]
        )
        exigir(
            len(equipos_del_dia) == len(set(equipos_del_dia)),
            f"Un equipo aparece en más de un partido el mismo día: {fecha.date()}.",
        )

        features_del_dia = []
        datos_para_actualizar = []

        # Primera pasada del día: solo se leen historiales y Elo previos.
        for juego in juegos_del_dia.itertuples(index=False):
            historial_local = list(historial[juego.home_team_id])
            historial_visitante = list(historial[juego.away_team_id])
            elo_local_pre = float(elo[juego.home_team_id])
            elo_visitante_pre = float(elo[juego.away_team_id])

            features_del_dia.append(
                {
                    "match_key": juego.match_key,
                    "home_gf_avg_l5": promedio(historial_local, "gf"),
                    "home_ga_avg_l5": promedio(historial_local, "ga"),
                    "away_gf_avg_l5": promedio(historial_visitante, "gf"),
                    "away_ga_avg_l5": promedio(historial_visitante, "ga"),
                    "home_history_count": len(historial_local),
                    "away_history_count": len(historial_visitante),
                    "elo_home_pre": elo_local_pre,
                    "elo_away_pre": elo_visitante_pre,
                    # Diferencia desde la perspectiva del local. La ventaja de
                    # casa se fija antes del partido y no usa su resultado.
                    "elo_diff_home_adv": (
                        elo_local_pre + VENTAJA_LOCAL_ELO - elo_visitante_pre
                    ),
                    "elo_mean_pre": (
                        elo_local_pre + elo_visitante_pre
                    ) / 2.0,
                    "feature_as_of_date": fecha.strftime("%Y-%m-%d"),
                }
            )
            datos_para_actualizar.append(
                (juego, elo_local_pre, elo_visitante_pre)
            )

        registros_features.extend(features_del_dia)

        # Segunda pasada del día: los marcadores ya se pueden añadir al
        # historial, porque las variables de todos los juegos del día quedaron
        # calculadas. Los últimos cinco son partidos anteriores de Champions,
        # incluso si ocurrieron en la temporada previa.
        for juego, elo_local_pre, elo_visitante_pre in datos_para_actualizar:
            goles_local = int(juego.home_goals)
            goles_visitante = int(juego.away_goals)

            historial[juego.home_team_id].append(
                {
                    "gf": goles_local,
                    "ga": goles_visitante,
                    "date": fecha.strftime("%Y-%m-%d"),
                }
            )
            historial[juego.away_team_id].append(
                {
                    "gf": goles_visitante,
                    "ga": goles_local,
                    "date": fecha.strftime("%Y-%m-%d"),
                }
            )

            # Actualización Elo estándar después del resultado:
            # E_local = 1 / (1 + 10 ^ ((E_visitante - (E_local + HFA))/400)).
            if goles_local > goles_visitante:
                resultado_real_local = 1.0
            elif goles_local == goles_visitante:
                resultado_real_local = 0.5
            else:
                resultado_real_local = 0.0

            expectativa_local = 1.0 / (
                1.0
                + 10.0
                ** (
                    (
                        elo_visitante_pre
                        - (elo_local_pre + VENTAJA_LOCAL_ELO)
                    )
                    / 400.0
                )
            )
            cambio = ELO_K * (resultado_real_local - expectativa_local)

            # Se parte de las calificaciones prepartido guardadas para que la
            # actualización no cambie las variables de otros juegos del día.
            elo[juego.home_team_id] = elo_local_pre + cambio
            elo[juego.away_team_id] = elo_visitante_pre - cambio

    tabla_features = pd.DataFrame(registros_features)
    resultado = partidos.merge(
        tabla_features,
        on="match_key",
        how="left",
        validate="one_to_one",
    )

    exigir(
        len(resultado) == len(partidos),
        "La unión de variables cambió la cantidad de partidos.",
    )
    exigir(
        resultado["feature_as_of_date"].eq(
            resultado["date"].dt.strftime("%Y-%m-%d")
        ).all(),
        "Alguna variable quedó asociada a una fecha incorrecta.",
    )

    # El resultado 1X2 es una etiqueta a predecir, nunca una entrada del modelo.
    condiciones = [
        resultado["home_goals"] > resultado["away_goals"],
        resultado["home_goals"] == resultado["away_goals"],
        resultado["home_goals"] < resultado["away_goals"],
    ]
    resultado["result_1x2"] = np.select(
        condiciones, CLASES_1X2, default="UNKNOWN"
    )
    exigir(
        resultado["result_1x2"].isin(CLASES_1X2).all(),
        "No se pudo calcular alguna etiqueta 1X2.",
    )

    # Guarda las fechas como ISO legible en los CSV.
    resultado["date"] = resultado["date"].dt.strftime("%Y-%m-%d")
    return resultado, elo, historial


def crear_modelo_poisson():
    """Crea el preprocesamiento y el modelo en un único Pipeline."""
    return Pipeline(
        steps=[
            # La forma es NaN cuando no hay partidos previos. La mediana se
            # aprende solamente con el conjunto de entrenamiento; add_indicator
            # añade una señal explícita de que faltaba historial.
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            # La escala evita que Elo domine solo por su rango numérico.
            ("scaler", StandardScaler()),
            # Poisson modela objetivos que son conteos: goles del equipo.
            (
                "poisson",
                PoissonRegressor(
                    alpha=ALPHA_POISSON,
                    max_iter=MAX_ITER_POISSON,
                ),
            ),
        ]
    )


def poisson_pmf_hasta(media, max_goles):
    """Devuelve P(G=k) para k=0..max_goles usando una recursión estable."""
    media = max(float(media), 1e-9)
    probabilidades = np.zeros(max_goles + 1, dtype=float)
    probabilidades[0] = math.exp(-media)
    for goles in range(1, max_goles + 1):
        probabilidades[goles] = (
            probabilidades[goles - 1] * media / goles
        )

    # El límite de goles deja una cola muy pequeña; se normaliza la cuadrícula
    # para que las probabilidades de marcador sumen 1.
    total = probabilidades.sum()
    if total <= 0:
        raise ValueError("No se pudo calcular la distribución Poisson.")
    return probabilidades / total


def probabilidades_marcador(media_local, media_visitante):
    """Combina dos distribuciones de goles y obtiene las probabilidades 1X2."""
    media_maxima = max(float(media_local), float(media_visitante))
    max_goles = min(
        50,
        max(10, int(math.ceil(media_maxima + 8 * math.sqrt(media_maxima) + 5))),
    )
    p_goles_local = poisson_pmf_hasta(media_local, max_goles)
    p_goles_visitante = poisson_pmf_hasta(media_visitante, max_goles)

    # Supuesto inicial: goles de local y visitante independientes una vez
    # condicionados a las variables del partido.
    matriz_marcadores = np.outer(p_goles_local, p_goles_visitante)
    matriz_marcadores = matriz_marcadores / matriz_marcadores.sum()

    # Las filas son goles locales y las columnas goles visitantes.
    p_local = float(np.tril(matriz_marcadores, k=-1).sum())
    p_empate = float(np.trace(matriz_marcadores))
    p_visitante = float(np.triu(matriz_marcadores, k=1).sum())

    indice_marcador = np.unravel_index(
        int(np.argmax(matriz_marcadores)), matriz_marcadores.shape
    )
    marcador_mas_probable = f"{indice_marcador[0]}-{indice_marcador[1]}"

    probabilidades_1x2 = np.array(
        [p_local, p_empate, p_visitante], dtype=float
    )
    probabilidades_1x2 = probabilidades_1x2 / probabilidades_1x2.sum()
    return probabilidades_1x2, marcador_mas_probable


def calcular_predicciones(media_local, media_visitante):
    """Calcula goles esperados, marcador modal y probabilidades 1X2."""
    matrices_1x2 = []
    marcadores = []
    for local, visitante in zip(media_local, media_visitante):
        probabilidades, marcador = probabilidades_marcador(local, visitante)
        matrices_1x2.append(probabilidades)
        marcadores.append(marcador)
    return np.vstack(matrices_1x2), marcadores


def chi_cuadrado_agregado(resultados_reales, probabilidades):
    """Compara frecuencias 1X2 observadas con esperadas, de forma agregada.

    Como cada partido puede tener probabilidades distintas, usa la matriz de
    covarianza de resultados categóricos independientes (distribución
    Poisson-multinomial). El p-value es una aproximación asintótica y este
    diagnóstico NO mide aciertos partido por partido ni certeza del modelo.
    """
    codigos = {clase: indice for indice, clase in enumerate(CLASES_1X2)}
    observados = np.zeros(3, dtype=float)
    for resultado in resultados_reales:
        observados[codigos[resultado]] += 1.0

    esperados = probabilidades.sum(axis=0)
    covarianza = np.zeros((3, 3), dtype=float)
    for fila in probabilidades:
        covarianza += np.diag(fila) - np.outer(fila, fila)

    diferencia = observados - esperados
    grados_libertad = int(np.linalg.matrix_rank(covarianza))
    if grados_libertad == 0:
        return {
            "statistic": None,
            "degrees_of_freedom": 0,
            "p_value_approx": None,
            "observed_counts": dict(zip(CLASES_1X2, observados.tolist())),
            "expected_counts": dict(zip(CLASES_1X2, esperados.tolist())),
        }

    estadistico = float(
        diferencia.T @ np.linalg.pinv(covarianza) @ diferencia
    )
    p_value = float(chi2.sf(estadistico, df=grados_libertad))
    return {
        "statistic": estadistico,
        "degrees_of_freedom": grados_libertad,
        "p_value_approx": p_value,
        "observed_counts": dict(zip(CLASES_1X2, observados.tolist())),
        "expected_counts": dict(zip(CLASES_1X2, esperados.tolist())),
        "interpretation": (
            "Prueba agregada de calibración de frecuencias. No es la "
            "probabilidad de que el modelo sea correcto ni una métrica "
            "de precisión por partido."
        ),
    }


def evaluar_pronosticos(nombre, datos, media_local, media_visitante):
    """Calcula métricas de goles, resultado 1X2 y probabilidades."""
    p_1x2, marcadores_mas_probables = calcular_predicciones(
        media_local, media_visitante
    )
    predicciones_1x2 = [
        CLASES_1X2[indice] for indice in np.argmax(p_1x2, axis=1)
    ]
    resultados_reales = datos["result_1x2"].astype(str).tolist()
    goles_locales = datos["home_goals"].to_numpy(dtype=float)
    goles_visitantes = datos["away_goals"].to_numpy(dtype=float)
    media_local = np.maximum(np.asarray(media_local, dtype=float), 1e-9)
    media_visitante = np.maximum(np.asarray(media_visitante, dtype=float), 1e-9)

    score_real = [
        f"{int(local)}-{int(visitante)}"
        for local, visitante in zip(goles_locales, goles_visitantes)
    ]
    conteo_observado = {
        clase: int(resultados_reales.count(clase)) for clase in CLASES_1X2
    }

    metricas = {
        "n_matches": int(len(datos)),
        "goals": {
            "home_mae": float(mean_absolute_error(goles_locales, media_local)),
            "away_mae": float(
                mean_absolute_error(goles_visitantes, media_visitante)
            ),
            "home_rmse": float(
                math.sqrt(mean_squared_error(goles_locales, media_local))
            ),
            "away_rmse": float(
                math.sqrt(
                    mean_squared_error(goles_visitantes, media_visitante)
                )
            ),
            "home_poisson_deviance": float(
                mean_poisson_deviance(goles_locales, media_local)
            ),
            "away_poisson_deviance": float(
                mean_poisson_deviance(goles_visitantes, media_visitante)
            ),
        },
        "result_1x2": {
            "accuracy": float(
                accuracy_score(resultados_reales, predicciones_1x2)
            ),
            "precision_macro": float(
                precision_score(
                    resultados_reales,
                    predicciones_1x2,
                    labels=CLASES_1X2,
                    average="macro",
                    zero_division=0,
                )
            ),
            "recall_macro": float(
                recall_score(
                    resultados_reales,
                    predicciones_1x2,
                    labels=CLASES_1X2,
                    average="macro",
                    zero_division=0,
                )
            ),
            "f1_macro": float(
                f1_score(
                    resultados_reales,
                    predicciones_1x2,
                    labels=CLASES_1X2,
                    average="macro",
                    zero_division=0,
                )
            ),
            "log_loss": float(
                log_loss(
                    resultados_reales,
                    # scikit-learn ordena las clases lexicográficamente como
                    # A, D, H; reordena también las columnas de probabilidad.
                    p_1x2[:, [2, 1, 0]],
                    labels=["A", "D", "H"],
                )
            ),
            # Multiclase Brier: menor es mejor; se promedian las sumas de
            # errores cuadrados de las tres probabilidades por partido.
            "brier_score": float(
                np.mean(
                    np.sum(
                        (
                            p_1x2
                            - np.eye(3)[
                                [CLASES_1X2.index(x) for x in resultados_reales]
                            ]
                        )
                        ** 2,
                        axis=1,
                    )
                )
            ),
            "most_likely_exact_score_accuracy": float(
                np.mean(
                    [
                        predicho == real
                        for predicho, real in zip(
                            marcadores_mas_probables, score_real
                        )
                    ]
                )
            ),
            "observed_class_counts": conteo_observado,
            "confusion_matrix_H_D_A": confusion_matrix(
                resultados_reales,
                predicciones_1x2,
                labels=CLASES_1X2,
            ).tolist(),
            "chi_square_aggregate": chi_cuadrado_agregado(
                resultados_reales, p_1x2
            ),
        },
    }

    pronosticos = pd.DataFrame(
        {
            "home_goals_expected": media_local,
            "away_goals_expected": media_visitante,
            "most_likely_score": marcadores_mas_probables,
            "p_home_win": p_1x2[:, 0],
            "p_draw": p_1x2[:, 1],
            "p_away_win": p_1x2[:, 2],
            "predicted_1x2": predicciones_1x2,
        },
        index=datos.index,
    )
    return metricas, pronosticos


def crear_pipeline_y_entrenar(datos, etiqueta_goles):
    """Ajusta un modelo Poisson; el pipeline aprende imputación/escala en train."""
    modelo = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            (
                "poisson",
                PoissonRegressor(
                    alpha=ALPHA_POISSON,
                    max_iter=MAX_ITER_POISSON,
                ),
            ),
        ]
    )
    modelo.fit(
        datos[FEATURE_COLUMNS],
        datos[etiqueta_goles],
    )
    return modelo


def guardar_estado_final(elo, historial, fecha_final):
    """Guarda ratings e historiales recientes para preparar la siguiente temporada."""
    estado = {
        "as_of_date": fecha_final,
        "elo_parameters": {
            "initial_rating": ELO_INICIAL,
            "k_factor": ELO_K,
            "home_advantage_points": VENTAJA_LOCAL_ELO,
        },
        "ratings": {
            equipo: round(float(rating), 6)
            for equipo, rating in sorted(elo.items())
        },
        "last5_ucl_history": {
            equipo: list(registros)
            for equipo, registros in sorted(historial.items())
        },
    }
    with ARCHIVO_ESTADO.open("w", encoding="utf-8") as archivo:
        json.dump(estado, archivo, ensure_ascii=False, indent=2)


def main():
    """Prepara variables, evalúa un holdout temporal y entrena el modelo final."""
    partidos = leer_y_validar_partidos()
    datos, elo_final, historial_final = calcular_variables_prepartido(partidos)

    # La tabla de features conserva los objetivos para auditar cada fila. Al
    # entrenar, FEATURE_COLUMNS es la lista cerrada de entradas; goles y 1X2
    # nunca entran como predictores del mismo partido.
    CARPETA_PROCESADOS.mkdir(parents=True, exist_ok=True)
    columnas_features = [
        "season",
        "fixture_id",
        "match_key",
        "date",
        "matchday",
        "home_team_id",
        "home_team",
        "away_team_id",
        "away_team",
        *FEATURE_COLUMNS,
        "elo_home_pre",
        "elo_away_pre",
        "feature_as_of_date",
        "home_goals",
        "away_goals",
        "result_1x2",
        "status",
    ]
    datos[columnas_features].to_csv(
        ARCHIVO_FEATURES,
        index=False,
        encoding="utf-8",
        na_rep="",
    )

    # Holdout temporal: todo 24/25 para entrenar, todo 25/26 para evaluar.
    entrenamiento = datos.loc[
        datos["season"].eq(TEMPORADA_ENTRENAMIENTO)
    ].copy()
    prueba = datos.loc[datos["season"].eq(TEMPORADA_PRUEBA)].copy()
    exigir(len(entrenamiento) == 144, "Train debe contener 144 partidos.")
    exigir(len(prueba) == 144, "Test debe contener 144 partidos.")

    modelo_goles_local = crear_pipeline_y_entrenar(
        entrenamiento, "home_goals"
    )
    modelo_goles_visitante = crear_pipeline_y_entrenar(
        entrenamiento, "away_goals"
    )

    media_local_modelo = np.maximum(
        modelo_goles_local.predict(prueba[FEATURE_COLUMNS]), 1e-9
    )
    media_visitante_modelo = np.maximum(
        modelo_goles_visitante.predict(prueba[FEATURE_COLUMNS]), 1e-9
    )
    metricas_modelo, predicciones_modelo = evaluar_pronosticos(
        "poisson_features",
        prueba,
        media_local_modelo,
        media_visitante_modelo,
    )

    # Baseline sencillo: siempre pronostica las medias de goles de 24/25.
    # El modelo con features debe compararse con esta referencia, no solo con 0.
    media_local_baseline = np.full(
        len(prueba), entrenamiento["home_goals"].mean(), dtype=float
    )
    media_visitante_baseline = np.full(
        len(prueba), entrenamiento["away_goals"].mean(), dtype=float
    )
    metricas_baseline, predicciones_baseline = evaluar_pronosticos(
        "baseline_media_24_25",
        prueba,
        media_local_baseline,
        media_visitante_baseline,
    )

    # Une las predicciones del holdout a la fila del partido para facilitar la
    # revisión de casos individuales.
    base_pred = prueba[
        [
            "season",
            "fixture_id",
            "match_key",
            "date",
            "matchday",
            "home_team",
            "away_team",
            "home_goals",
            "away_goals",
            "result_1x2",
        ]
    ].copy()
    base_pred = base_pred.join(predicciones_modelo)
    base_pred = base_pred.join(
        predicciones_baseline.add_prefix("baseline_")
    )
    base_pred.to_csv(
        ARCHIVO_PREDICCIONES,
        index=False,
        encoding="utf-8",
        na_rep="",
    )

    # Guarda también un modelo de uso futuro, reajustado tras la evaluación con
    # las dos temporadas históricas completas. Las métricas de holdout anteriores
    # siguen correspondiendo al modelo entrenado solo con 24/25.
    modelo_final_local = crear_pipeline_y_entrenar(datos, "home_goals")
    modelo_final_visitante = crear_pipeline_y_entrenar(datos, "away_goals")
    CARPETA_MODELOS.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "home_goals_model": modelo_final_local,
            "away_goals_model": modelo_final_visitante,
            "feature_columns": FEATURE_COLUMNS,
            "training_seasons": [TEMPORADA_ENTRENAMIENTO, TEMPORADA_PRUEBA],
            "goal_distribution": "independent Poisson, truncated and normalized",
            "elo_parameters": {
                "initial_rating": ELO_INICIAL,
                "k_factor": ELO_K,
                "home_advantage_points": VENTAJA_LOCAL_ELO,
            },
            "sklearn_version": sklearn.__version__,
        },
        ARCHIVO_MODELO,
    )

    # Métricas para una lectura rápida; el chi-cuadrado queda claramente
    # etiquetado como diagnóstico agregado y aproximado.
    informe = {
        "evaluation_design": {
            "train_season": TEMPORADA_ENTRENAMIENTO,
            "test_season": TEMPORADA_PRUEBA,
            "train_matches": int(len(entrenamiento)),
            "test_matches": int(len(prueba)),
            "test_mode": (
                "Walk-forward por fecha: se actualizan forma y Elo con "
                "resultados previos de test; el modelo no se reentrena."
            ),
        },
        "features": FEATURE_COLUMNS,
        "elo": {
            "initial_rating": ELO_INICIAL,
            "k_factor": ELO_K,
            "home_advantage_points": VENTAJA_LOCAL_ELO,
            "season_transition": (
                "Ratings e historiales de 24/25 se conservan al comenzar "
                "25/26; equipos nuevos inician en 1500 y sin forma previa."
            ),
        },
        "model": {
            "type": "Two regularized Poisson regressions for home and away goals",
            "alpha": ALPHA_POISSON,
            "metrics": metricas_modelo,
        },
        "baseline": {
            "type": "Constant home/away mean goals from 24/25",
            "metrics": metricas_baseline,
        },
        "notes": [
            "Only 144 matches are used to fit the holdout model; results are preliminary.",
            "1X2 probabilities are derived by summing independent-Poisson score probabilities.",
            "The aggregate chi-square is not per-match accuracy or probability that the model is correct.",
            "Domestic-league rest and fatigue are not included.",
        ],
    }
    with ARCHIVO_METRICAS.open("w", encoding="utf-8") as archivo:
        json.dump(informe, archivo, ensure_ascii=False, indent=2)

    fecha_final = datos["date"].max()
    guardar_estado_final(
        elo_final,
        historial_final,
        fecha_final,
    )

    # Resumen de la ejecución para verificar cobertura y rendimiento general.
    print(f"Features: {ARCHIVO_FEATURES}")
    print(f"Predicciones de prueba: {ARCHIVO_PREDICCIONES}")
    print(f"Métricas: {ARCHIVO_METRICAS}")
    print(f"Modelo final: {ARCHIVO_MODELO}")
    print(f"Estado final de Elo/forma: {ARCHIVO_ESTADO}")
    print(f"Train: {len(entrenamiento)} partidos ({TEMPORADA_ENTRENAMIENTO})")
    print(f"Test: {len(prueba)} partidos ({TEMPORADA_PRUEBA})")
    print(
        "Train model 1X2: "
        f"accuracy={metricas_modelo['result_1x2']['accuracy']:.3f}, "
        f"macro-F1={metricas_modelo['result_1x2']['f1_macro']:.3f}, "
        f"log-loss={metricas_modelo['result_1x2']['log_loss']:.3f}, "
        f"Brier={metricas_modelo['result_1x2']['brier_score']:.3f}"
    )
    print(
        "Baseline 1X2: "
        f"accuracy={metricas_baseline['result_1x2']['accuracy']:.3f}, "
        f"macro-F1={metricas_baseline['result_1x2']['f1_macro']:.3f}, "
        f"log-loss={metricas_baseline['result_1x2']['log_loss']:.3f}, "
        f"Brier={metricas_baseline['result_1x2']['brier_score']:.3f}"
    )
    chi_diagnostic = metricas_modelo["result_1x2"]["chi_square_aggregate"]
    print(
        "Chi-cuadrado agregado aproximado: "
        f"X2={chi_diagnostic['statistic']:.3f}, "
        f"gl={chi_diagnostic['degrees_of_freedom']}, "
        f"p={chi_diagnostic['p_value_approx']:.3f}"
    )
    print(
        "MAE de goles esperado/real: "
        f"local={metricas_modelo['goals']['home_mae']:.3f}, "
        f"visitante={metricas_modelo['goals']['away_mae']:.3f}"
    )


if __name__ == "__main__":
    main()
