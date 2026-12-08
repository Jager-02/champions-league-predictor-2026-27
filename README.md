# Predictor de Champions League 2026/27

Este proyecto estima los goles de los partidos pendientes de la fase de liga y la probabilidad de que cada equipo termine entre los ocho primeros. Las eliminatorias y la predicción del campeón están fuera del alcance actual.

## Estado y corte de datos

La última actualización ejecutada usó el corte local UEFA descargado el 7 de diciembre de 2026. El último partido finalizado de ese corte fue el 25 de noviembre de 2026: 90 partidos jugados, 54 pendientes y 36 equipos. Cada equipo tenía cinco partidos finalizados y tres pendientes.

El proceso actual reutiliza datos locales por defecto. No necesita la clave de API-Football para recalcular predicciones. El modelo guardado se entrenó con 288 partidos: 144 de 2024/25 y 144 de 2025/26. Las variables incluyen goles a favor/en contra en los últimos cinco partidos y Elo prepartido.

## Ejecución en Windows PowerShell

El flujo usa Python 3 y las bibliotecas `pandas`, `numpy`, `scikit-learn`, `scipy`, `joblib` y `pyarrow`. Si se prepara un entorno nuevo, se pueden instalar así:

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install pandas numpy scikit-learn scipy joblib pyarrow
```

Desde la carpeta del proyecto, usa el entorno virtual existente:

```powershell
.\venv\Scripts\python.exe update_ucl_predictions.py
```

Sin opciones, el script usa los JSON UEFA guardados en `data/raw/uefa/`, reconstruye la tabla y las variables de la temporada vigente, genera predicciones por partido y ejecuta 10,000 simulaciones para estimar el top 8. No descarga datos de internet.

Para solicitar un refresco de los datos de 2026/27:

```powershell
.\venv\Scripts\python.exe update_ucl_predictions.py --refresh
```

El refresco pide solo fixtures y tabla de 2026/27 al servicio de datos usado por UEFA.com y guarda copias fechadas en `data/raw/uefa/snapshots/`. Ese servicio no es una API pública documentada y su disponibilidad puede cambiar. La cuota de API-Football no se usa en este flujo.

Se pueden cambiar el tamaño de la simulación y su semilla:

```powershell
.\venv\Scripts\python.exe update_ucl_predictions.py --simulaciones 2000 --semilla 12345
```

El valor predeterminado es 10,000 simulaciones con semilla `20261207`. Mantener la misma semilla y los mismos datos produce la misma corrida.

## Dashboard web con Streamlit

El dashboard `app.py` presenta las salidas guardadas en `outputs/` y las métricas históricas de `data/processed/`. No vuelve a entrenar el modelo, no ejecuta la simulación en cada visita y no necesita la clave de API-Football.

**Abrir la página:** [Predictor UCL 2026/27](https://ucl-predictor-2026-27.streamlit.app/).

Para correrlo localmente desde PowerShell:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\streamlit.exe run app.py
```

La página indica hasta qué fecha hay resultados y avisa si todavía aparecen partidos de hoy o de días anteriores como pendientes. Para actualizarla, ejecuta `update_ucl_predictions.py`, revisa los archivos que genera y súbelos al repositorio.

### Publicar en Streamlit Community Cloud

1. Inicia sesión en Streamlit Community Cloud con la cuenta que tiene acceso administrativo al repositorio de GitHub.
2. Elige **Create app** y selecciona `Jager-02/champions-league-predictor-2026-27`, la rama principal y `app.py` como archivo de entrada.
3. Despliega la aplicación. Streamlit instala las dependencias declaradas en `requirements.txt`.

El dashboard lee los archivos del repositorio. Si se publica en una aplicación pública, sus probabilidades y resultados también serán públicos. No agregues `.env`, claves de API ni otros secretos al repositorio o a los archivos de salida.

## Archivos principales

- `data/raw/uefa/`: respuestas originales de fixtures y tabla de UEFA, junto con metadatos de descarga.
- `data/processed/ucl_features_prepartido_2024_2026.csv`: 288 partidos históricos con variables prepartido.
- `data/processed/ucl_features_prepartido_2026_2027_pendientes.csv`: variables sin marcador para los partidos aún no jugados.
- `models/ucl_poisson_modelo_2024_2026.joblib`: dos regresiones Poisson, una para goles locales y otra para visitantes.
- `outputs/predicciones_partidos.csv`: salida vigente de la actualización, con goles esperados y probabilidades 1X2 por partido.
- `outputs/probabilidad_top8.csv`: salida vigente con puntos actuales y probabilidades de top 8 por equipo.
- `outputs/actualizacion_ucl_metadata.json`: corte de resultados, temporadas y cantidad de partidos de entrenamiento, semilla, cantidad de simulaciones y modo de datos.

Los archivos con sufijo `_2026_2027` son la corrida inicial de la fase 5. Después de una actualización, las salidas vigentes son los archivos genéricos `predicciones_partidos.csv` y `probabilidad_top8.csv`.

## Datos y controles

El actualizador conserva los JSON originales, filtra los fixtures a la fase de liga, normaliza los nombres con el mapa de IDs del proyecto y separa los partidos `FINISHED` de los `UPCOMING`. Las variables prepartido se recalculan en orden cronológico para evitar usar el resultado de un partido al predecirlo.

Antes de exportar, el proceso comprueba la coincidencia con la tabla UEFA, los IDs de los equipos, los fixtures duplicados, que los partidos futuros no tengan goles, que las probabilidades 1X2 sumen 100% y que las probabilidades top 8 estén en rango y sumen ocho plazas esperadas.

## Clave de API-Football

El actualizador normal no necesita una clave. El script legado `download_api_data.py` lee `API_FOOTBALL_KEY` desde un archivo local `.env` con este formato:

```text
API_FOOTBALL_KEY=TU_CLAVE
```

No copies la clave al README, a logs ni a archivos compartidos. `.gitignore` contiene una regla para excluir `.env`; revisa el estado de Git antes de publicar cambios para confirmar que la clave permanezca fuera del historial.

## Evaluación y limitaciones

La validación temporal entrenó con 2024/25 y evaluó en 2025/26: el modelo acertó el resultado 1X2 en 53.5% de 144 partidos, frente a 49.3% del baseline. El log loss fue 0.970 frente a 1.029 y el Brier score 0.574 frente a 0.621. La mejora es inicial y modesta; el modelo no eligió el empate como su resultado más probable en los partidos del holdout.

La simulación genera goles locales y visitantes con distribuciones Poisson independientes. Las medias de goles se calculan con las variables actuales y se mantienen fijas durante cada temporada simulada; Elo y forma no se actualizan con los resultados simulados. No se predicen tarjetas: el criterio disciplinario usa el dato oficial disponible al corte. El margen Monte Carlo cubre la variación por el número de simulaciones, no la incertidumbre del modelo o de los datos. Las probabilidades son estimaciones, no garantías.

El formato y el top 8 siguen el [artículo 17 del reglamento UEFA 2026/27](https://documents.uefa.com/r/Regulations-of-the-UEFA-Champions-League-2026/27/Article-17-Match-system-league-phase-Online?contentId=z80npkZwtB5MkmwVqnk6XA); los desempates siguen el [artículo 18](https://documents.uefa.com/r/Regulations-of-the-UEFA-Champions-League-2026/27/Article-18-Equality-of-points-league-phase-Online).
