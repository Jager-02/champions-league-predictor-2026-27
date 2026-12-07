# Plan de trabajo: predictor de Champions League en un día

**Duración:** 8 horas efectivas, más 1 hora de almuerzo.  
**Objetivo:** crear un MVP que estime resultados de partidos y la probabilidad de que cada equipo termine entre los ocho primeros de la fase de liga 2026/27.  
**Alcance futuro:** el pronóstico de eliminatorias y del campeón queda para una segunda fase, cuando se conozcan los clasificados y el cuadro.

La imagen compartida describe el proyecto. Este plan concreta la parte de fase de liga que se puede abordar en una jornada. El formato actual tiene 36 equipos, ocho partidos por equipo y los ocho primeros pasan directamente a octavos. [Reglamento UEFA, artículo 17](https://documents.uefa.com/r/Regulations-of-the-UEFA-Champions-League-2026/27/Article-17-Match-system-league-phase-Online?contentId=z80npkZwtB5MkmwVqnk6XA)

## Qué debe quedar listo al final del día

- Un notebook o script reproducible en Python.
- Respuestas originales de la API guardadas localmente para no descargarlas en cada ejecución.
- Historial normalizado de Champions 2025/26 y, si está disponible y se valida, 2024/25.
- Probabilidades de victoria local, empate y victoria visitante, además de goles esperados para cada partido pendiente.
- Probabilidad estimada de top 8 por equipo.
- CSV de predicciones y un README breve para repetir la actualización.
- Una nota de limitaciones: es un MVP con datos limitados, no una garantía de precisión.

## Preparación recomendada

Estas comprobaciones reducen el riesgo de perder horas en configuración:

1. Tener a mano una clave funcional de API-Football.
2. Descargar o ubicar el archivo de Kaggle de 2025/26 y comprobar si hay uno de 2024/25.
3. Tener Python y las librerías básicas listas: pandas, scikit-learn, requests y, para Parquet, pyarrow. Si falta una dependencia, usar CSV/JSON y evitar invertir demasiado tiempo en configurar extras.
4. Crear carpetas de datos brutos, procesados y salidas.
5. Guardar la clave en una variable de entorno o archivo local excluido del repositorio. No escribirla en el notebook, README o logs.

## Horario resumido

| Hora | Fase | Duración |
|---|---|---:|
| 09:00–09:30 | 0. Fijar alcance y comprobar accesos | 30 min |
| 09:30–10:30 | 1. Descargar y guardar datos de API-Football | 60 min |
| 10:30–11:30 | 2. Revisar Kaggle y alinear temporadas | 60 min |
| 11:30–12:45 | 3. Limpiar y preparar variables | 75 min |
| 12:45–13:45 | Almuerzo | 60 min |
| 13:45–15:15 | 4. Crear y evaluar el modelo inicial | 90 min |
| 15:15–16:30 | 5. Simular la fase de liga y calcular el top 8 | 75 min |
| 16:30–17:30 | 6. Crear actualización por jornada y exportar resultados | 60 min |
| 17:30–18:00 | 7. Revisar el MVP y documentar su ejecución | 30 min |

Las fases suman ocho horas efectivas. Si una fuente no está disponible, registrar el problema y seguir con la alternativa indicada, respetando los límites de tiempo.

---

## Fase 0 — Fijar alcance y comprobar accesos

**Horario:** 18:30–19:00  
**Resultado:** alcance acordado y confirmación de que se puede comenzar.

### Instrucciones

1. Fijar el objetivo: resultados y top 8 de la fase de liga 2026/27.
2. Confirmar que eliminatorias y campeón quedan fuera del MVP.
3. Verificar la clave de API y revisar la cuota disponible.
API-Football: clave verificada. Cuota: 100 solicitudes diarias; consumidas: 1; disponibles: 99. Revisado el 6 de diciembre de 2026. Presupuesto para 20 solicitudes en esta jornada.
4. Revisar si existen archivos Kaggle de 2025/26 y 2024/25. Anotar columnas y temporadas.
5. Crear las carpetas para datos brutos, procesados y salidas.

### Para ahorrar tiempo

- No empezar un dashboard ni una aplicación web. Un notebook/script y CSV bastan para este día.
- Si Kaggle no está listo, continuar con la API y anotar la limitación.
- Si no hay clave de API, Kaggle permite avanzar con el modelo histórico, pero la actualización de 2026/27 requerirá conseguir acceso.

---

## Fase 1 — Descargar y guardar los datos de API-Football

**Horario:** 19:30–20:30  
**Resultado:** respuestas originales locales y lista de temporadas realmente disponibles.

### Instrucciones

1. Consultar una vez la competición “UEFA Champions League” y confirmar su ID en la respuesta.
2. Revisar la cobertura que devuelve la API. Las temporadas se identifican por el año en que empiezan: 2024 corresponde a 2024/25, 2025 a 2025/26 y 2026 a 2026/27. Confirmar que cada año aparezca en la respuesta antes de pedir fixtures. [Documentación de API-Football](https://www.api-football.com/documentation-v3)
3. Descargar fixtures por temporada disponible:
   - temporada 2025 para el historial 2025/26;
   - temporada 2024 para 2024/25, si aparece;
   - temporada 2026 para resultados y partidos pendientes de 2026/27.
4. Descargar una vez la tabla actual de 2026/27, si el endpoint está disponible. Usarla para contrastar la tabla calculada desde los partidos.
5. Guardar cada respuesta completa bajo data/raw/api_football/, con temporada, endpoint y fecha de descarga en el nombre o en metadatos.
6. No pedir datos por equipo o por partido para este MVP. Los fixtures de la competición y temporada deben cubrir la necesidad principal.

### Plan para cuidar la cuota

El plan gratuito de API-Football indica 100 solicitudes diarias e incluye fixtures y standings; verificar el panel antes de iniciar por si la cuota cambió. [Planes y cuota de API-Football](https://www.api-football.com/pricing/)

- Fijar un presupuesto interno de **20 solicitudes como máximo** para esta jornada; apuntar a 5–10 llamadas iniciales.
- Guardar los JSON originales y reutilizarlos durante todo el trabajo. No volver a llamar a la API al reiniciar el notebook si el archivo local existe.
- Descargar fixtures por competición y temporada en una sola llamada cuando la respuesta lo permita.
- Reservar las llamadas restantes para corregir descargas o refrescar 2026/27.
- Al actualizar una jornada, volver a descargar solo fixtures de la temporada 2026/27, no los historiales completos.
- No pedir estadísticas por partido, lesiones, alineaciones, eventos o cuotas de apuestas en este MVP. Aumentan las solicitudes y pueden tener cobertura desigual.
- Guardar fecha y parámetros de cada consulta. Así se diferencia una respuesta en caché de una actualización reciente.

**Criterio para avanzar:** fixtures 2026/27 locales; temporada 2025/26 localizada; disponibilidad de 2024/25 confirmada. Si 2024/25 no aparece o falla, dedicarle como máximo diez minutos y seguir.

---

## Fase 2 — Revisar Kaggle y alinear temporadas

**Horario:** 20:30–21:30  
**Resultado:** temporadas de entrenamiento seleccionadas y esquema común de datos.

### Instrucciones

1. Inspeccionar las columnas de Kaggle: fecha, equipos local y visitante, goles y, si existen, ID de fixture o fase.
2. Conservar 2025/26 como temporada histórica principal.
3. Añadir 2024/25 si el archivo está disponible, sus resultados están completos y se puede mapear de forma consistente.
4. Preferir el ID de equipo de API-Football. Crear una tabla de equivalencias de nombres solo para diferencias entre Kaggle y la API.
5. Filtrar a la fase de liga. Excluir clasificatorias y otras fases si aparecen.
6. Comparar una muestra de fechas y resultados entre Kaggle y API-Football. Deduplicar por ID de fixture; si falta, usar temporada, fecha, local y visitante.
7. Usar API-Football como referencia para 2026/27 y Kaggle como complemento histórico o respaldo.

### Recomendaciones de precisión

- Mantener las temporadas separadas hasta validar cada una.
- No mezclar etiquetas de “top 8” de formatos antiguos de grupos con la fase de liga actual.
- Si solo hay una temporada histórica consistente, seguir con ella y simplificar el modelo. Más variables no compensan una muestra pequeña o desordenada.
- No asumir que una temporada está completa por el nombre del archivo: contar partidos finalizados y revisar duplicados.

---

## Fase 3 — Limpiar y preparar variables

**Horario:** 21:30–22:45  
**Resultado:** tabla de entrenamiento ordenada por fecha y fixtures futuros con las mismas columnas.

### Instrucciones

1. Normalizar fechas, zona horaria, IDs y nombres.
2. Mantener una fila por partido, con temporada, fecha, jornada, fixture ID, IDs de equipos, goles y estado.
3. Incluir en entrenamiento solo encuentros con marcador final. Excluir fixtures futuros.
4. Ordenar cronológicamente antes de calcular variables de forma.
5. Crear un conjunto pequeño de variables que se conocen antes del partido:
   - localía;
   - goles a favor y en contra en los últimos cinco partidos disponibles;
   - fuerza prepartido, por ejemplo un Elo calculado secuencialmente;
   - días de descanso, solo si las fechas son completas.
6. Para cada partido, calcular variables usando solo encuentros anteriores a su fecha. No usar la posición final de temporada, goles futuros ni estadísticas posteriores al partido.
7. Guardar la tabla limpia en data/processed/. Usar Parquet si pyarrow ya está instalado; si no, CSV.

### Para evitar errores

- Calcular forma/Elo en orden cronológico, como si se predijera antes de cada partido.
- Resolver nombres ambiguos con una tabla manual de equivalencias, no con sustituciones automáticas dudosas.
- Conservar intactos los datos brutos para poder reconstruir los datos procesados.

---

## Fase 4 — Crear y evaluar el modelo inicial

**Horario:** 22:45–23:15  
**Resultado:** probabilidades por partido y comparación básica de desempeño.

### Instrucciones

1. Entrenar dos regresiones Poisson sencillas con scikit-learn: una para goles local y otra para goles visitante.
2. Usar las variables de la fase 3 y mantenerlas acotadas para reducir sobreajuste.
3. Convertir los goles esperados en distribuciones de marcadores y, de ahí, en probabilidades de victoria local, empate y victoria visitante.
4. Separar entrenamiento y validación por fecha o temporada; no hacer una separación aleatoria que mezcle partidos futuros y pasados.
   - Si hay 2024/25 y 2025/26 completos: entrenar inicialmente con 2024/25, evaluar con 2025/26 y, después de revisar, reentrenar con ambas para predecir 2026/27.
   - Si solo hay 2025/26: reservar las últimas jornadas como bloque cronológico de validación y luego reentrenar con todo el historial.
5. Comparar con una referencia sencilla, como tasas históricas de goles o un modelo Elo.
6. Registrar MAE de goles local/visitante, log loss o Brier score de 1X2 y cantidad de partidos usados.
7. Si el modelo no mejora claramente la referencia, conservar la versión sencilla y documentarlo.

### Recomendaciones de precisión

- Con una o dos temporadas de Champions, la muestra sigue siendo limitada. Tomar las métricas como una comprobación inicial, no como garantía.
- Priorizar validación temporal, IDs correctos y resultados completos antes de probar muchos algoritmos.
- No incorporar alineaciones, lesiones o cuotas de última hora si no existe un histórico comparable.
- Si falta una temporada, no compensarlo con un modelo complejo; usar regularización y un baseline claro.

---

## Fase 5 — Simular la fase de liga y calcular el top 8

**Horario:** 23:15–00:30  
**Resultado:** probabilidad estimada de top 8 para cada equipo.

### Instrucciones

1. Construir la tabla 2026/27 con los resultados finalizados hasta la fecha de corte.
2. Revisar que los fixtures pendientes sean los partidos restantes de la fase de liga, sin clasificatorias.
3. Ejecutar una simulación Monte Carlo de **10,000 temporadas**:
   - mantener fijos los resultados ya jugados;
   - para cada fixture pendiente, muestrear goles local y visitante de las medias Poisson;
   - calcular puntos, diferencia de goles y estadísticas de tabla para cada simulación.
4. Ordenar los 36 equipos en cada simulación y contar cuántas veces aparecen entre los ocho primeros.
5. Calcular: probabilidad top 8 = veces en top 8 / número de simulaciones.
6. Usar una semilla fija para reproducibilidad.
7. Aplicar el desempate oficial de UEFA. Los primeros criterios son diferencia de goles, goles marcados, goles de visitante, victorias y victorias de visitante. Los posteriores incluyen resultados colectivos de rivales, disciplina y coeficiente. [Reglamento UEFA, artículo 18](https://documents.uefa.com/r/Regulations-of-the-UEFA-Champions-League-2026/27/Article-18-Equality-of-points-league-phase-Online?contentId=d~m2tmtG82UhZujMH0i~aQ)
8. Si faltan datos de tarjetas o coeficientes para desempates, anotarlo y marcar los empates exactos que podrían cambiar el puesto 8. No presentar como exacto un desempate que se aproximó.

### Recomendaciones

- Empezar las simulaciones desde los resultados reales ya jugados, no desde cero.
- 10,000 iteraciones bastan para el MVP. Si tarda, probar 2,000 para validar el flujo y aumentarlo al terminar.
- Presentar probabilidades, no una lista de ocho equipos “seguros”; la incertidumbre es parte del resultado.

---

## Fase 6 — Crear actualización por jornada y exportar resultados

**Horario:** 00:30–01:30  
**Resultado:** rutina sencilla para actualizarse con nuevos resultados y fixtures.

### Instrucciones

1. Crear una función o sección llamada actualizar_jornada.
2. Hacer que lea primero los archivos locales.
3. Si se solicitan datos nuevos, descargar solo fixtures de 2026/27 y guardar la respuesta fechada. No volver a descargar 2024/25 ni 2025/26.
4. Añadir los resultados recientes finalizados al historial, recalcular Elo y forma prepartido y predecir fixtures futuros.
5. Guardar dos CSV:
   - outputs/predicciones_partidos.csv: fecha, jornada, equipos, goles esperados y probabilidades 1X2;
   - outputs/probabilidad_top8.csv: equipo, puntos actuales y probabilidad de top 8.
6. Anotar fecha de actualización, temporadas usadas, cantidad de partidos de entrenamiento y semilla de simulación en el README o en metadatos.

### Para futuras actualizaciones

- Guardar versiones fechadas de predicciones para comparar después con los resultados reales.
- Actualizar solo cuando haya resultados nuevos o cambios de fixtures.
- Mostrar la fecha de una respuesta en caché; no hacer llamadas silenciosas a la API.

---

## Fase 7 — Revisar el MVP y documentar su ejecución

**Horario:** 01:30–02:00  
**Resultado:** archivos finales comprensibles y flujo repetible.

### Instrucciones

1. Confirmar que hay 36 equipos en la fase de liga y que cada fixture tiene IDs de local y visitante.
2. Revisar que partidos futuros no se hayan tratado como resultados.
3. Confirmar que no hay fixtures duplicados y que las probabilidades 1X2 suman aproximadamente 100%.
4. Confirmar que las probabilidades top 8 están entre 0% y 100% y que usan la tabla actual.
5. Escribir en el README dónde colocar la clave sin publicarla, cómo cargar archivos locales, cómo refrescar 2026/27, cómo ejecutar el notebook/script, qué significan los CSV y cuáles son las limitaciones.
6. Confirmar que los datos brutos, procesados, salidas y README estén guardados.

## Estructura sugerida

- data/raw/api_football/ucl_fixtures_2024.json
- data/raw/api_football/ucl_fixtures_2025.json
- data/raw/api_football/ucl_fixtures_2026.json
- data/raw/api_football/ucl_standings_2026.json
- data/raw/kaggle/
- data/processed/ucl_matches.parquet (o CSV)
- outputs/predicciones_partidos.csv
- outputs/probabilidad_top8.csv
- notebooks/champions_2627_mvp.ipynb
- README.md

Los nombres son orientativos. Si Parquet no está disponible, usar CSV.

## Fuera del alcance de este día

El modelo de eliminatorias y campeón será un proyecto futuro, cuando termine la fase de liga y se conozca el cuadro. Esta jornada no incluye despliegue, dashboard, alertas automáticas ni predicción del campeón.

## Fuentes de referencia

- [API-Football: documentación de endpoints y temporadas](https://www.api-football.com/documentation-v3)
- [API-Football: planes y cuota diaria](https://www.api-football.com/pricing/)
- [UEFA: formato 2026/27, artículo 17](https://documents.uefa.com/r/Regulations-of-the-UEFA-Champions-League-2026/27/Article-17-Match-system-league-phase-Online?contentId=z80npkZwtB5MkmwVqnk6XA)
- [UEFA: criterios de desempate 2026/27, artículo 18](https://documents.uefa.com/r/Regulations-of-the-UEFA-Champions-League-2026/27/Article-18-Equality-of-points-league-phase-Online?contentId=d~m2tmtG82UhZujMH0i~aQ)
