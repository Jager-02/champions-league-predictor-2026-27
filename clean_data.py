import pandas as pd
from pathlib import Path

#Limpieza de datos para la temporada 24/25

# Lee el archivo CSV y lo convierte en un DataFrame
df24 = pd.read_csv("ucl_partidos_2024_2025.csv")

# Filtrar el DataFrame para conservar únicamente los partidos de la fase de grupos (League Stage) que hayan finalizado (FT)
df24_liga = df24[
    df24["league.round"].str.fullmatch(r"League Stage - [1-8]", na=False)
    & df24["fixture.status.short"].eq("FT")
].copy()

# Doble corchete [[...]]: Conserva únicamente estas 8 columnas y descarta todas las demás
df24_liga = df24_liga[[
    "fixture.id",
    "fixture.date",
    "teams.home.id",
    "teams.home.name",
    "teams.away.id",
    "teams.away.name",
    "goals.home",
    "goals.away",
]]

# Carpeta de salida para los archivos CSV
carpeta_salida = Path("data/processed")
carpeta_salida.mkdir(parents=True, exist_ok=True)

# Guardar el DataFrame filtrado en un nuevo archivo CSV dentro de la carpeta de salida
df24_liga.to_csv(
    carpeta_salida / "ucl_partidos_2024_2025_liga.csv",
    index=False,
    encoding="utf-8"
)

#Limpieza de datos para la temporada 25/26


df25 = pd.read_csv("ucl_partidos_2025_2026.csv")

# Filtrar el DataFrame para conservar únicamente los partidos de la fase de grupos (League Stage) que hayan finalizado (FT)
goles = df25["score"].str.extract(r"^\s*(\d+)\s*[–-]\s*(\d+)\s*$")

# Crear un nuevo DataFrame con las columnas deseadas y convertir los goles a tipo numérico
df25_limpio = pd.DataFrame({
    "date": pd.to_datetime(df25["date"], utc=True),
    "home_team": df25["home_team"],
    "away_team": df25["away_team"],
    "home_goals": pd.to_numeric(goles[0], errors="coerce"),
    "away_goals": pd.to_numeric(goles[1], errors="coerce"),
})

# Carpeta de salida para los archivos CSV
carpeta_salida = Path("data/processed")
carpeta_salida.mkdir(parents=True, exist_ok=True)

# Guardar el DataFrame filtrado en un nuevo archivo CSV dentro de la carpeta de salida
df25_limpio.to_csv(
    carpeta_salida / "ucl_partidos_2025_2026_liga.csv",
    index=False,
    encoding="utf-8"
)
