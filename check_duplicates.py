import pandas as pd

## Análisis de duplicados en el archivo unificado de partidos de la Champions League
df = pd.read_csv("data/processed/ucl_partidos_2024_2026_unificado.csv")

print("Dimensiones:", df.shape)
print("\nTipos de datos:\n", df.dtypes)
print("\nValores faltantes:\n", df.isna().sum())

clave = ["season", "date", "home_team_id", "away_team_id"]
print("\nDuplicados por temporada, fecha y equipos:", df.duplicated(clave).sum())

# Análisis por temporada
for temporada, grupo in df.groupby("season"):
    equipos = set(grupo["home_team_id"].dropna()) | set(grupo["away_team_id"].dropna())
    print(
        f"{temporada}: {len(grupo)} partidos, "
        f"{len(equipos)} equipos"
    )

# Revisión de tipos de datos y fechas
df = pd.read_csv(
    "data/processed/ucl_partidos_2024_2026_unificado.csv",
    dtype={"fixture_id": "string"}
)

df["date"] = pd.to_datetime(
    df["date"],
    format="%Y-%m-%d",
    errors="raise"
)

print(df.dtypes)
print(df["fixture_id"].dropna().head())
print(df["date"].min(), df["date"].max())

# Verifica si las fechas están en orden cronológico
print("Fechas en orden:", df["date"].is_monotonic_increasing)