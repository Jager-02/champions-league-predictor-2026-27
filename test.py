import requests
import pandas as pd

API_KEY = "8ab1b4762318c583f1d5f000cf237807"
headers = {"x-apisports-key": API_KEY}

# 2024 = temporada 2024/25 | 2025 = temporada 2025/26 | 2026 = temporada 2026/27
for season in [2024, 2025, 2026]:
    url = f"https://v3.football.api-sports.io/fixtures?league=2&season={season}"
    response = requests.get(url, headers=headers).json()
    
    df = pd.json_normalize(response["response"])
    filename = f"ucl_partidos_{season}_{season+1}.csv"
    df.to_csv(filename, index=False)
    print(f"Descargado: {filename} ({len(df)} partidos)")