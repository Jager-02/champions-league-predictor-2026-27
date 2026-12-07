import argparse
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


# Usa la carpeta del proyecto como raíz para que el script funcione
# aunque se invoque desde otra ubicación.
CARPETA_PROYECTO = Path(__file__).resolve().parent
CARPETA_DATOS = CARPETA_PROYECTO / "data" / "raw" / "api_football"
ARCHIVO_ENV = CARPETA_PROYECTO / ".env"

# Configuración de API-Football y de las temporadas del proyecto.
URL_BASE = "https://v3.football.api-sports.io"
NOMBRE_VARIABLE_API = "API_FOOTBALL_KEY"
ID_CHAMPIONS_LEAGUE = 2
TEMPORADAS = (2024, 2025, 2026)
MAX_LLAMADAS_POR_EJECUCION = 20

llamadas_realizadas = 0


def leer_clave_api():
    """Lee API_FOOTBALL_KEY desde .env sin mostrar su contenido."""
    if not ARCHIVO_ENV.exists():
        raise FileNotFoundError(f"No se encontró el archivo {ARCHIVO_ENV.name}.")

    # Interpreta líneas KEY=VALUE sencillas y admite comillas opcionales.
    for linea in ARCHIVO_ENV.read_text(encoding="utf-8").splitlines():
        linea = linea.strip()
        if not linea or linea.startswith("#") or "=" not in linea:
            continue

        nombre, valor = linea.split("=", 1)
        if nombre.strip() == NOMBRE_VARIABLE_API:
            valor = valor.strip().strip('"').strip("'")
            if valor:
                return valor

    raise ValueError(
        f"No se encontró {NOMBRE_VARIABLE_API} en {ARCHIVO_ENV.name}."
    )


def ruta_respuesta(nombre_archivo):
    """Devuelve la ruta del JSON original guardado localmente."""
    return CARPETA_DATOS / nombre_archivo


def guardar_json(ruta, contenido):
    """Guarda una respuesta JSON de forma legible y en UTF-8."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(
        json.dumps(contenido, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def guardar_metadatos(ruta_json, endpoint, parametros, estado_http, encabezados):
    """Registra fecha, consulta y cuota reportada por el servidor."""
    prefijo = ruta_json.with_suffix("")
    ruta_metadatos = prefijo.with_name(prefijo.name + ".meta.json")
    cuota = {
        clave: valor
        for clave, valor in encabezados.items()
        if clave.lower().startswith("x-ratelimit")
    }

    metadatos = {
        "descargado_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": endpoint,
        "parametros": parametros,
        "estado_http": estado_http,
        "encabezados_cuota": cuota,
    }
    guardar_json(ruta_metadatos, metadatos)


def consultar_api(endpoint, parametros, nombre_archivo, clave_api):
    """Hace una llamada, guarda el JSON completo y devuelve su contenido."""
    global llamadas_realizadas

    # Protege el presupuesto interno de llamadas de esta jornada.
    if llamadas_realizadas >= MAX_LLAMADAS_POR_EJECUCION:
        raise RuntimeError(
            f"Se alcanzó el límite interno de {MAX_LLAMADAS_POR_EJECUCION} llamadas."
        )

    url = f"{URL_BASE}/{endpoint}?{urlencode(parametros)}"
    solicitud = Request(
        url,
        headers={
            "x-apisports-key": clave_api,
            "Accept": "application/json",
        },
    )

    try:
        with urlopen(solicitud, timeout=45) as respuesta:
            cuerpo = respuesta.read().decode("utf-8-sig")
            estado_http = respuesta.status
            encabezados = dict(respuesta.headers.items())
    except HTTPError as error:
        # No imprime ni incorpora la clave API en los mensajes de error.
        raise RuntimeError(f"API-Football respondió con HTTP {error.code}.") from None
    except URLError as error:
        raise RuntimeError(
            f"No se pudo conectar con API-Football: {error.reason}"
        ) from None

    llamadas_realizadas += 1

    try:
        contenido = json.loads(cuerpo)
    except json.JSONDecodeError:
        raise RuntimeError(
            f"La respuesta de {endpoint} no contiene JSON válido."
        ) from None

    ruta = ruta_respuesta(nombre_archivo)
    guardar_json(ruta, contenido)
    guardar_metadatos(ruta, endpoint, parametros, estado_http, encabezados)

    print(
        f"Guardado {nombre_archivo}: HTTP {estado_http}; "
        f"llamada {llamadas_realizadas} de {MAX_LLAMADAS_POR_EJECUCION}."
    )
    if contenido.get("errors"):
        print(f"  API reportó errores: {contenido['errors']}")

    return contenido


def cargar_o_consultar(endpoint, parametros, nombre_archivo, clave_api, refrescar):
    """Reutiliza un JSON existente para evitar gastar llamadas repetidas."""
    ruta = ruta_respuesta(nombre_archivo)
    if ruta.exists() and not refrescar:
        print(f"Usando respuesta local: {nombre_archivo}")
        return json.loads(ruta.read_text(encoding="utf-8"))

    return consultar_api(endpoint, parametros, nombre_archivo, clave_api)


def resumir_temporada(temporada, contenido):
    """Muestra cuántos fixtures se descargaron y cuántos son de fase de liga."""
    partidos = contenido.get("response") or []
    rondas = Counter(
        partido.get("league", {}).get("round", "Sin ronda") for partido in partidos
    )
    cantidad_fase_liga = sum(
        cantidad
        for ronda, cantidad in rondas.items()
        if ronda.startswith("League Stage")
    )
    estados = Counter(
        partido.get("fixture", {}).get("status", {}).get("short", "Sin estado")
        for partido in partidos
    )

    print(
        f"  Temporada {temporada}/{temporada + 1}: "
        f"{len(partidos)} fixtures; {cantidad_fase_liga} de fase de liga."
    )
    print(f"  Estados: {dict(estados)}")
    if contenido.get("errors"):
        print(f"  Revisa los errores registrados: {contenido['errors']}")


def main():
    """Consulta cobertura, fixtures disponibles y tabla actual."""
    analizador = argparse.ArgumentParser(
        description="Descarga y guarda respuestas originales de API-Football."
    )
    analizador.add_argument(
        "--refresh",
        action="store_true",
        help="Vuelve a consultar aunque ya exista una respuesta local.",
    )
    argumentos = analizador.parse_args()

    # La clave se carga en memoria desde .env y nunca se imprime.
    clave_api = leer_clave_api()
    CARPETA_DATOS.mkdir(parents=True, exist_ok=True)

    # Consulta la competición una vez para confirmar su ID y temporadas cubiertas.
    ligas = cargar_o_consultar(
        "leagues",
        {"id": ID_CHAMPIONS_LEAGUE},
        "ucl_league_id_2.json",
        clave_api,
        argumentos.refresh,
    )
    registros_liga = ligas.get("response") or []
    if ligas.get("errors") or not registros_liga:
        raise RuntimeError(
            "No se pudo confirmar la competición; revisa ucl_league_id_2.json."
        )

    datos_competicion = registros_liga[0]
    id_devuelto = datos_competicion.get("league", {}).get("id")
    nombre_competicion = datos_competicion.get("league", {}).get("name")
    if id_devuelto != ID_CHAMPIONS_LEAGUE:
        raise RuntimeError(
            f"La API devolvió el ID {id_devuelto} para {nombre_competicion!r}."
        )

    temporadas_api = {
        int(item["year"]): item
        for item in datos_competicion.get("seasons", [])
        if item.get("year") is not None
    }
    print(
        f"Competición confirmada: {nombre_competicion} (ID {id_devuelto})."
    )
    print(f"Temporadas disponibles en la API: {sorted(temporadas_api)}")

    # Descarga fixtures solo cuando el año aparece en la cobertura de la liga.
    for temporada in TEMPORADAS:
        if temporada not in temporadas_api:
            print(
                f"Temporada {temporada}/{temporada + 1} no aparece en cobertura; "
                "se omite la consulta de fixtures."
            )
            continue

        nombre_archivo = f"ucl_fixtures_{temporada}_{temporada + 1}.json"
        fixtures = cargar_o_consultar(
            "fixtures",
            {"league": ID_CHAMPIONS_LEAGUE, "season": temporada},
            nombre_archivo,
            clave_api,
            argumentos.refresh,
        )
        resumir_temporada(temporada, fixtures)

    # Pide standings solo si la cobertura de la temporada actual lo declara.
    temporada_actual = temporadas_api.get(2026)
    cobertura_actual = (temporada_actual or {}).get("coverage", {})
    if cobertura_actual.get("standings"):
        standings = cargar_o_consultar(
            "standings",
            {"league": ID_CHAMPIONS_LEAGUE, "season": 2026},
            "ucl_standings_2026_2027.json",
            clave_api,
            argumentos.refresh,
        )
        print(
            "Tabla 2026/27: "
            f"{len(standings.get('response') or [])} bloque(s) de clasificación."
        )
    else:
        print("La API no declara standings para 2026/27; se omite esa consulta.")

    print(
        f"Llamadas nuevas en esta ejecución: {llamadas_realizadas}. "
        "Las respuestas originales y sus metadatos están en data/raw/api_football/."
    )


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
