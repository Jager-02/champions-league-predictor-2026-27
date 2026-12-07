import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


# La fuente API-Football del plan gratuito bloqueó 2025/26 y 2026/27.
# Este script conserva aparte la respuesta del servicio que alimenta UEFA.com.
CARPETA_PROYECTO = Path(__file__).resolve().parent
CARPETA_SALIDA = CARPETA_PROYECTO / "data" / "raw" / "uefa"
URL_BASE = "https://match.uefa.com/v5/matches"
URL_CLASIFICACION = "https://standings.uefa.com/v1/standings"
ID_COMPETICION_UCL = 1
ANIO_FINAL_POR_DEFECTO = 2027
FASE = "TOURNAMENT"
LIMITE_PAGINA = 200


def sufijo_temporada(anio_final):
    """Forma el sufijo de archivo a partir del año final de la temporada."""
    return f"{anio_final - 1}_{anio_final}"


def guardar_json(ruta, contenido):
    """Guarda una respuesta o sus metadatos como JSON UTF-8."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(
        json.dumps(contenido, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def descargar_pagina(offset, anio_final, refrescar):
    """Descarga una página de la temporada y conserva el cuerpo original."""
    temporada = sufijo_temporada(anio_final)
    nombre = f"ucl_matches_{temporada}_offset_{offset}.json"
    ruta_json = CARPETA_SALIDA / nombre
    ruta_meta = CARPETA_SALIDA / f"ucl_matches_{temporada}_offset_{offset}.meta.json"

    # Reutiliza una descarga del mismo proyecto si no se pidió refrescarla.
    if ruta_json.exists() and not refrescar:
        return json.loads(ruta_json.read_text(encoding="utf-8")), True

    parametros = {
        "competitionId": ID_COMPETICION_UCL,
        "seasonYear": anio_final,
        "phase": FASE,
        "order": "ASC",
        "limit": LIMITE_PAGINA,
        "offset": offset,
    }
    url = f"{URL_BASE}?{urlencode(parametros)}"
    solicitud = Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "Mozilla/5.0 ChampionsLeagueMVP/1.0",
            "Origin": "https://www.uefa.com",
            "Referer": "https://www.uefa.com/",
        },
    )

    try:
        with urlopen(solicitud, timeout=45) as respuesta:
            estado_http = respuesta.status
            cuerpo = respuesta.read().decode("utf-8-sig")
            encabezados = dict(respuesta.headers.items())
    except HTTPError as error:
        raise RuntimeError(f"El servicio de UEFA respondió HTTP {error.code}.") from None
    except URLError as error:
        raise RuntimeError(f"No se pudo conectar con UEFA: {error.reason}") from None

    try:
        contenido = json.loads(cuerpo)
    except json.JSONDecodeError:
        raise RuntimeError("UEFA devolvió una respuesta que no es JSON válido.") from None

    if not isinstance(contenido, list):
        raise RuntimeError("La respuesta de UEFA no tiene el formato esperado de lista.")

    guardar_json(ruta_json, contenido)
    guardar_json(
        ruta_meta,
        {
            "descargado_utc": datetime.now(timezone.utc).isoformat(),
            "url": url,
            "estado_http": estado_http,
            "encabezados_cache": {
                clave: valor
                for clave, valor in encabezados.items()
                if clave.lower() in {"date", "etag", "last-modified", "cache-control"}
            },
            "fuente": "Servicio de datos de UEFA usado por UEFA.com; endpoint no documentado como API pública.",
        },
    )
    return contenido, False


def descargar_clasificacion(anio_final, refrescar):
    """Guarda la tabla actual de liga publicada por UEFA."""
    temporada = sufijo_temporada(anio_final)
    nombre = f"ucl_standings_{temporada}.json"
    ruta_json = CARPETA_SALIDA / nombre
    ruta_meta = CARPETA_SALIDA / f"ucl_standings_{temporada}.meta.json"

    # Reutiliza la tabla local si ya se descargó en esta sesión de trabajo.
    if ruta_json.exists() and not refrescar:
        print(f"Usando tabla local: {nombre}")
        return json.loads(ruta_json.read_text(encoding="utf-8")), True

    parametros = {
        "competitionId": ID_COMPETICION_UCL,
        "seasonYear": anio_final,
    }
    url = f"{URL_CLASIFICACION}?{urlencode(parametros)}"
    solicitud = Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "Mozilla/5.0 ChampionsLeagueMVP/1.0",
            "Origin": "https://www.uefa.com",
            "Referer": "https://www.uefa.com/",
        },
    )

    try:
        with urlopen(solicitud, timeout=45) as respuesta:
            estado_http = respuesta.status
            cuerpo = respuesta.read().decode("utf-8-sig")
            encabezados = dict(respuesta.headers.items())
    except HTTPError as error:
        raise RuntimeError(f"El servicio de tabla UEFA respondió HTTP {error.code}.") from None
    except URLError as error:
        raise RuntimeError(f"No se pudo conectar con la tabla de UEFA: {error.reason}") from None

    try:
        contenido = json.loads(cuerpo)
    except json.JSONDecodeError:
        raise RuntimeError("UEFA devolvió una tabla que no es JSON válido.") from None

    guardar_json(ruta_json, contenido)
    guardar_json(
        ruta_meta,
        {
            "descargado_utc": datetime.now(timezone.utc).isoformat(),
            "url": url,
            "estado_http": estado_http,
            "encabezados_cache": {
                clave: valor
                for clave, valor in encabezados.items()
                if clave.lower() in {"date", "etag", "last-modified", "cache-control"}
            },
            "fuente": "Tabla del servicio de UEFA usado por UEFA.com; endpoint no documentado como API pública.",
        },
    )
    return contenido, False


def main():
    """Descarga todas las páginas disponibles y resume jornadas y estados."""
    parser = argparse.ArgumentParser(
        description="Guarda fixtures/resultados desde el servicio de datos de UEFA."
    )
    parser.add_argument(
        "--season-year",
        type=int,
        default=ANIO_FINAL_POR_DEFECTO,
        help="Año final de la temporada (2027 corresponde a 2026/27).",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Vuelve a descargar aunque ya exista una respuesta local.",
    )
    args = parser.parse_args()
    anio_final = args.season_year

    partidos = []
    offset = 0
    while True:
        pagina, desde_cache = descargar_pagina(offset, anio_final, args.refresh)
        partidos.extend(pagina)
        origen = "caché local" if desde_cache else "descarga"
        print(f"Página offset={offset}: {len(pagina)} partidos ({origen}).")

        if len(pagina) < LIMITE_PAGINA:
            break
        offset += LIMITE_PAGINA

    # Resume la respuesta sin alterar el JSON guardado.
    jornadas = Counter(
        str(partido.get("matchday", {}).get("longName", "Sin jornada"))
        for partido in partidos
    )
    estados = Counter(str(partido.get("status", "Sin estado")) for partido in partidos)
    print(f"Temporada: {anio_final - 1}/{anio_final}")
    print(f"Partidos recuperados: {len(partidos)}")
    print(f"Jornadas: {dict(sorted(jornadas.items()))}")
    print(f"Estados: {dict(estados)}")

    # Conserva también la tabla oficial para compararla con la calculada después.
    clasificacion, desde_cache = descargar_clasificacion(anio_final, args.refresh)
    cantidad_clasificacion = (
        len(clasificacion) if isinstance(clasificacion, list) else "estructura JSON"
    )
    origen = "caché local" if desde_cache else "descarga"
    print(f"Tabla UEFA guardada ({origen}): {cantidad_clasificacion} elemento(s).")
    print(f"JSON y metadatos guardados en: {CARPETA_SALIDA}")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, json.JSONDecodeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
