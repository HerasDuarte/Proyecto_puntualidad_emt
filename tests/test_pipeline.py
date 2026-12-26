import base64
import gzip
import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import pytest

import scripts.archivar_nube_a_hf as archivar_hf
import scripts.descargar_historico_hf as descargar_hf
import scripts.generar_catalogo_dashboard as gen_cat
import scripts.sincronizar_desde_cloudflare as sync_cf
from scripts.sincronizar_desde_cloudflare import _parsear_xml_trafico_gzip
from src.emt_realtime import ClienteEMTRealtime, _cargar_estado_cuota, construir_lista_paradas_estratificada
from src.limpieza import limpiar_frequencies, limpiar_routes, limpiar_stops, limpiar_trips
from src.meteorologia import obtener_meteorologia_actual
from src.sensores_trafico import sanear_xml_madrid, vincular_trafico_a_paradas
from src.utils import (
    calcular_distancia_haversine,
    calcular_indice_friccion,
    calcular_regimen_trafico,
    extraer_contexto_madrid,
    firmar_grafico_emt,
    formatear_hora_madrid,
    parsear_xml_trafico_gzip,
)

ROOT_DIR = Path(__file__).resolve().parent.parent

# ==============================================================================
# 1. PRUEBAS UNITARIAS CON DATOS SINTÉTICOS (LÓGICA DE NEGOCIO Y CUARENTENAS)
# ==============================================================================

def test_limpiar_routes_rescate_circulares_y_regimen():
    """Verifica el rescate de líneas circulares sin destino y la clasificación horaria."""
    df_raw = pd.DataFrame({
        'route_id': ['001', 'C1', 'N01'],
        'agency_id': ['EMT', 'EMT', 'EMT'],
        'route_short_name': ['1', 'C1', 'N1'],
        'route_long_name': ['CRISTO REY - PROSPERIDAD', 'CIRCULAR 1', 'CIBELES - SANCHINARRO'],
        'route_desc': [None, None, None],
        'route_type': list((3, 3, 3)),
        'route_url': ['http://a', 'http://b', 'http://c'],
        'route_color': ['0056B3', '0056B3', '0056B3'],
        'route_text_color': ['FFFFFF', 'FFFFFF', 'FFFFFF']
    })

    df_clean = limpiar_routes(df_raw)

    assert len(df_clean) == 3
    assert df_clean.loc[df_clean['route_short_name'] == 'C1', 'destino_ruta'].item() == 'CIRCULAR 1'
    assert df_clean.loc[df_clean['route_short_name'] == 'N1', 'regimen_horario'].item() == 'Servicio Nocturno (Búho)'
    assert df_clean.loc[df_clean['route_short_name'] == '1', 'regimen_horario'].item() == 'Servicio Diurno Regular'
    assert bool(df_clean.loc[df_clean['route_short_name'] == 'C1', 'es_linea_circular'].item()) is True
    assert bool(df_clean.loc[df_clean['route_short_name'] == '1', 'es_linea_circular'].item()) is False
    assert df_clean.loc[df_clean['route_short_name'] == 'C1', 'tipo_servicio_emt'].item() == 'Circular'
    assert df_clean.loc[df_clean['route_short_name'] == 'N1', 'tipo_servicio_emt'].item() == 'Nocturno'
    assert df_clean.loc[df_clean['route_short_name'] == '1', 'tipo_servicio_emt'].item() == 'Regular'

    # Verificar distancia_centro_km0_m en limpiar_stops (Sol vs Retiro)
    df_stops_test = pd.DataFrame({
        'stop_id': ['100', '200'],
        'stop_code': ['100', '200'],
        'stop_name': ['PUERTA DEL SOL', 'ALCALA - RETIRO'],
        'stop_lat': [40.4168, 40.4200],
        'stop_lon': [-3.7038, -3.6880],
    })
    df_stops_clean = limpiar_stops(df_stops_test)
    assert float(df_stops_clean.loc[df_stops_clean['stop_id'] == '100', 'distancia_centro_km0_m'].item()) == pytest.approx(0.0, abs=1.0)
    assert 1200.0 < float(df_stops_clean.loc[df_stops_clean['stop_id'] == '200', 'distancia_centro_km0_m'].item()) < 1600.0


def test_limpiar_frequencies_cuarentena_y_features(tmp_path):
    """Verifica que frecuencias invertidas o huérfanas van a cuarentena y las válidas se enriquecen."""
    df_trips_validos = pd.DataFrame({'trip_id': ['TRIP_OK']})

    df_freq_raw = pd.DataFrame({
        'trip_id': ['TRIP_OK', 'TRIP_OK', 'TRIP_HUERFANO'],
        'start_time': ['7:00:00', '10:00:00', '8:00:00'],
        'end_time': ['7:59:59', '9:00:00', '8:59:59'],
        'headway_secs': list((300, 600, 900))
    })

    df_clean = limpiar_frequencies(df_freq_raw, df_trips_validos, output_dir=tmp_path)

    assert len(df_clean) == 1
    assert (tmp_path / 'quarantine_frequencies.csv').exists()

    assert df_clean['start_time_secs'].item() == 25200
    assert df_clean['end_time_secs'].item() == 28799
    assert df_clean['duracion_franja_secs'].item() == 3600
    assert float(df_clean['autobuses_por_hora'].item()) == pytest.approx(12.0, rel=1e-3)


# ==============================================================================
# 2. PRUEBAS DE INTEGRACIÓN SOBRE EL PIPELINE PERSISTIDO (DATA/PROCESSED)
# ==============================================================================

def test_existencia_archivos_procesados():
    """Certifica que los 8 CSV limpios y la Tabla Maestra Parquet existen en disco."""
    processed_dir = ROOT_DIR / 'data' / 'processed'
    archivos_esperados = [
        'routes_limpio.csv', 'stops_limpio.csv', 'shapes_limpio.csv',
        'calendar_limpio.csv', 'calendar_dates_limpio.csv', 'trips_limpio.csv',
        'stop_times_limpio.csv', 'frequencies_limpio.csv', 'maestro_gtfs.parquet'
    ]
    for archivo in archivos_esperados:
        assert (processed_dir / archivo).exists(), f"Falta el archivo procesado: {archivo}"


def test_ausencia_cuarentenas_en_produccion():
    """Verifica que las cuarentenas tras actualizaciones GTFS sean inexistentes o estrictamente residuales (<1%)."""
    processed_dir = ROOT_DIR / 'data' / 'processed'
    cuarentena_dir = processed_dir / 'cuarentena'
    cuarentenas = list(cuarentena_dir.glob('quarantine_*.csv')) if cuarentena_dir.exists() else list()
    total_maestro = len(pd.read_parquet(processed_dir / 'maestro_gtfs.parquet', columns=['trip_id']))

    for archivo_q in cuarentenas:
        df_q = pd.read_csv(archivo_q)
        tasa_q = len(df_q) / max(total_maestro, 1)
        assert tasa_q < 0.01, f"Tasa de cuarentena excesiva ({tasa_q:.2%}) en {archivo_q.name}"


def test_integridad_tabla_maestra_parquet():
    """Audita dinámicamente que maestro_gtfs.parquet conserve el 100% de stop_times_limpio.csv sin nulos críticos."""
    processed_dir = ROOT_DIR / 'data' / 'processed'
    lf_parquet = pl.scan_parquet(processed_dir / 'maestro_gtfs.parquet')
    lf_stop_times = pl.scan_csv(processed_dir / 'stop_times_limpio.csv', infer_schema=False)

    filas_parquet = lf_parquet.select(pl.len()).collect().item()
    filas_base = lf_stop_times.select(pl.len()).collect().item()
    columnas = lf_parquet.collect_schema().names()

    assert filas_parquet > 0, "La Tabla Maestra Parquet está vacía."
    assert filas_parquet == filas_base, f"Cardinalidad alterada: {filas_parquet:,} vs {filas_base:,}"
    assert len(columnas) == 48, f"Esquema alterado: {len(columnas)} columnas (esperadas: 48)"

    nulos_criticos = (
        lf_parquet.select([
            pl.col('trip_id').null_count(),
            pl.col('stop_id').null_count(),
            pl.col('route_id').null_count(),
            pl.col('stop_lat').null_count(),
            pl.col('stop_lon').null_count()
        ])
        .collect()
        .row(0)
    )
    assert sum(nulos_criticos) == 0, f"Se detectaron valores nulos en claves críticas: {nulos_criticos}"


def test_feature_engineering_relacional_maestro():
    """Valida los dominios físicos y ausencia de nulos en las 7 variables de interacción relacional."""
    processed_dir = ROOT_DIR / 'data' / 'processed'
    lf_parquet = pl.scan_parquet(processed_dir / 'maestro_gtfs.parquet')

    nuevas_cols = [
        'hora_entera', 'tipo_jornada',
         'velocidad_teorica_kmh',
        'friccion_acumulada_m30', 'hora_seno', 'hora_coseno',
        'saturacion_marquesina_15min',
        'es_linea_circular', 'tipo_servicio_emt',
        'distancia_centro_km0_m', 'hub_conectividad_parada',
        'es_cabecera_terminal'
    ]

    nulos_nuevas = lf_parquet.select([pl.col(c).null_count() for c in nuevas_cols]).collect().row(0)
    assert sum(nulos_nuevas) == 0, f"Se detectaron nulos en las nuevas variables: {nulos_nuevas}"

    metricas = next(iter(lf_parquet.select([
        pl.col('hora_entera').min().alias('min_h'),
        pl.col('hora_entera').max().alias('max_h'),
        pl.col('velocidad_teorica_kmh').min().alias('min_vel'),
        pl.col('velocidad_teorica_kmh').max().alias('max_vel'),
        pl.col('friccion_acumulada_m30').min().alias('min_fric'),
        pl.col('friccion_acumulada_m30').max().alias('max_fric'),
        pl.col('saturacion_marquesina_15min').min().alias('min_sat')
    ]).collect().to_dicts()))

    assert 0 <= metricas['min_h'] <= metricas['max_h'] <= 23
    assert 0.0 <= metricas['min_vel'] <= metricas['max_vel'] <= 80.0
    assert 0.0 <= metricas['min_fric'] <= metricas['max_fric'] <= 1.0
    assert metricas['min_sat'] >= 1
    extras = lf_parquet.select([
        pl.col('hub_conectividad_parada').min().alias('min_hub'),
        pl.col('distancia_centro_km0_m').min().alias('min_km0'),
    ]).collect().to_dicts()[0]
    assert extras['min_hub'] >= 1
    assert extras['min_km0'] >= 0.0

    jornadas_unicas = set(lf_parquet.select(pl.col('tipo_jornada').unique()).collect()['tipo_jornada'].to_list())
    assert jornadas_unicas.issubset({'LABORABLE', 'VIERNES_VISPERA', 'FIN_DE_SEMANA'})


# ==============================================================================
# 3. PRUEBAS UNITARIAS DE MÓDULOS EN TIEMPO REAL (TRÁFICO, METEO Y CUOTA EMT)
# ==============================================================================

def test_trafico_saneamiento_xml_y_cruce_idw():
    """Verifica el saneamiento XML municipal y la ponderación espacial IDW sobre paradas."""
    xml_sucio = b"<pms><pm><descripcion>VELAZQUEZ & GOYA\x07</descripcion></pm></pms>"
    xml_limpio = sanear_xml_madrid(xml_sucio)
    assert "&amp;" in xml_limpio
    assert "\x07" not in xml_limpio

    df_stops_test = pd.DataFrame({
        "stop_id": ["100", "200"],
        "stop_lat": [40.4200, 40.5000],
        "stop_lon": [-3.6900, -3.6000]
    })

    df_sensores_test = pd.DataFrame({
        "timestamp_trafico": ["18/11/2026 19:00:00", "18/11/2026 19:00:00"],
        "idelem": ["S1", "S2"],
        "carga": [40.0, 80.0],
        "ocupacion": [15.0, 35.0],
        "intensidad": [500.0, 1200.0],
        "nivel_servicio": [1.0, 3.0],
        "lat": [40.4205, 40.4220],
        "lon": [-3.6900, -3.6900]
    })

    df_res = vincular_trafico_a_paradas(df_stops_test, df_sensores_test)

    assert bool(df_res.loc[0, "tiene_cobertura_trafico_500m"]) is True
    assert int(df_res.loc[0, "num_sensores_500m"]) == 2
    assert float(df_res.loc[0, "trafico_nivel_servicio_max"]) == 3.0
    assert 40.0 < float(df_res.loc[0, "trafico_carga_entorno"]) < 60.0
    assert df_res.loc[0, "trafico_regimen"] in {"Fluido", "Saturado_Con_Movimiento", "Colapso_Estatico", "Libre"}
    assert not np.isnan(float(df_res.loc[0, "trafico_indice_friccion"]))
    assert not np.isnan(float(df_res.loc[0, "trafico_presion_entorno"]))

    assert bool(df_res.loc[1, "tiene_cobertura_trafico_500m"]) is False
    assert np.isnan(df_res.loc[1, "trafico_carga_entorno"])


def test_meteorologia_parseo_open_meteo(monkeypatch):
    """Verifica el parseo y esquema de las 13 variables meteorológicas de 15 minutos."""
    class MockResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "current": {
                    "time": "2026-11-18T19:45",
                    "temperature_2m": 12.4,
                    "apparent_temperature": 10.8,
                    "relative_humidity_2m": 68,
                    "is_day": 0,
                    "precipitation": 0.2,
                    "rain": 0.2,
                    "snowfall": 0.0,
                    "visibility": 9500.0,
                    "weather_code": 61,
                    "wind_speed_10m": 14.5,
                    "wind_gusts_10m": 24.0
                }
            }

    monkeypatch.setattr("src.meteorologia.requests.get", lambda *args, **kwargs: MockResponse())
    df_meteo = obtener_meteorologia_actual()

    assert len(df_meteo) == 1
    assert df_meteo.shape[1] == 13
    assert float(df_meteo["temperatura_c"].iloc[0]) == 12.4
    assert float(df_meteo["visibilidad_m"].iloc[0]) == 9500.0
    assert int(df_meteo["es_de_dia"].iloc[0]) == 0

def test_emt_rotacion_estratificada_y_control_cuota(monkeypatch):
    """Verifica el intercalado M-30/Periferia y el bloqueo autónomo al alcanzar el límite."""
    df_stops_vigente = pd.read_csv(ROOT_DIR / 'data' / 'processed' / 'stops_limpio.csv')
    n_paradas_activas = len(df_stops_vigente)

    secuencia = construir_lista_paradas_estratificada()
    assert n_paradas_activas >= 4900
    assert len(secuencia) == n_paradas_activas
    assert len(set(secuencia)) == n_paradas_activas

    monkeypatch.setenv("EMT_CLIENT_ID", "test_id")
    monkeypatch.setenv("EMT_PASSKEY", "test_key")

    cliente = ClienteEMTRealtime(limite_ciclo=2)
    cliente.estado = {
        "session_id": "SES_TEST",
        "session_start_utc": "2026-11-18T18:00:00+00:00",
        "last_request_utc": None,
        "next_allowed_start_utc": None,
        "peticiones_realizadas": 0,
        "indice_parada_actual": 0,
        "en_pausa_cuota": False
    }

    monkeypatch.setattr("src.emt_realtime._guardar_estado_cuota", lambda estado, **kw: None)
    monkeypatch.setattr(
        cliente,
        "_consultar_parada",
        lambda stop_id: [{"line": "27", "destination": "PLAZA CASTILLA", "bus": "101", "estimateArrive": 120, "DistanceBus": 300}]
    )

    df_lote, _ = cliente.ejecutar_lote_rotativo(tamano_lote=5)
    assert len(df_lote) == 2
    assert cliente.estado["en_pausa_cuota"] is True
    assert cliente.estado["next_allowed_start_utc"] is not None

    df_vacio, estado_pausa = cliente.ejecutar_lote_rotativo(tamano_lote=5)
    assert df_vacio.empty
    assert "STANDBY_CUOTA" in estado_pausa

def test_reinicio_diario_cuota_utc(tmp_path):
    """Verifica que el cambio de fecha UTC reinicia peticiones y pausa conservando el índice."""
    ruta_estado = tmp_path / "estado_cuota_emt.json"
    estado_ayer = {
        "fecha_cuota_utc": "2020-01-01",
        "peticiones_realizadas": 4500,
        "indice_parada_actual": 1452,
        "en_pausa_cuota": True,
    }
    ruta_estado.write_text(json.dumps(estado_ayer), encoding="utf-8")

    estado_hoy = _cargar_estado_cuota(ruta_estado)
    hoy_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    assert estado_hoy["fecha_cuota_utc"] == hoy_utc
    assert estado_hoy["peticiones_realizadas"] == 0
    assert estado_hoy["en_pausa_cuota"] is False
    assert estado_hoy["indice_parada_actual"] == 1452


def test_parsear_xml_trafico_gzip_sanea_y_filtra():
    """Valida descompresión GZIP, saneamiento de ampersand suelto y filtrado de sensores averiados."""
    xml_raw = """<?xml version="1.0" encoding="UTF-8"?>
    <pms>
      <fecha_hora>20/11/2026 10:00:00</fecha_hora>
      <pm>
        <idelem>1001</idelem>
        <descripcion>Castellana & Goya</descripcion>
        <tipo_elem>URB</tipo_elem>
        <intensidad>520</intensidad>
        <ocupacion>14</ocupacion>
        <carga>32</carga>
        <nivelServicio>1</nivelServicio>
        <velocidad>45</velocidad>
        <error>N</error>
        <st_x>441234,5</st_x>
        <st_y>4475123,2</st_y>
      </pm>
      <pm>
        <idelem>9999</idelem>
        <descripcion>Sensor Averiado</descripcion>
        <error>S</error>
      </pm>
    </pms>"""
    xml_gzip_b64 = base64.b64encode(gzip.compress(xml_raw.encode("utf-8"))).decode("ascii")

    df = _parsear_xml_trafico_gzip(xml_gzip_b64, "2026-11-20T09:00:00Z")

    assert len(df) == 1
    assert df.iloc[0]["idelem"] == "1001"
    assert df.iloc[0]["intensidad"] == 520
    assert df.iloc[0]["st_x"] == pytest.approx(441234.5)


def test_firmar_grafico_emt_anade_atribucion():
    """Comprueba que firmar_grafico_emt inserta el texto legal requerido por MobilityLabs."""
    fig, _ = plt.subplots()
    firmar_grafico_emt(fig)
    textos = [t.get_text() for t in fig.texts]
    plt.close(fig)

    assert any("Powered by EMT de Madrid" in txt for txt in textos)

def _crear_zip_gtfs_sintetico(contenido_calendar: str = "S1,1,1,1,1,1,0,0,20260101,20261231", contenido_agency: str = "EMT,Madrid") -> bytes:
    """Construye en memoria un archivo ZIP GTFS sintético con las 8 tablas operativas + agency.txt."""
    buffer = io.BytesIO()
    tablas = {
        "agency.txt": contenido_agency,
        "feed_info.txt": "EMT,http://emtmadrid.es,es",
        "routes.txt": "001,1,Cristo Rey - Prosperidad,3",
        "stops.txt": "100,Cibeles,40.419,-3.693",
        "calendar.txt": contenido_calendar,
        "calendar_dates.txt": "S1,20261225,2",
        "trips.txt": "001,S1,T1,Prosperidad,0,B1,SH1",
        "frequencies.txt": "T1,07:00:00,22:00:00,600",
        "shapes.txt": "SH1,40.419,-3.693,1,0",
        "stop_times.txt": "T1,07:00:00,07:00:00,100,1,0",
    }
    with zipfile.ZipFile(buffer, "w") as zf:
        for nombre, texto in tablas.items():
            zf.writestr(nombre, texto.encode("utf-8"))
    return buffer.getvalue()


def test_calcular_hashes_operativos_excluye_agency_y_feed_info():
    """Verifica que solo se auditan las 8 tablas operativas y se excluyen agency.txt y feed_info.txt."""
    zip_bytes = _crear_zip_gtfs_sintetico()
    hashes = sync_cf._calcular_hashes_operativos_zip(zip_bytes)

    assert len(hashes) == 8
    assert set(hashes.keys()) == set(sync_cf.TABLAS_GTFS_OPERATIVAS)
    assert "agency.txt" not in hashes
    assert "feed_info.txt" not in hashes

def test_auditoria_gtfs_ignora_cambios_en_agency(tmp_path, monkeypatch):
    """Comprueba que cambiar solo agency.txt no dispara reconstrucción del maestro GTFS."""
    dir_raw = tmp_path / "raw"
    dir_proc = tmp_path / "processed"
    dir_cuar = dir_proc / "cuarentena"
    dir_vers = dir_proc / "versiones_gtfs"
    (dir_raw / "gtfs").mkdir(parents=True)
    dir_proc.mkdir(parents=True)

    zip_v1 = _crear_zip_gtfs_sintetico(contenido_agency="EMT,Telefono_Antiguo")
    with zipfile.ZipFile(io.BytesIO(zip_v1), "r") as zf:
        for nombre in sync_cf.TABLAS_GTFS_OPERATIVAS:
            (dir_raw / "gtfs" / nombre).write_bytes(zf.read(nombre))

    monkeypatch.setattr(sync_cf, "DIR_RAW", dir_raw)
    monkeypatch.setattr(sync_cf, "DIR_PROCESSED", dir_proc)
    monkeypatch.setattr(sync_cf, "DIR_CUARENTENA", dir_cuar)
    monkeypatch.setattr(sync_cf, "DIR_VERSIONES_GTFS", dir_vers)
    monkeypatch.setattr(sync_cf, "RUTA_HISTORIAL_GTFS", dir_vers / "historial_versiones_gtfs.json")

    zip_v2 = _crear_zip_gtfs_sintetico(contenido_agency="EMT,Telefono_Nuevo_900")
    with patch.object(sync_cf, "_descargar_zip_gtfs_oficial", return_value=zip_v2):
        hubo_cambio = sync_cf.auditar_y_actualizar_gtfs_diario()

    assert hubo_cambio is False
    assert (dir_vers / "historial_versiones_gtfs.json").exists()

def test_auditoria_gtfs_reconstruye_ante_cambio_en_calendar(tmp_path, monkeypatch):
    """Valida respaldo previo, archivado versionado y reconstrucción al cambiar calendar.txt."""
    dir_raw = tmp_path / "raw"
    dir_proc = tmp_path / "processed"
    dir_cuar = dir_proc / "cuarentena"
    dir_vers = dir_proc / "versiones_gtfs"
    (dir_raw / "gtfs").mkdir(parents=True)
    dir_proc.mkdir(parents=True)

    zip_v1 = _crear_zip_gtfs_sintetico(contenido_calendar="S1,1,1,1,1,1,0,0,20260101,20261220")
    with zipfile.ZipFile(io.BytesIO(zip_v1), "r") as zf:
        for nombre in sync_cf.TABLAS_GTFS_OPERATIVAS:
            (dir_raw / "gtfs" / nombre).write_bytes(zf.read(nombre))

    maestro_inicial = dir_proc / "maestro_gtfs.parquet"
    maestro_inicial.write_bytes(b"MAESTRO_V1_BYTES")

    monkeypatch.setattr(sync_cf, "DIR_RAW", dir_raw)
    monkeypatch.setattr(sync_cf, "DIR_PROCESSED", dir_proc)
    monkeypatch.setattr(sync_cf, "DIR_CUARENTENA", dir_cuar)
    monkeypatch.setattr(sync_cf, "DIR_VERSIONES_GTFS", dir_vers)
    monkeypatch.setattr(sync_cf, "RUTA_HISTORIAL_GTFS", dir_vers / "historial_versiones_gtfs.json")

    zip_navidad = _crear_zip_gtfs_sintetico(contenido_calendar="S1,1,1,1,1,1,0,0,20261221,20270107")

    def _simular_pipeline(cmd, check=True):
        if "construir_maestro_gtfs.py" in cmd[-1]:
            maestro_inicial.write_bytes(b"MAESTRO_NAVIDAD_V2_BYTES")

    with patch.object(sync_cf, "_descargar_zip_gtfs_oficial", return_value=zip_navidad), \
         patch.object(sync_cf.subprocess, "run", side_effect=_simular_pipeline):
        hubo_cambio = sync_cf.auditar_y_actualizar_gtfs_diario()

    assert hubo_cambio is True
    respaldos = list(dir_vers.glob("maestro_gtfs_previo_*.parquet"))
    versionados = list(dir_vers.glob("maestro_gtfs_20*.parquet"))
    assert len(respaldos) == 1
    assert next(iter(respaldos)).read_bytes() == b"MAESTRO_V1_BYTES"
    assert len(versionados) == 1
    assert next(iter(versionados)).read_bytes() == b"MAESTRO_NAVIDAD_V2_BYTES"

def test_anexar_parquet_evita_duplicados(tmp_path):
    """Comprueba que _anexar_parquet deduplica registros repetidos por clave compuesta."""
    ruta_pq = tmp_path / "meteo_test.parquet"
    df1 = pd.DataFrame([
        {"timestamp_captura_utc": "2026-11-20T10:00:00Z", "temperatura_c": 12.5},
        {"timestamp_captura_utc": "2026-11-20T10:15:00Z", "temperatura_c": 13.0},
    ])
    df2 = pd.DataFrame([
        {"timestamp_captura_utc": "2026-11-20T10:15:00Z", "temperatura_c": 13.1},
        {"timestamp_captura_utc": "2026-11-20T10:30:00Z", "temperatura_c": 13.4},
    ])

    sync_cf._anexar_parquet(df1, ruta_pq, ["timestamp_captura_utc"])
    total = sync_cf._anexar_parquet(df2, ruta_pq, ["timestamp_captura_utc"])

    assert total == 3
    df_final = pd.read_parquet(ruta_pq)
    assert float(df_final.loc[df_final["timestamp_captura_utc"] == "2026-11-20T10:15:00Z", "temperatura_c"].iloc[0]) == 13.1

def test_reconciliar_cuarentenas_gtfs_rescate_y_purga(tmp_path, monkeypatch):
    """Verifica que reconciliar_cuarentenas_gtfs elimina archivos obsoletos al rescatarse los registros."""
    dir_proc = tmp_path / "processed"
    dir_cuar = dir_proc / "cuarentena"
    dir_cuar.mkdir(parents=True)
    monkeypatch.setattr(sync_cf, "DIR_PROCESSED", dir_proc)
    monkeypatch.setattr(sync_cf, "DIR_CUARENTENA", dir_cuar)

    q_trips = dir_cuar / "quarantine_trips.csv"
    pd.DataFrame([
        {"trip_id": "FE8420011", "route_id": "842"},
        {"trip_id": "FE8420012", "route_id": "842"},
    ]).to_csv(q_trips, index=False)

    q_freqs = dir_cuar / "quarantine_frequencies.csv"
    pd.DataFrame([
        {"trip_id": "FE8420011", "headway_secs": 300},
        {"trip_id": "T_ROTO_999", "headway_secs": 600},
    ]).to_csv(q_freqs, index=False)

    claves_previas = sync_cf._leer_claves_cuarentena()

    ruta_maestro = dir_proc / "maestro_gtfs.parquet"
    pd.DataFrame([
        {"trip_id": "FE8420011", "route_id": "842"},
        {"trip_id": "FE8420012", "route_id": "842"},
    ]).to_parquet(ruta_maestro, index=False)

    rescatados = sync_cf.reconciliar_cuarentenas_gtfs(claves_previas, ruta_maestro)

    assert rescatados == 3
    assert not q_trips.exists()
    assert q_freqs.exists()
    df_restante = pd.read_csv(q_freqs)
    assert list(df_restante["trip_id"]) == ["T_ROTO_999"]

def test_archivar_tabla_d1_a_hf_flujo_transaccional(tmp_path):
    """Verifica fusión deduplicada, commit en Hugging Face y purga posterior en Cloudflare D1."""
    mock_api = MagicMock()
    mock_api.token = "hf_test_token"

    # Simular que ya existía un registro previo en Hugging Face
    pq_remoto_previo = tmp_path / "meteo_madrid_20261121.parquet"
    pd.DataFrame([
        {"timestamp_captura_utc": "2026-11-21T10:00:00Z", "temperatura_c": 11.2},
    ]).to_parquet(pq_remoto_previo, index=False)

    # Simular 2 lotes en Cloudflare D1: primero 2 filas nuevas (IDs 41 y 42) y luego vacío
    resp_export_1 = MagicMock()
    resp_export_1.json.return_value = {
        "rows": [
            {"id": 41, "timestamp_captura_utc": "2026-11-21T10:00:00Z", "temperatura_c": 11.3},
            {"id": 42, "timestamp_captura_utc": "2026-11-21T10:15:00Z", "temperatura_c": 11.8},
        ]
    }
    resp_export_vacio = MagicMock()
    resp_export_vacio.json.return_value = {"rows": list()}
    resp_purge = MagicMock()

    with patch.object(archivar_hf, "hf_hub_download", return_value=str(pq_remoto_previo)), \
         patch.object(archivar_hf.requests, "get", side_effect=[resp_export_1, resp_export_vacio]), \
         patch.object(archivar_hf.requests, "post", return_value=resp_purge) as mock_post:
        total = archivar_hf.archivar_tabla_d1_a_hf(
            mock_api,
            "HerasDuarte/emt-madrid-realtime-data",
            "https://worker.test",
            "secret_token",
            "meteo_madrid",
        )

    assert total == 2
    mock_api.create_commit.assert_called_once()
    mock_post.assert_called_once()
    assert mock_post.call_args.kwargs["json"] == {"table": "meteo_madrid", "max_id": 42}

def test_archivar_tabla_d1_a_hf_no_purga_si_falla_hf():
    """Garantiza que nunca se purga Cloudflare D1 si falla la subida a Hugging Face."""
    mock_api = MagicMock()
    mock_api.token = "hf_test_token"
    mock_api.create_commit.side_effect = RuntimeError("Error simulado de red en Hugging Face")

    resp_export = MagicMock()
    resp_export.json.return_value = {
        "rows": [
            {"id": 99, "timestamp_captura_utc": "2026-11-21T12:00:00Z", "temperatura_c": 14.0},
        ]
    }

    with patch.object(archivar_hf, "_descargar_fichero_remoto_si_existe", return_value=False), \
         patch.object(archivar_hf.requests, "get", return_value=resp_export), \
         patch.object(archivar_hf.requests, "post") as mock_post:
        with pytest.raises(RuntimeError, match="Error simulado"):
            archivar_hf.archivar_tabla_d1_a_hf(
                mock_api,
                "HerasDuarte/emt-madrid-realtime-data",
                "https://worker.test",
                "secret_token",
                "meteo_madrid",
            )

    mock_post.assert_not_called()


def test_respaldar_snapshot_gtfs_en_hf_detecta_cambios(tmp_path):
    """Verifica que respaldar_snapshot_gtfs_en_hf archiva el ZIP en HF solo cuando cambian las 8 tablas."""
    mock_api = MagicMock()
    mock_api.token = "hf_test_token"

    zip_v1 = _crear_zip_gtfs_sintetico(contenido_calendar="S1,1,1,1,1,1,0,0,20260101,20261220")
    hashes_v1 = archivar_hf._calcular_hashes_operativos_zip(zip_v1)

    hist_file = tmp_path / "historial_gtfs_nube.json"
    hist_file.write_text(
        json.dumps([{"version_tag": "20261120", "hashes_tablas": hashes_v1}]),
        encoding="utf-8",
    )

    # Caso 1: Sin cambios en las 8 tablas (aunque cambie agency.txt) -> no sube nada a HF
    zip_solo_agency = _crear_zip_gtfs_sintetico(
        contenido_calendar="S1,1,1,1,1,1,0,0,20260101,20261220",
        contenido_agency="EMT,Nuevo_Telefono_900",
    )
    with patch.object(archivar_hf, "_descargar_zip_gtfs_oficial", return_value=zip_solo_agency), \
         patch.object(archivar_hf, "hf_hub_download", return_value=str(hist_file)):
        subido_1 = archivar_hf.respaldar_snapshot_gtfs_en_hf(mock_api, "HerasDuarte/emt-madrid-realtime-data")

    assert subido_1 is False
    mock_api.create_commit.assert_not_called()

    # Caso 2: Cambio real en calendar.txt (ej. horario de Navidad) -> archiva ZIP + historial en HF
    zip_navidad = _crear_zip_gtfs_sintetico(contenido_calendar="S1,1,1,1,1,1,0,0,20261221,20270107")
    with patch.object(archivar_hf, "_descargar_zip_gtfs_oficial", return_value=zip_navidad), \
         patch.object(archivar_hf, "hf_hub_download", return_value=str(hist_file)):
        subido_2 = archivar_hf.respaldar_snapshot_gtfs_en_hf(mock_api, "HerasDuarte/emt-madrid-realtime-data")

    assert subido_2 is True
    mock_api.create_commit.assert_called_once()
    rutas_subidas = [op.path_in_repo for op in mock_api.create_commit.call_args.kwargs["operations"]]
    assert any(r.startswith("gtfs_snapshots/gtfs_") and r.endswith(".zip") for r in rutas_subidas)
    assert "gtfs_snapshots/historial_gtfs_nube.json" in rutas_subidas

def test_descargar_historico_desde_hf_incremental(tmp_path, monkeypatch):
    """Verifica descarga incremental desde Hugging Face evitando redescargar históricos ya presentes."""
    dir_raw = tmp_path / "raw"
    dir_vers_raw = dir_raw / "versiones_gtfs"
    (dir_raw / "realtime" / "emt").mkdir(parents=True)
    dir_vers_raw.mkdir(parents=True)

    # Simular que el día antiguo y el ZIP previo ya existen en disco local
    (dir_raw / "realtime" / "emt" / "emt_llegadas_20261118.parquet").write_bytes(b"PARQUET_ANTIGUO_OK")
    (dir_vers_raw / "gtfs_20261120.zip").write_bytes(b"ZIP_ANTIGUO_OK")

    monkeypatch.setattr(descargar_hf, "DIR_RAW", dir_raw)
    monkeypatch.setattr(descargar_hf, "DIR_VERSIONES_GTFS_RAW", dir_vers_raw)

    mock_api = MagicMock()
    mock_api.token = "hf_test_token"
    mock_api.list_repo_files.return_value = [
        "README.md",
        "realtime/emt/emt_llegadas_20261118.parquet",
        "realtime/emt/emt_llegadas_20261121.parquet",
        "gtfs_snapshots/gtfs_20261120.zip",
        "gtfs_snapshots/historial_gtfs_nube.json",
    ]

    cache_dir = tmp_path / "hf_cache"
    cache_dir.mkdir()

    def _simular_descarga_hf(repo_id, filename, repo_type, token):
        destino_cache = cache_dir / Path(filename).name
        destino_cache.write_bytes(f"CONTENIDO_{Path(filename).name}".encode("utf-8"))
        return str(destino_cache)

    with patch.object(descargar_hf, "_obtener_cliente_hf", return_value=(mock_api, "HerasDuarte/emt-madrid-realtime-data")), \
         patch.object(descargar_hf, "hf_hub_download", side_effect=_simular_descarga_hf):
        resumen = descargar_hf.descargar_historico_desde_hf(forzar_actualizacion=False)

    # Solo debe descargar el Parquet del día más reciente (20261121) y refrescar el JSON de historial
    assert resumen["parquets_actualizados"] == 1
    assert resumen["snapshots_gtfs_actualizados"] == 1
    assert (dir_raw / "realtime" / "emt" / "emt_llegadas_20261118.parquet").read_bytes() == b"PARQUET_ANTIGUO_OK"
    assert (dir_raw / "realtime" / "emt" / "emt_llegadas_20261121.parquet").read_bytes() == b"CONTENIDO_emt_llegadas_20261121.parquet"
    assert (dir_vers_raw / "historial_gtfs_nube.json").exists()


# ==============================================================================
# 4. PRUEBAS DE UTILIDADES CENTRALIZADAS, VALIDACIONES Y CATÁLOGO DASHBOARD
# ==============================================================================


def test_utilidades_horario_madrid_y_haversine():
    """Valida formateo CET/CEST, clasificación LA/SA/FE y Haversine."""
    assert formatear_hora_madrid(None) == "Sin datos"
    assert formatear_hora_madrid("2026-11-24T12:00:00Z") == "24/11/2026 13:00:00"
    assert formatear_hora_madrid("2026-07-15T12:00:00Z") == "15/07/2026 14:00:00"
    assert formatear_hora_madrid("fecha-invalida") == "fecha-invalida"

    # Martes 24/11/2026 -> LA | Sábado 28/11/2026 -> SA | Domingo 29/11/2026 -> FE
    assert extraer_contexto_madrid("2026-11-24T12:00:00Z") == ("LA", 13)
    assert extraer_contexto_madrid("2026-11-28T12:00:00Z") == ("SA", 13)
    assert extraer_contexto_madrid("2026-11-29T12:00:00Z") == ("FE", 13)

    assert calcular_distancia_haversine(40.4168, -3.7038, 40.4168, -3.7038) == pytest.approx(0.0)
    dists = calcular_distancia_haversine(
        40.4192, -3.6931, np.array([40.4168, 40.4192]), np.array([-3.7038, -3.6931])
    )
    assert 800.0 < float(dists[0]) < 1100.0
    assert float(dists[1]) == pytest.approx(0.0)


def test_trafico_filtra_porcentajes_fuera_rango_y_xml_corrupto():
    """Verifica saneamiento >100%, XML corrupto seguro, timestamp_trafico y DataFrames vacíos."""
    xml_anomalo = """<?xml version="1.0" encoding="UTF-8"?>
    <pms>
      <fecha_hora>25/11/2026 11:00:00</fecha_hora>
      <pm>
        <idelem>PM43012</idelem>
        <descripcion>Sensor anomalo</descripcion>
        <tipo_elem>URB</tipo_elem>
        <intensidad>-10</intensidad>
        <ocupacion>150</ocupacion>
        <carga>189</carga>
        <nivelServicio>2</nivelServicio>
        <velocidad>40</velocidad>
        <error>N</error>
        <st_x>441000</st_x>
        <st_y>4475000</st_y>
      </pm>
    </pms>"""
    xml_b64 = base64.b64encode(gzip.compress(xml_anomalo.encode("utf-8"))).decode("ascii")
    df_sano = parsear_xml_trafico_gzip(xml_b64, "2026-11-25T10:00:00Z")

    assert len(df_sano) == 1
    assert np.isnan(df_sano.iloc[0]["intensidad"])
    assert np.isnan(df_sano.iloc[0]["ocupacion"])
    assert np.isnan(df_sano.iloc[0]["carga"])
    assert float(df_sano.iloc[0]["nivelServicio"]) == 2.0

    # XML corrupto o vacío debe devolver DataFrame vacío sin abortar el flujo
    assert parsear_xml_trafico_gzip("", "2026-11-25T10:00:00Z").empty
    corrupto_b64 = base64.b64encode(b"NO_ES_GZIP").decode("ascii")
    assert parsear_xml_trafico_gzip(corrupto_b64, "2026-11-25T10:00:00Z").empty

    # Validar que timestamp_trafico en vincular_trafico_a_paradas es texto real y tolera vacíos
    df_stops = pd.DataFrame({"stop_id": ["923"], "stop_lat": [40.42], "stop_lon": [-3.69]})
    df_sens = pd.DataFrame(
        {
            "timestamp_trafico": ["25/11/2026 11:00:00"],
            "idelem": ["S1"],
            "carga": [45.0],
            "ocupacion": [20.0],
            "intensidad": [600.0],
            "nivel_servicio": [1.0],
            "lat": [40.4205],
            "lon": [-3.6905],
        }
    )
    df_vinc = vincular_trafico_a_paradas(df_stops, df_sens)
    assert isinstance(df_vinc.loc[0, "timestamp_trafico"], str)
    assert df_vinc.loc[0, "timestamp_trafico"] == "25/11/2026 11:00:00"

    df_vacio = vincular_trafico_a_paradas(df_stops, df_sens.iloc[0:0])
    assert df_vacio.empty
    assert "timestamp_trafico" in df_vacio.columns


def test_errores_red_meteorologia_y_autenticacion_emt(monkeypatch, tmp_path):
    """Valida errores descriptivos ante respuestas incompletas de Open-Meteo y EMT."""
    class RespSinCurrent:
        def raise_for_status(self):
            pass

        def json(self):
            return {"status": "ok"}

    monkeypatch.setattr(
        "src.meteorologia.requests.get", lambda *args, **kwargs: RespSinCurrent()
    )
    with pytest.raises(ValueError, match="current"):
        obtener_meteorologia_actual()

    ruta_stops = tmp_path / "stops_limpio.csv"
    pd.DataFrame({"stop_id": ["923"], "en_alta_densidad_real": [True]}).to_csv(
        ruta_stops, index=False
    )
    monkeypatch.setenv("EMT_CLIENT_ID", "id_test")
    monkeypatch.setenv("EMT_PASSKEY", "key_test")
    monkeypatch.setattr("src.emt_realtime.RUTA_STOPS_PROCESADO", ruta_stops)
    monkeypatch.setattr("src.emt_realtime.RUTA_ESTADO_CUOTA", tmp_path / "cuota.json")

    class RespSinToken:
        def raise_for_status(self):
            pass

        def json(self):
            return {"code": "00", "data": [{}]}

    monkeypatch.setattr(
        "src.emt_realtime.requests.get", lambda *args, **kwargs: RespSinToken()
    )
    cliente = ClienteEMTRealtime(limite_ciclo=10)
    assert cliente.paradas_rotativas == ["923"]
    with pytest.raises(RuntimeError, match="accessToken"):
        cliente._autenticar()


def test_generar_catalogo_dashboard_completo(tmp_path):
    """Verifica la generación de los 5 Parquet ligeros y sus cálculos derivados."""
    dir_gtfs = tmp_path / "gtfs"
    dir_out = tmp_path / "catalogo_out"
    dir_gtfs.mkdir()

    (dir_gtfs / "routes.txt").write_text(
        "route_id,agency_id,route_short_name,route_long_name,route_color\n"
        "023,EMT,23,Plaza Mayor - Villaverde,0178BC\n",
        encoding="utf-8",
    )
    (dir_gtfs / "stops.txt").write_text(
        "stop_id,stop_name,stop_lat,stop_lon\n"
        "923,Plaza Mayor,40.415,-3.707\n"
        "924,Atocha,40.406,-3.691\n",
        encoding="utf-8",
    )
    (dir_gtfs / "calendar.txt").write_text(
        "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday\n"
        "LA,1,1,1,1,1,0,0\n",
        encoding="utf-8",
    )
    (dir_gtfs / "trips.txt").write_text(
        "route_id,service_id,trip_id,trip_headsign,direction_id,shape_id\n"
        "023,LA,T23_0,Villaverde,0,023_A\n",
        encoding="utf-8",
    )
    (dir_gtfs / "stop_times.txt").write_text(
        "trip_id,arrival_time,departure_time,stop_id,stop_sequence,shape_dist_traveled\n"
        "T23_0,08:00:00,08:00:00,923,1,0\n"
        "T23_0,08:10:00,08:10:00,924,2,2500.5\n",
        encoding="utf-8",
    )
    (dir_gtfs / "shapes.txt").write_text(
        "shape_id,shape_pt_lat,shape_pt_lon,shape_pt_sequence\n"
        "023_A,40.415,-3.707,1\n"
        "023_A,40.406,-3.691,2\n",
        encoding="utf-8",
    )
    (dir_gtfs / "frequencies.txt").write_text(
        "trip_id,start_time,end_time,headway_secs\n"
        "T23_0,08:00:00,09:59:59,600\n",
        encoding="utf-8",
    )

    archivos = gen_cat.construir_catalogo_dashboard(
        dir_gtfs=dir_gtfs, dir_salida=dir_out
    )

    assert len(archivos) == 5
    for ruta_pq in archivos.values():
        assert ruta_pq.exists()

    df_par = pd.read_parquet(archivos["paradas"])
    assert df_par.loc[df_par["stop_id"] == "923", "lineas"].iloc[0] == "23"

    df_rec = pd.read_parquet(archivos["recorridos_paradas"])
    assert float(df_rec.loc[df_rec["stop_id"] == "923", "min_desde_cabecera"].iloc[0]) == 0.0
    assert float(df_rec.loc[df_rec["stop_id"] == "924", "min_desde_cabecera"].iloc[0]) == 10.0

    df_freq = pd.read_parquet(archivos["frecuencias_oficiales"])
    assert set(df_freq["hora"].tolist()) == {8, 9}
    assert float(df_freq["headway_min"].iloc[0]) == 10.0


def test_archivar_nube_envia_token_en_cabecera_y_tolera_xml_corrupto():
    """Valida envío de X-Sync-Token en headers y tolerancia a XML corrupto en tráfico."""
    mock_api = MagicMock()
    mock_api.token = "hf_test_token"

    resp_export_1 = MagicMock()
    resp_export_1.json.return_value = {
        "rows": [
            {
                "id": 77,
                "timestamp_captura_utc": "2026-11-25T10:00:00Z",
                "xml_gzip_base64": "NO_VALIDO",
            }
        ]
    }
    resp_export_vacio = MagicMock()
    resp_export_vacio.json.return_value = {"rows": list()}
    resp_purge = MagicMock()

    with patch.object(
        archivar_hf.requests, "get", side_effect=[resp_export_1, resp_export_vacio]
    ) as mock_get, patch.object(
        archivar_hf.requests, "post", return_value=resp_purge
    ) as mock_post:
        total = archivar_hf.archivar_tabla_d1_a_hf(
            mock_api,
            "HerasDuarte/emt-madrid-realtime-data",
            "https://worker.test",
            "mi_secreto_sync",
            "trafico_xml_raw",
        )

    assert total == 1
    assert mock_get.call_args_list[0].kwargs["headers"]["X-Sync-Token"] == "mi_secreto_sync"
    assert "token" not in mock_get.call_args_list[0].kwargs["params"]
    assert mock_post.call_args.kwargs["headers"]["X-Sync-Token"] == "mi_secreto_sync"
    assert "params" not in mock_post.call_args.kwargs



def test_unitario_features_trafico_utils():
    """Valida los cálculos matemáticos puros de fricción y régimen de tráfico ante casos límite."""
    # Caso 1: Intensidad cero (evita división por cero y evalúa fricción)
    friccion_cero = calcular_indice_friccion(
        ocupacion=np.array([50.0]),
        carga=np.array([80.0]),
        intensidad=np.array([0.0])
    )
    assert float(friccion_cero[0]) == pytest.approx(4000.0) # (50 * 80) / max(0, 1)

    # Caso 2: Clasificación de regímenes de tráfico
    cargas = np.array([20.0, 50.0, 80.0, 20.0])
    intensidades = np.array([10.0, 300.0, 50.0, 500.0])
    regimenes = calcular_regimen_trafico(cargas, intensidades)

    assert regimenes[0] == "Libre"                   # Carga baja, intensidad baja
    assert regimenes[1] == "Saturado_Con_Movimiento" # Carga media-alta, intensidad alta
    assert regimenes[2] == "Colapso_Estatico"        # Carga alta (>=70), intensidad baja (<200)
    assert regimenes[3] == "Fluido"                  # Carga baja (<40), intensidad alta (>=200)


def test_logica_negocio_nuevas_features(tmp_path):
    """Valida volumen_viajes_bloque e indice_rotacion_bloque directamente en limpiar_trips."""
    df_routes = pd.DataFrame({"route_id": ["001"]})
    df_cal = pd.DataFrame({"service_id": ["LA"]})
    df_shapes = pd.DataFrame({"shape_id": ["001_A"]})
    df_trips = pd.DataFrame(
        {
            "route_id": ["1", "1", "1"],
            "service_id": ["LA", "LA", "LA"],
            "trip_id": ["T1", "T2", "T3"],
            "trip_headsign": ["SOL", "SOL", "SOL"],
            "direction_id": [0, 0, 0],
            "block_id": ["B1", "B1", "B2"],
            "shape_id": ["001_A", "001_A", "001_A"],
        }
    )

    df_res = limpiar_trips(df_trips, df_routes, df_cal, df_shapes, output_dir=tmp_path)
    assert len(df_res) == 3
    assert list(df_res["volumen_viajes_bloque"]) == [2, 2, 1]
    assert list(df_res["indice_rotacion_bloque"]) == pytest.approx([0.5, 1.0, 1.0])


def test_detectar_huecos_temporales():
    import pytest

    from src.utils import detectar_huecos_temporales

    df = pd.DataFrame(
        {
            "timestamp_captura_utc": [
                "2026-12-08T10:30:00Z",
                "2026-12-08T10:00:00Z",
                "2026-12-08T10:15:00Z",
                "2026-12-08T10:15:00Z",
                None,
            ]
        }
    )
    huecos = detectar_huecos_temporales(df, umbral_min=15)
    assert list(huecos.columns) == ["inicio_utc", "fin_utc", "duracion_min"]
    assert len(huecos) == 0

    df_con_hueco = pd.DataFrame(
        {
            "timestamp_captura_utc": [
                "2026-12-08T10:46:00Z",
                "2026-12-08T10:00:00Z",
                "2026-12-08T10:15:00Z",
                "2026-12-08T10:15:00Z",
            ]
        }
    )
    huecos = detectar_huecos_temporales(df_con_hueco, umbral_min=15)
    assert len(huecos) == 1
    assert huecos.loc[0, "inicio_utc"] == pd.Timestamp("2026-12-08T10:15:00Z")
    assert huecos.loc[0, "fin_utc"] == pd.Timestamp("2026-12-08T10:46:00Z")
    assert huecos.loc[0, "duracion_min"] == 31.0

    for n in (0, 1):
        vacio = detectar_huecos_temporales(df_con_hueco.iloc[:n], umbral_min=15)
        assert vacio.empty
        assert list(vacio.columns) == ["inicio_utc", "fin_utc", "duracion_min"]

    with pytest.raises(ValueError):
        detectar_huecos_temporales(pd.DataFrame({"otra": []}), umbral_min=15)
    with pytest.raises(ValueError):
        detectar_huecos_temporales(df_con_hueco, umbral_min=0)

def test_limpiar_trafico_realtime():
    import polars as pl

    from src.limpieza import limpiar_trafico_realtime

    df_raw = pl.DataFrame(
        {
            "timestamp_trafico": ["2026-12-10 08:30:00", None, "2026-12-10 08:30:00", "2026-12-10 08:30:00"],
            "timestamp_captura_utc": [
                "2026-12-10T07:30:00Z",
                "2026-12-01T07:30:00Z",
                "2026-12-10T07:30:00Z",
                "2026-12-10T07:30:00Z",
            ],
            "idelem": [" s101 ", "s101", "s101", "s202"],
            "descripcion": ["Paseo Castellana", "Paseo Castellana", "Paseo Castellana", "M-30 Sur"],
            "intensidad": [1200.0, -1.0, 1200.0, 64000.0],
            "ocupacion": [25.0, -1.0, 25.0, 85.0],
            "carga": [60.0, 145.0, 60.0, 90.0],
            "nivel_servicio": [2.0, None, 2.0, 3.0],
            "velocidad_trafico": [None, None, None, 15.0],
            "lat": [40.435, None, 40.435, 40.395],
            "lon": [-3.688, None, -3.688, -3.675],
        }
    )

    limpio = limpiar_trafico_realtime(df_raw)
    assert limpio.height == 3  # Deduplica (2026-12-10T07:30:00Z, S101)
    assert "velocidad_trafico" not in limpio.columns

    # Propagación de coordenadas para S101 en la fila sin lat/lon original
    fila_prop = limpio.filter(pl.col("timestamp_captura_utc") == "2026-12-01T07:30:00Z").to_dicts()[0]
    assert fila_prop["idelem"] == "S101"
    assert abs(fila_prop["lat"] - 40.435) < 1e-4
    assert fila_prop["intensidad"] is None  # -1 anulado
    assert fila_prop["ocupacion"] is None  # -1 anulado
    assert fila_prop["carga"] == 100.0  # 145 acotado a 100

    # Rebote electrónico > 15.000 anulado en S202
    fila_s202 = limpio.filter(pl.col("idelem") == "S202").to_dicts()[0]
    assert fila_s202["intensidad"] is None

    # Comprobar que existen los 5 predictores sintéticos
    for col in [
        "trafico_indice_friccion",
        "trafico_ratio_carga_intensidad",
        "trafico_regimen",
        "hora_decimal_madrid",
        "es_fin_de_semana",
    ]:
        assert col in limpio.columns


def test_calcular_entorno_idw_paradas():
    from src.utils import calcular_entorno_idw_paradas

    df_paradas = pd.DataFrame(
        {
            "stop_id": ["P1", "P2"],
            "stop_lat": [40.4200, 40.5500],
            "stop_lon": [-3.7000, -3.8500],
        }
    )
    df_sensores = pd.DataFrame(
        {
            "idelem": ["S1", "S2"],
            "lat": [40.4205, 40.4220],
            "lon": [-3.7002, -3.7010],
            "carga": [80.0, 20.0],
            "ocupacion": [40.0, 10.0],
            "intensidad": [1000.0, 500.0],
            "trafico_indice_friccion": [3.2, 0.2],
            "nivel_servicio": [2, 0] ,
        }
    )

    res = calcular_entorno_idw_paradas(df_paradas, df_sensores, radio_m=500.0)
    assert res.loc[0, "trafico_n_sensores_radio"] == 2
    assert res.loc[0, "trafico_carga_entorno"] > 50.0  # Más peso al sensor S1 (más cercano)
    assert res.loc[0, "trafico_nivel_servicio_max"] == 2
    assert res.loc[0, "trafico_presion_entorno"] > 0.0
    assert res.loc[1, "trafico_n_sensores_radio"] == 0
    assert pd.isna(res.loc[1, "trafico_carga_entorno"])


def test_enviar_notificacion_telegram(monkeypatch):
    from src.utils import enviar_notificacion_telegram

    # Sin credenciales devuelve False sin realizar peticiones
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    assert enviar_notificacion_telegram("Prueba") is False

    # Con credenciales realiza POST al endpoint oficial de Telegram
    llamadas = []

    class RespDummy:
        def raise_for_status(self):
            return None

    def fake_post(url, json, timeout):
        llamadas.append((url, json, timeout))
        return RespDummy()

    monkeypatch.setattr("src.utils.requests.post", fake_post)
    ok = enviar_notificacion_telegram("Mensaje OK", bot_token="123:ABC", chat_id="999")
    assert ok is True
    assert len(llamadas) == 1
    assert llamadas[0][0].endswith("/bot123:ABC/sendMessage")
    assert llamadas[0][1]["chat_id"] == "999"
    assert llamadas[0][1]["text"] == "Mensaje OK"


def test_limpiar_meteorologia_realtime():
    import polars as pl

    from src.limpieza import limpiar_meteorologia_realtime

    df_raw = pl.DataFrame(
        {
            "timestamp_captura_utc": [
                "2026-12-10T08:00:00Z",
                "2026-12-10T08:15:00Z",
                "2026-12-10T08:15:00Z",  # duplicado UTC (se conserva keep='last')
            ],
            "timestamp_meteo_local": [
                "2026-12-10 09:00:00",
                "2026-12-10 09:15:00",
                "2026-12-10 09:15:00",
            ],
            "temperatura_c": [4.0, 95.0, 3.5],  # 95.0 fuera de dominio -> None
            "sensacion_termica_c": [2.0, 1.5, 1.0],
            "humedad_relativa_pct": [-5.0, 110.0, 108.0],  # -5 -> None, 108 -> 100.0
            "es_de_dia": [1,1,1],
            "precipitacion_mm": [0.0, 0.8, 1.2],
            "lluvia_mm": [0.0, 0.8, 1.2],
            "nevadas_cm": [0.0, 0.0, 0.0],
            "visibilidad_m": [10000.0, 3000.0, 2500.0],
            "codigo_tiempo_wmo": [3,61,63],
            "velocidad_viento_kmh": [10.0, 25.0, 22.0],
            "rachas_viento_kmh": [18.0, 40.0, 38.0],
        }
    )

    limpio = limpiar_meteorologia_realtime(df_raw)
    assert limpio.height == 2
    assert "codigo_tiempo_wmo" not in limpio.columns
    assert "viento_velocidad_kmh" in limpio.columns

    filas = limpio.to_dicts()
    # Primera fila (08:00 UTC -> 09:00 Madrid, seco, frío intenso < 5°C)
    assert filas[0]["humedad_relativa_pct"] is None
    assert filas[0]["meteo_regimen_lluvia"] == "Seco"
    assert filas[0]["meteo_regimen_termico"] == "Frio_Intenso"
    assert filas[0]["meteo_calzada_mojada"] == 0

    # Segunda fila deduplicada (08:15 UTC ->keep='last' con temperatura 3.5°C, lluvia moderada 1.2 mm, baja visibilidad)
    assert abs(filas[1]["temperatura_c"] - 3.5) < 1e-4
    assert filas[1]["humedad_relativa_pct"] == 100.0
    assert filas[1]["meteo_regimen_lluvia"] == "Lluvia_Moderada"
    assert filas[1]["meteo_calzada_mojada"] == 1
    assert filas[1]["meteo_baja_visibilidad"] == 1
    assert filas[1]["meteo_alerta_viento"] == 1
    assert filas[1]["meteo_indice_adversidad"] > 0.0


def test_limpiar_llegadas_emt_realtime():
    import polars as pl

    from src.limpieza import limpiar_llegadas_emt_realtime

    df_raw = pl.DataFrame(
        {
            "session_id": ("SES_1",) * 8,
            "session_start_utc": ("2026-12-10T08:00:00Z",) * 8,
            "session_end_utc": ("2026-12-10T08:00:10Z",) * 8,
            "timestamp_captura_utc": (
                "2026-12-10T08:00:00Z",
                "2026-12-10T08:00:00Z",
                "2026-12-10T08:00:00Z",  # duplicado exacto de la fila 2
                "2026-12-10T08:00:00Z",  # autobús en cabecera (centinela 888888)
                "2026-12-10T08:00:00Z",  # sin estimación (centinela 999999) + distancia negativa
                "2026-12-10T08:00:00Z",  # cuarentena 1: stop_id vacío
                "2026-12-10T08:00:00Z",  # cuarentena 2: tiempo estimado corrupto (-15 s)
                "2026-12-10T08:00:00Z",  # cuarentena 3: parada/línea huérfana inexistente en GTFS
            ),
            "stop_id": (" 9 ", "9", "9", "9", "9", "  ", "9", "99999"),
            "line": ("1", "001", "001", "27", "N1", "1", "1", "999"),
            "destination": ("cristo rey", "moncloa", "moncloa", "", "cibeles", "x", "x", "x"),
            "bus_id": ("131", "142", "142", "501", "None", "1", "1", "1"),
            "estimate_arrive_sec": (300, 900, 900, 888888, 999999, 120, -15, 180),
            "distance_bus_m": (1000, 3000, 3000, 0, -1, 500, 500, 500),
            "position_type_bus": ("0", "0", "0", "1", "1", "0", "0", "0"),
            "is_head": ("False", "False", "False", "False", "False", "False", "False", "False"),
        }
    )

    df_maestro_mock = pl.DataFrame(
        {
            "stop_id": ("9", "9", "9"),
            "route_short_name": ("1", "27", "N1"),
            "tipo_jornada": ("LABORABLE", "LABORABLE", "LABORABLE"),
            "hora_entera": (9, 9, 9),
            "headway_medio_secs": (600.0, 480.0, 2100.0),
            "velocidad_teorica_kmh": (14.0, 13.0, 16.0),
        }
    )

    limpio, cuarentena = limpiar_llegadas_emt_realtime(df_raw, maestro_gtfs=df_maestro_mock)

    # 1. Verificación de cuarentena (3 registros rechazados con motivo explícito)
    assert cuarentena.height == 3
    motivos = set(cuarentena["motivo_cuarentena"].to_list())
    assert motivos == {
        "CLAVE_NULA_O_VACIA",
        "TIEMPO_ESTIMADO_FUERA_DE_DOMINIO",
        "PARADA_O_LINEA_HUERFANA_GTFS",
    }

    # 2. Deduplicación (5 válidos -> 4 filas) y purga de metadatos de sesión
    assert limpio.height == 4
    assert "session_id" not in limpio.columns
    assert "session_start_utc" not in limpio.columns
    assert "session_end_utc" not in limpio.columns

    # 3. Verificación por línea normalizada (zfill(3))
    fila_001_1 = limpio.filter((pl.col("line") == "001") & (pl.col("emt_orden_arribo_linea") == 1)).to_dicts()[0]
    fila_001_2 = limpio.filter((pl.col("line") == "001") & (pl.col("emt_orden_arribo_linea") == 2)).to_dicts()[0]
    fila_027 = limpio.filter(pl.col("line") == "027").to_dicts()[0]
    fila_n1 = limpio.filter(pl.col("line") == "N1").to_dicts()[0]

    assert fila_001_1["destination"] == "CRISTO REY"
    assert abs(fila_001_1["emt_espera_min"] - 5.0) < 1e-4
    assert abs(fila_001_1["emt_velocidad_aprox_kmh"] - 12.0) < 1e-3
    assert abs(fila_001_1["emt_exceso_espera_seg"] - 0.0) < 1e-3
    assert abs(fila_001_1["emt_deficit_velocidad_kmh"] - (-2.0)) < 1e-3

    assert abs(fila_001_2["emt_intervalo_entre_buses_seg"] - 600.0) < 1e-3
    assert abs(fila_001_2["emt_desviacion_headway_seg"] - 0.0) < 1e-3
    assert abs(fila_001_2["emt_ratio_regularidad"] - 1.0) < 1e-3
    assert fila_001_2["emt_exceso_espera_seg"] is None

    assert fila_027["is_head"] is True
    assert fila_027["estimate_arrive_sec"] is None
    assert fila_027["emt_estado_operativo"] == "En_Cabecera"
    assert fila_027["destination"] is None

    assert fila_n1["estimate_arrive_sec"] is None
    assert fila_n1["distance_bus_m"] is None
    assert fila_n1["bus_id"] is None
    assert fila_n1["emt_estado_operativo"] == "Sin_Estimacion"


def test_acoplamiento_y_particion_capa_silver():
    from datetime import datetime, timezone

    import polars as pl

    from src.utils import (
        acoplar_meteorologia_temporal,
        acoplar_trafico_idw_temporal,
        asignar_particion_temporal,
    )

    # 1. Dataset base de llegadas EMT en 3 días distintos
    df_emt = pl.DataFrame(
        {
            "stop_id": ("9", "9", "9", "9"),
            "line": ("001", "001", "001", "001"),
            "ts_emt_utc": (
                datetime(2026, 12, 10, 8, 12, tzinfo=timezone.utc),  # Día 1 -> train (tráfico 08:05 = 7 min atrás -> OK)
                datetime(2026, 12, 10, 9, 30, tzinfo=timezone.utc),  # Día 1 -> train (tráfico 08:05 = 85 min atrás -> > 15m -> None)
                datetime(2026, 12, 11, 8, 10, tzinfo=timezone.utc),  # Día 2 -> val
                datetime(2026, 12, 12, 8, 10, tzinfo=timezone.utc),  # Día 3 -> test
            ),
            "hora_decimal_madrid": (9.2, 10.5, 9.16, 9.16),
        }
    )

    df_maestro = pl.DataFrame(
        {
            "stop_id": ("9",),
            "stop_lat": (40.4200,),
            "stop_lon": (-3.7050,),
        }
    )

    # Dos sensores: uno muy cercano (~55 m) con carga 80 y otro más lejano (~220 m) con carga 20
    # Además un boletín futuro a las 08:15 con carga 99 que NO debe usarse a las 08:12 (backward)
    df_trafico = pl.DataFrame(
        {
            "timestamp_captura_utc": (
                "2026-12-10T08:05:00Z",
                "2026-12-10T08:05:00Z",
                "2026-12-10T08:15:00Z",
            ),
            "idelem": (101, 102, 101),
            "lat": (40.4205, 40.4220, 40.4205),
            "lon": (-3.7050, -3.7050, -3.7050),
            "carga": (80.0, 20.0, 99.0),
            "ocupacion": (40.0, 10.0, 90.0),
            "intensidad": (1200.0, 400.0, 2000.0),
            "trafico_indice_friccion": (3.2, 0.2, 9.0),
            "nivel_servicio": (2, 1, 3),
        }
    )

    df_meteo = pl.DataFrame(
        {
            "timestamp_captura_utc": (
                "2026-12-10T07:45:00Z",  # 27 min antes de 08:12 -> válido (< 60m); 105 min antes de 09:30 -> caducado
                "2026-12-10T09:40:00Z",  # futuro respecto a 09:30 -> no debe usarse
            ),
            "temperatura_c": (8.5, 14.0),
            "precipitacion_mm": (1.2, 0.0),
            "meteo_es_lluvia": (1, 0),
        }
    )


    res = acoplar_trafico_idw_temporal(df_emt, df_maestro, df_trafico, radio_m=500.0, tolerancia="15m")
    res = acoplar_meteorologia_temporal(res, df_meteo, tolerancia="60m")
    res = asignar_particion_temporal(res, col_ts="ts_emt_utc", ratio_train=0.5, ratio_val=0.25).sort("ts_emt_utc")

    filas = res.to_dicts()

    # Fila 0 (08:12): IDW pondera mucho más al sensor 101 (carga 80) que al 102 (carga 20), sin ver el 99 de las 08:15
    assert filas[0]["trafico_n_sensores_radio"] == 2
    assert 70.0 < filas[0]["trafico_carga_entorno"] < 80.0
    assert abs(filas[0]["temperatura_c"] - 8.5) < 1e-4
    assert filas[0]["meteo_es_lluvia"] == 1

    # Fila 1 (09:30): tanto tráfico (08:05 -> 85 min) como meteo (07:45 -> 105 min) superan tolerancia -> None
    assert filas[1]["trafico_carga_entorno"] is None
    assert filas[1]["temperatura_c"] is None

    # Partición cronológica estricta por días completos
    assert [f["split_temporal"] for f in filas] == ["train", "train", "val", "test"]


def test_preparar_y_entrenar_modelos():
    import numpy as np
    import polars as pl

    from src.modelos import (
        entrenar_y_comparar_candidatos,
        preparar_matriz_modelado,
        tabla_resumen_resultados,
    )

    rng = np.random.default_rng(42)
    n = 240
    splits = ["train"] * 160 + ["val"] * 40 + ["test"] * 40
    distancias = rng.uniform(50.0, 2500.0, size=n).astype(np.float32)
    cargas = rng.uniform(5.0, 95.0, size=n).astype(np.float32)
    lluvia = rng.choice([0.0, 2.5], size=n, p=[0.8, 0.2]).astype(np.float32)
    target_sim = (0.12 * distancias + 1.8 * cargas + 25.0 * lluvia + rng.normal(0, 15.0, size=n)).astype(np.float32)

    df_silver_mock = pl.DataFrame(
        {
            "split_temporal": splits,
            "emt_exceso_espera_seg": target_sim,
            "is_head": [False] * n,
            "hora_decimal_madrid": rng.uniform(6.0, 23.0, size=n).astype(np.float32),
            "hora_seno": rng.uniform(-1.0, 1.0, size=n).astype(np.float32),
            "hora_coseno": rng.uniform(-1.0, 1.0, size=n).astype(np.float32),
            "emt_headway_teorico_seg": np.full(n, 600.0, dtype=np.float32),
            "emt_orden_arribo_linea": np.ones(n, dtype=np.int8),
            "distance_bus_m": distancias,
            "gtfs_distancia_centro_km0_m": rng.uniform(500.0, 8000.0, size=n).astype(np.float32),
            "gtfs_saturacion_marquesina_15min": rng.uniform(1.0, 12.0, size=n).astype(np.float32),
            "gtfs_friccion_acumulada_m30": rng.uniform(0.0, 5.0, size=n).astype(np.float32),
            "gtfs_indice_sinuosidad": rng.uniform(1.0, 1.6, size=n).astype(np.float32),
            "gtfs_hub_conectividad_parada": rng.integers(1, 10, size=n, dtype=np.int16),
            "gtfs_velocidad_teorica_kmh": np.full(n, 13.0, dtype=np.float32),
            "es_fin_de_semana": [False] * n,
            "gtfs_en_alta_densidad_m30": [True] * n,
            "gtfs_es_cabecera_terminal": [False] * n,
            "line": rng.choice(["001", "027", "C1"], size=n),
            "tipo_jornada": ["LABORABLE"] * n,
            "trafico_n_sensores_radio": np.full(n, 5, dtype=np.int16),
            "trafico_dist_sensor_cercano_m": np.full(n, 120.0, dtype=np.float32),
            "trafico_carga_entorno": cargas,
            "trafico_ocupacion_entorno": cargas * 0.6,
            "trafico_intensidad_entorno": cargas * 15.0,
            "trafico_friccion_entorno": cargas * 0.05,
            "trafico_presion_entorno": cargas * 1.2,
            "trafico_nivel_servicio_max": np.ones(n, dtype=np.int8),
            "temperatura_c": np.full(n, 11.0, dtype=np.float32),
            "sensacion_termica_c": np.full(n, 10.5, dtype=np.float32),
            "humedad_relativa_pct": np.full(n, 65.0, dtype=np.float32),
            "precipitacion_mm": lluvia,
            "lluvia_mm": lluvia,
            "nevadas_cm": np.zeros(n, dtype=np.float32),
            "visibilidad_m": np.full(n, 10000.0, dtype=np.float32),
            "viento_velocidad_kmh": np.full(n, 10.0, dtype=np.float32),
            "viento_rachas_kmh": np.full(n, 18.0, dtype=np.float32),
            "meteo_precip_acum_1h_mm": lluvia,
            "meteo_delta_temp_1h": np.zeros(n, dtype=np.float32),
            "meteo_indice_adversidad": lluvia * 2.0,
            "meteo_es_lluvia": (lluvia > 0).astype(np.int8),
            "meteo_baja_visibilidad": np.zeros(n, dtype=np.int8),
            "meteo_alerta_viento": np.zeros(n, dtype=np.int8),
            "meteo_calzada_mojada": (lluvia > 0).astype(np.int8),
            "meteo_regimen_lluvia": np.where(lluvia > 0, "Llovizna_Debil", "Seco"),
            "meteo_regimen_termico": ["Fresco"] * n,

        }
    )

    dataset = preparar_matriz_modelado(df_silver_mock, target="emt_exceso_espera_seg", nivel="nivel_3_meteo")
    assert len(dataset.y_train) == 156 or len(dataset.y_train) > 140
    assert len(dataset.y_val) == 40
    assert len(dataset.y_test) == 40

    resultados, ganador = entrenar_y_comparar_candidatos(dataset, random_state=42, incluir_random_forest=False)
    df_res = tabla_resumen_resultados(resultados)
    assert len(resultados) == 3
    assert ganador.r2_test > 0.75
    assert {"Nivel", "Target", "Algoritmo", "MAE_Test_seg", "R2_Test"}.issubset(set(df_res.columns))


def test_inferencia_y_alternativas_ml(tmp_path):
    from pathlib import Path

    import joblib
    import pandas as pd
    from sklearn.dummy import DummyRegressor

    from src.modelos import (
        buscar_alternativas_en_vivo,
        cargar_artefacto_modelo,
        predecir_exceso_espera_punto,
    )

    ruta_modelo_real = Path("models/nivel_3_meteo_emt_exceso_espera_seg.joblib")
    if ruta_modelo_real.exists():
        artefacto = cargar_artefacto_modelo(ruta_modelo_real)
    else:
        reg_dummy = DummyRegressor(strategy="constant", constant=45.0)
        reg_dummy.fit([[10.0, 500.0]], [45.0])
        artefacto = {
            "columnas_num": ["hora_decimal_madrid", "distance_bus_m"],
            "columnas_cat": ["line", "tipo_jornada"],
            "modelo": reg_dummy,
        }
        ruta_tmp = tmp_path / "dummy.joblib"
        joblib.dump(artefacto, ruta_tmp)
        artefacto = cargar_artefacto_modelo(ruta_tmp)


    pred = predecir_exceso_espera_punto(
        artefacto,
        line="23",
        tipo_jornada="LABORABLE",
        hora_decimal_madrid=21.5,
        headway_teorico_seg=600.0,
        distance_bus_m=950.0,
        distancia_centro_km0_m=2800.0,
        en_alta_densidad_m30=True,
        hub_conectividad_parada=2,
        trafico_carga_entorno=28.0,
        trafico_n_sensores_radio=15,
        trafico_dist_sensor_cercano_m=120.0,
        temperatura_c=8.5,
        humedad_relativa_pct=65.0,
        precipitacion_mm=0.0,
        viento_velocidad_kmh=6.0,
    )
    assert "exceso_espera_seg" in pred
    assert "espera_total_pred_min" in pred
    assert pred["espera_total_pred_min"] >= 0.0

    # Validar búsqueda de alternativas origen -> destino y filtro 24h (línea 203)
    df_paradas_mock = pd.DataFrame(
        {
            "stop_id": ("923", "924", "546"),
            "stop_name": ("Puente Praga", "Antonio López", "La Latina"),
            "stop_lat": (40.3945, 40.3958, 40.4115),
            "stop_lon": (-3.7025, -3.7010, -3.7085),
        }
    )
    df_rec_mock = pd.DataFrame(
        {
            "line": ("035", "035", "203", "203"),
            "direction": (1, 1, 1, 1),
            "stop_id": ("924", "546", "924", "546"),
            "stop_sequence": (5, 14, 4, 12),
        }
    )
    df_vivas_mock = pd.DataFrame(
        {
            "stop_id": ("924", "924"),
            "line": ("35", "203"),
            "destination": ("PLAZA MAYOR", "ATOCHA"),
            "estimate_arrive_sec": (240, 420),
            "distance_bus_m": (650, 1100),
        }
    )

    modo_dia, df_alt_dia = buscar_alternativas_en_vivo(
        stop_origen_id="923",
        stop_dest_id="546",
        df_paradas=df_paradas_mock,
        df_lineas_paradas=df_rec_mock,
        df_llegadas_vivas=df_vivas_mock,
        es_horario_nocturno=False,
        radio_caminata_m=800.0,
    )
    assert modo_dia == "con_destino"
    assert not df_alt_dia.empty
    assert "nombre_bajada" in df_alt_dia.columns

    modo_noche, df_alt_noche = buscar_alternativas_en_vivo(
        stop_origen_id="923",
        stop_dest_id="546",
        df_paradas=df_paradas_mock,
        df_lineas_paradas=df_rec_mock,
        df_llegadas_vivas=df_vivas_mock,
        es_horario_nocturno=True,
        radio_caminata_m=800.0,
    )
    assert modo_noche == "con_destino"
    assert list(df_alt_noche["line_norm"]) == ["203"]


def test_servicios_live_y_salud_fuentes(monkeypatch):
    from datetime import datetime, timezone

    import pandas as pd

    from src.servicios_live import (
        evaluar_salud_fuentes,
        fetch_trafico_en_vivo,
        obtener_config_hf,
    )

    ahora_iso = datetime.now(timezone.utc).isoformat()
    datos_ok = {
        "estado_cuota_emt": {"peticiones_realizadas": 120},
        "estado_cuota_web": {"peticiones_realizadas": 7},
        "ultimas_llegadas": [{"timestamp_captura_utc": ahora_iso}],
        "trafico_actual": {"timestamp_captura_utc": ahora_iso},
        "meteo_actual": {"timestamp_captura_utc": ahora_iso},
    }
    hist_ok = [{"version_tag": "20261223_01", "estado_ultimo_intento": "ok"}]

    salud = evaluar_salud_fuentes(datos_ok, hist_ok)
    assert salud["emt"]["ok"] is True
    assert salud["gtfs"]["ok"] is True
    assert salud["trafico"]["ok"] is True
    assert salud["meteo"]["ok"] is True

    # Simular caída de GTFS y ausencia de lecturas recientes en tráfico
    hist_err = [{"version_tag": "20261223_01", "estado_ultimo_intento": "error"}]
    salud_deg = evaluar_salud_fuentes(
        {"estado_cuota_emt": {"peticiones_realizadas": 10}},
        hist_err,
    )
    assert salud_deg["gtfs"]["ok"] is False
    assert salud_deg["trafico"]["ok"] is False
    assert salud_deg["meteo"]["ok"] is False

    # Validar lectura de secrets cuando no están en el entorno local
    monkeypatch.delenv("HF_DATASET_ID", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    ds_id, tok = obtener_config_hf(
        {"HF_DATASET_ID": "usuario/repo_test", "HF_TOKEN": "hf_abc123"}
    )
    assert ds_id == "usuario/repo_test"
    assert tok == "hf_abc123"

    # Validar proyección UTM a WGS84 y filtrado geográfico de Madrid
    class _MockResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "trafico": {
                    "xml_gzip_base64": "ZHVtbXk=",
                    "timestamp_captura_utc": ahora_iso,
                }
            }

    df_utm_mock = pd.DataFrame(
        {
            "idelem": ("1001", "9999"),
            "descripcion": ("Pl. Colon", "Fuera Madrid"),
            "tipo_elem": ("URB", "URB"),
            "st_x": (441500.0, 100000.0),
            "st_y": (4475200.0, 4000000.0),
            "carga": (62.0, 15.0),
        }
    )

    monkeypatch.setattr(
        "src.servicios_live.requests.get", lambda *a, **k: _MockResp()
    )
    monkeypatch.setattr(
        "src.servicios_live.parsear_xml_trafico_gzip",
        lambda *a, **k: df_utm_mock,
    )
    df_tr, ts_tr = fetch_trafico_en_vivo("http://localhost/mock-trafico")
    assert ts_tr == ahora_iso
    assert len(df_tr) == 1
    assert int(df_tr.iloc[0]["carga"]) == 62


def test_reentrenamiento_mlops_y_autorreparacion(tmp_path):
    from datetime import datetime, timedelta, timezone

    import pandas as pd

    from scripts.reentrenar_ciclo_mlops import (
        aplicar_ventana_y_saneamiento_silver,
        diagnosticar_evolucion_modelo,
        guardar_historial_mlops,
    )

    # 1. Diagnóstico de evolución: OPTIMA, ESTANCADA y DEGRADADA
    est_opt, rech_opt = diagnosticar_evolucion_modelo([], 94.0, 96.0, 0.89)
    assert est_opt == "OPTIMA"
    assert rech_opt == 0

    hist_est = [{"mae_test_seg": 95.1}, {"mae_test_seg": 95.0}]
    est_pla, _ = diagnosticar_evolucion_modelo(hist_est, 95.2, 95.0, 0.885)
    assert est_pla == "ESTANCADA"

    hist_rej = [{"accion": "RECHAZADO"}, {"accion": "RECHAZADO"}]
    est_deg, rech_deg = diagnosticar_evolucion_modelo(hist_rej, 99.5, 95.0, 0.85)
    assert est_deg == "DEGRADADA"
    assert rech_deg == 2

    # 2. Ventana deslizante y purga de días con cobertura corrupta (< 50 %)
    ahora = datetime.now(timezone.utc)
    ts_sano = (ahora - timedelta(days=5)).isoformat()
    ts_corrupto = (ahora - timedelta(days=2)).isoformat()
    ts_viejo = (ahora - timedelta(days=400)).isoformat()

    df_sim = pd.DataFrame(
        {
            "timestamp_captura_utc": [
                ts_sano,
                ts_sano,
                ts_corrupto,
                ts_corrupto,
                ts_viejo,
            ],
            "trafico_carga_entorno": [45.0, 50.0, None, None, 40.0],
        }
    )
    ruta_sil = tmp_path / "capa_silver_test.parquet"
    df_sim.to_parquet(ruta_sil, index=False)

    filas_validas = aplicar_ventana_y_saneamiento_silver(
        ventana_dias=365, ruta_silver=ruta_sil
    )
    assert filas_validas == 2

    # 3. Historial MLOps acotado a máximo 104 registros
    ruta_hist = tmp_path / "hist.json"
    guardar_historial_mlops([{"id": i} for i in range(120)], ruta=ruta_hist)
    assert len(pd.read_json(ruta_hist)) == 104


def test_vigilancia_almacenamiento_y_compactacion_hf(monkeypatch):
    from scripts.archivar_nube_a_hf import (
        LIMITE_D1_BYTES,
        consultar_ocupacion_d1_pct,
    )

    class _MockRespD1:
        def raise_for_status(self):
            return None

        def json(self):
            return {"almacenamiento_d1_bytes": int(LIMITE_D1_BYTES * 0.80)}

    monkeypatch.setattr(
        "scripts.archivar_nube_a_hf.requests.get", lambda *a, **k: _MockRespD1()
    )
    mb, pct = consultar_ocupacion_d1_pct("http://localhost/mock-worker")
    assert pct == 80.0
    assert mb > 4000.0


def test_empaquetar_backup_mensual_release(tmp_path):
    import pandas as pd

    from scripts.empaquetar_backup_mensual import construir_zips_mensuales

    dir_rt = tmp_path / "realtime"
    (dir_rt / "emt").mkdir(parents=True)
    (dir_rt / "meteo").mkdir(parents=True)

    pd.DataFrame({"a": [1, 2]}).to_parquet(dir_rt / "emt" / "emt_20261201.parquet")
    pd.DataFrame({"a": [3, 4]}).to_parquet(dir_rt / "emt" / "emt_20261202.parquet")
    pd.DataFrame({"b": [5]}).to_parquet(dir_rt / "meteo" / "meteo_20261130.parquet")

    dir_out = tmp_path / "out_zips"
    res = construir_zips_mensuales(dir_realtime=dir_rt, dir_salida=dir_out)
    assert len(res) == 2
    assert res[0]["mes"] == "202611"
    assert res[0]["ficheros_parquet"] == 1
    assert res[1]["mes"] == "202612"
    assert res[1]["ficheros_parquet"] == 2


def test_xai_local_y_evaluacion_online(monkeypatch):
    from src.modelos import cargar_artefacto_modelo, predecir_exceso_espera_punto
    from src.servicios_live import fetch_evaluacion_online, registrar_prediccion_online

    art = cargar_artefacto_modelo("models/nivel_3_meteo_emt_exceso_espera_seg.joblib")
    pred = predecir_exceso_espera_punto(
        art,
        line="027",
        tipo_jornada="LABORABLE",
        hora_decimal_madrid=19.5,
        headway_teorico_seg=480.0,
        distance_bus_m=1800.0,
        distancia_centro_km0_m=2500.0,
        en_alta_densidad_m30=True,
        hub_conectividad_parada=6,
        trafico_carga_entorno=65.0,
        trafico_n_sensores_radio=12,
        trafico_dist_sensor_cercano_m=120.0,
    )
    assert "explicacion_shap" in pred
    assert isinstance(pred["explicacion_shap"], str)
    assert "GTFS" not in pred["explicacion_shap"]

    class _MockRespOk:
        ok = True

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "total_registradas": 12,
                "total_validadas": 4,
                "mae_emt_vivo_seg": 115.0,
                "mae_ia_vivo_seg": 88.5,
                "ultimas_validadas": [],
            }

    monkeypatch.setattr("src.servicios_live.requests.post", lambda *a, **k: _MockRespOk())
    monkeypatch.setattr("src.servicios_live.requests.get", lambda *a, **k: _MockRespOk())

    assert registrar_prediccion_online(
        stop_id="51",
        line="027",
        destination="EMBAJADORES",
        distance_bus_m=1500.0,
        pred_emt_seg=600.0,
        pred_ia_seg=660.0,
    )
    ev = fetch_evaluacion_online()
    assert ev["total_validadas"] == 4
    assert ev["mae_ia_vivo_seg"] == 88.5


def test_sonda_evaluacion_live_mock(monkeypatch):
    from scripts.sonda_evaluacion_live import ejecutar_sonda_evaluacion

    monkeypatch.setenv("SYNC_SECRET_TOKEN", "token_prueba_sonda")

    df_p = pd.DataFrame(
        {
            "stop_id": ["1093"],
            "stop_name": ["Cibeles"],
            "stop_lat": [40.419],
            "stop_lon": [-3.693],
            "lineas": ["N11"],
        }
    )
    df_r = pd.DataFrame({"line": ["N11"], "stop_id": ["1093"]})
    monkeypatch.setattr(
        "scripts.sonda_evaluacion_live.fetch_catalogo_gtfs",
        lambda *a, **k: {
            "paradas": df_p,
            "recorridos_paradas": df_r,
            "frecuencias_oficiales": pd.DataFrame(),
        },
    )
    monkeypatch.setattr(
        "scripts.sonda_evaluacion_live.fetch_datos_en_vivo",
        lambda: {"meteo_actual": {"temperatura_c": 10.0}},
    )
    monkeypatch.setattr(
        "scripts.sonda_evaluacion_live.fetch_trafico_en_vivo",
        lambda: (pd.DataFrame(), None),
    )

    class _MockParadaResp:
        ok = True

        def json(self):
            return {
                "cupo_web_agotado": False,
                "llegadas": [
                    {
                        "line": "N11",
                        "destination": "MADRID SUR",
                        "estimate_arrive_sec": 420,
                        "distance_bus_m": 1200,
                    }
                ],
            }

    monkeypatch.setattr(
        "scripts.sonda_evaluacion_live.requests.get",
        lambda *a, **k: _MockParadaResp(),
    )
    monkeypatch.setattr(
        "scripts.sonda_evaluacion_live.registrar_prediccion_online",
        lambda **kwargs: kwargs.get("origen") == "SONDA_24H",
    )

    res = ejecutar_sonda_evaluacion()
    assert res["ok"] is True
    assert res["stop_id"] == "1093"
    assert res["line"] == "N11"
