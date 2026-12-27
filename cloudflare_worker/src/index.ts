import puppeteer from "@cloudflare/puppeteer";
import { PARADAS_ESTRATIFICADAS } from "./paradas";

export interface Env {
  DB: D1Database;
  BROWSER: Fetcher;
  EMT_CLIENT_ID: string;
  EMT_PASSKEY: string;
  SYNC_SECRET_TOKEN: string;
  AEMET_API_KEY: string;
  TELEGRAM_BOT_TOKEN?: string;
  TELEGRAM_CHAT_ID?: string;
  GITHUB_PAT?: string;
}

const BASE_URL_EMT = "https://" + "openapi." + "emtmadrid.es/v2";
const URL_TRAFICO_PRIMARIA = "https://" + "informo." + "madrid.es/informo/tmadrid/pm.xml";
const URL_TRAFICO_RESPALDO = "https://" + "datos." + "madrid.es/egob/catalogo/202087-0-trafico-intensidad.xml";
const URL_OPEN_METEO = [
  "https:/",
  "https://open-meteo.com",
  "v1/forecast?latitude=40.4168&longitude=-3.7038&current=temperature_2m,apparent_temperature,relative_humidity_2m,is_day,precipitation,rain,snowfall,visibility,weather_code,wind_speed_10m,wind_gusts_10m&timezone=Europe%2FMadrid",
].join("/");


const LIMITE_DIARIO_EMT = 4800;
const LIMITE_WEB_EMT = 150;
const LIMITE_SONDA_EVAL = 120;
const TAMANO_LOTE_EMT = 9;

async function comprimirGzipBase64(texto: string): Promise<string> {
  const bytes = new TextEncoder().encode(texto);
  const stream = new Blob([bytes]).stream().pipeThrough(new CompressionStream("gzip"));
  const buffer = await new Response(stream).arrayBuffer();
  const uint8 = new Uint8Array(buffer);
  let binario = "";
  const chunk = 8192;
  for (let i = 0; i < uint8.length; i += chunk) {
    binario += String.fromCharCode(...uint8.subarray(i, i + chunk));
  }
  return btoa(binario);
}

function obtenerHoraMadrid(): number {
  const horaStr = new Intl.DateTimeFormat("es-ES", {
    timeZone: "Europe/Madrid",
    hour: "numeric",
    hour12: false,
  }).format(new Date());
  return Number(horaStr);
}

async function capturarMeteorologia(env: Env, ahoraIso: string): Promise<string> {
  const horaLocal = obtenerHoraMadrid();

  // 1. Fuente Primaria: AEMET OpenData - Estación 3195 (Madrid-Retiro)
  if (env.AEMET_API_KEY) {
    try {
      const urlMeta = [
        "https:/",
        "opendata.aemet.es",
        "opendata/api/observacion/convencional/datos/estacion/3195",
      ].join("/") + `?api_key=${encodeURIComponent(env.AEMET_API_KEY)}`;

      const respMeta = await fetch(urlMeta, {
        headers: { Accept: "application/json" },
        signal: AbortSignal.timeout(7000),
      });
      if (respMeta.ok) {
        const meta: any = await respMeta.json();
        if (meta?.estado === 200 && meta?.datos) {
          const respDatos = await fetch(meta.datos, {
            headers: { Accept: "application/json" },
            signal: AbortSignal.timeout(7000),
          });
          if (respDatos.ok) {
            const listaObs: any = await respDatos.json();
            const obs = Array.isArray(listaObs) && listaObs.length > 0 ? listaObs.at(-1) : null;
            if (obs) {
              const precMm = obs.prec != null ? Number(obs.prec) : 0;
              const vientoKmh = obs.vv != null ? Number(obs.vv) * 3.6 : null;
              const rachasKmh = obs.vmax != null ? Number(obs.vmax) * 3.6 : null;
              const visKm = obs.vis != null ? Number(obs.vis) : null;

              await env.DB.prepare(
                `INSERT INTO meteo_madrid (
                  timestamp_captura_utc, timestamp_api_madrid, temperatura_c, sensacion_termica_c,
                  humedad_relativa_pct, es_de_dia, precipitacion_mm, lluvia_mm, nevadas_cm,
                  visibilidad_m, codigo_tiempo_wmo, viento_velocidad_kmh, viento_rachas_kmh
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
              )
                .bind(
                  ahoraIso,
                  obs.fint ?? ahoraIso,
                  obs.ta != null ? Number(obs.ta) : null,
                  obs.ta != null ? Number(obs.ta) : null,
                  obs.hr != null ? Number(obs.hr) : null,
                  horaLocal >= 7 && horaLocal <= 20 ? 1 : 0,
                  precMm,
                  precMm,
                  0,
                  visKm != null ? visKm * 1000 : 10000,
                  null,
                  vientoKmh,
                  rachasKmh
                )
                .run();
              return `METEO OK AEMET-Retiro (${obs.ta}°C, prec=${precMm}mm, obs=${obs.fint})`;
            }
          }
        }
      }
    } catch (err) {
      console.warn("Aviso AEMET, activando respaldo MET Norway:", err);
    }
  }

  // 2. Respaldo oficial europeo: MET Norway (Yr.no)
  const urlMetNo = [
    "https:/",
    "api.met.no",
    "weatherapi/locationforecast/2.0/compact?lat=40.4168&lon=-3.7038",
  ].join("/");

  const respMet = await fetch(urlMetNo, {
    headers: {
      "User-Agent": "ProyectoPuntualidadEMTMadrid/1.0 contact@emtmadrid-monitor.local",
      "Accept": "application/json",
    },
    signal: AbortSignal.timeout(8000),
  });
  if (!respMet.ok) throw new Error(`HTTP MET-Norway: ${respMet.status}`);
  const met: any = await respMet.json();
  const serie = Array.isArray(met?.properties?.timeseries) ? met.properties.timeseries : [];
  const actual = serie.at(0) || {};
  const inst = actual?.data?.instant?.details || {};
  const prox1h = actual?.data?.next_1_hours?.details || {};

  const tempC = inst.air_temperature != null ? Number(inst.air_temperature) : null;
  const humPct = inst.relative_humidity != null ? Number(inst.relative_humidity) : null;
  const vientoKmh = inst.wind_speed != null ? Number(inst.wind_speed) * 3.6 : null;
  const precMm = prox1h.precipitation_amount != null ? Number(prox1h.precipitation_amount) : 0;

  await env.DB.prepare(
    `INSERT INTO meteo_madrid (
      timestamp_captura_utc, timestamp_api_madrid, temperatura_c, sensacion_termica_c,
      humedad_relativa_pct, es_de_dia, precipitacion_mm, lluvia_mm, nevadas_cm,
      visibilidad_m, codigo_tiempo_wmo, viento_velocidad_kmh, viento_rachas_kmh
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
  )
    .bind(
      ahoraIso,
      actual?.time ?? ahoraIso,
      tempC,
      tempC,
      humPct,
      horaLocal >= 7 && horaLocal <= 20 ? 1 : 0,
      precMm,
      precMm,
      0,
      10000,
      null,
      vientoKmh,
      null
    )
    .run();

  return `METEO OK MET-Norway (${tempC}°C, hum=${humPct}%, prec=${precMm}mm)`;
}

async function capturarTrafico(env: Env, ahoraIso: string): Promise<string> {
  const cabeceras = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "application/xml, text/xml;q=0.9, */*;q=0.8",
    "Accept-Language": "es-ES,es;q=0.9",
  };

  const urlsTrafico = [
    URL_TRAFICO_PRIMARIA,
    "https://madrid.es",
  ];

  let xmlTexto = "";
  let ultimoStatus = 0;
  let modoCaptura = "FETCH_5M";

  // 1. Prueba rápida en fetch directo (primaria Informo + espejo Datos Abiertos) sin gastar cuota de navegador
  for (const urlActual of urlsTrafico) {
    try {
      const resp = await fetch(urlActual, {
        headers: cabeceras,
        redirect: "follow",
        signal: AbortSignal.timeout(3000),
      });
      ultimoStatus = resp.status;
      if (resp.ok) {
        const texto = await resp.text();
        if (texto.includes("<") && texto.length > 500) {
          xmlTexto = texto;
          break;
        }
      }
    } catch {
      // Probamos siguiente URL o pasamos a modo navegador
    }
  }

  // 2. Si ambos devuelven 403, usamos navegador headless SOLO cada 20 min (:00, :20, :40 -> 72 tomas/día, <5 min gratis)
  if (!xmlTexto) {
    const minutoActual = new Date(ahoraIso).getUTCMinutes();
    if (minutoActual % 20 !== 0) {
      const proxMin = ((Math.floor(minutoActual / 20) + 1) * 20) % 60;
      return `TRAFICO STANDBY 20M (HTTP ${ultimoStatus}, próximo navegador en :${String(proxMin).padStart(2, "0")})`;
    }

    if (!env.BROWSER) {
      throw new Error(`HTTP Tráfico Madrid: ${ultimoStatus} y binding BROWSER no configurado`);
    }

    modoCaptura = "BROWSER_20M";
    let browser: any = null;
    try {
      browser = await puppeteer.launch(env.BROWSER);
      const page = await browser.newPage();
      await page.setUserAgent(
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
      );

      // Bloqueamos todo recurso visual o externo para minimizar tiempo de sesión
      await page.setRequestInterception(true);
      page.on("request", (req: any) => {
        const tipo = req.resourceType();
        if (["image", "stylesheet", "font", "media", "other"].includes(tipo)) {
          req.abort();
        } else {
          req.continue();
        }
      });

      // Navegamos directamente al XML oficial (sin carga previa extra)
      const respNav = await page.goto(URL_TRAFICO_PRIMARIA, {
        waitUntil: "domcontentloaded",
        timeout: 8000,
      });

      if (respNav) {
        ultimoStatus = respNav.status();
        if (respNav.ok()) {
          const cuerpo = await respNav.text();
          if (cuerpo.includes("<") && cuerpo.length > 500) {
            xmlTexto = cuerpo;
          }
        }
      }
    } catch (err: any) {
      const msgErr = String(err?.message || err);
      if (msgErr.includes("429") || msgErr.toLowerCase().includes("rate limit")) {
        ultimoStatus = 429;
      }
    } finally {
      if (browser) {
        await browser.close();
      }
    }
  }

  if (!xmlTexto) {
    const esCuota = ultimoStatus === 429;
    const msgCaida = esCuota
      ? "🚨 *Tráfico Madrid:* Consumido el tiempo máximo gratuito de Browser Rendering hasta el reinicio UTC."
      : `🚨 *Tráfico Madrid:* Fallo en ingesta primaria y de contingencia (HTTP ${ultimoStatus || "timeout/cuota"}).`;
    await notificarCambioEstado(env, "trafico", "CAIDA", msgCaida, ahoraIso);
    throw new Error(`HTTP Tráfico Madrid: ${ultimoStatus || "Error navegador"}`);
  }

  if (modoCaptura === "BROWSER_20M") {
    await notificarCambioEstado(
      env,
      "trafico",
      "CONTINGENCIA",
      "⚠️ *Tráfico Madrid:* Imposible ingesta directa mediante fetch (HTTP 403 WAF). Activada ingesta de emergencia mediante Browser Rendering (cada 20 min).",
      ahoraIso
    );
  } else {
    await notificarCambioEstado(
      env,
      "trafico",
      "NORMAL",
      "✅ *Tráfico Madrid:* Restablecido el servicio con normalidad mediante fetch directo.",
      ahoraIso
    );
  }

  const comprimidoB64 = await comprimirGzipBase64(xmlTexto);

  await env.DB.prepare(
    `INSERT INTO trafico_xml_raw (timestamp_captura_utc, xml_gzip_base64, tamano_bytes_original)
     VALUES (?, ?, ?)`
  )
    .bind(ahoraIso, comprimidoB64, xmlTexto.length)
    .run();

  return `TRAFICO OK [${modoCaptura}] (${xmlTexto.length} bytes -> gzip)`;
}

async function obtenerTokenEMT(env: Env): Promise<string> {
  const resp = await fetch(`${BASE_URL_EMT}/mobilitylabs/user/login/`, {
    signal: AbortSignal.timeout(10000),
    headers: {
      "X-ClientId": env.EMT_CLIENT_ID,
      passKey: env.EMT_PASSKEY,
      Accept: "application/json",
      "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ProyectoPuntualidadEMT/1.0",
    },
  });
  const texto = await resp.text();
  let datos: any;
  try {
    datos = JSON.parse(texto);
  } catch {
    throw new Error(`Login EMT respuesta no JSON (${resp.status}): ${texto.slice(0, 120)}`);
  }
  const lista = Array.isArray(datos?.data) ? datos.data : [];
  const primero = lista.at(0);
  if (!primero?.accessToken) {
    throw new Error(`Fallo login EMT (code=${datos?.code}): ${JSON.stringify(datos).slice(0, 150)}`);
  }
  return primero.accessToken;
}

async function asegurarTokenEMT(env: Env): Promise<string> {
  const estado: any = await env.DB.prepare(
    "SELECT access_token, token_expira_utc FROM estado_cuota WHERE id = 1"
  ).first();
  let token = estado?.access_token;
  const expiraMs = estado?.token_expira_utc ? Date.parse(estado.token_expira_utc) : 0;
  if (!token || Date.now() >= expiraMs - 300_000) {
    token = await obtenerTokenEMT(env);
    const nuevaExpira = new Date(Date.now() + 4 * 3600 * 1000).toISOString();
    await env.DB.prepare(
      "UPDATE estado_cuota SET access_token = ?, token_expira_utc = ? WHERE id = 1"
    )
      .bind(token, nuevaExpira)
      .run();
  }
  return token;
}

async function capturarLoteEMT(env: Env, ahora: Date): Promise<string> {
  const hoyUtc = ahora.toISOString().slice(0, 10);
  const ahoraIso = ahora.toISOString();

  let estado: any = await env.DB.prepare("SELECT * FROM estado_cuota WHERE id = 1").first();
  if (!estado || estado.fecha_cuota_utc !== hoyUtc) {
    const nuevoSessionId = `SES_CF_${hoyUtc.replace(/-/g, "")}`;
    const indicePrevio = estado ? Number(estado.indice_parada_actual) : 0;
    await env.DB.prepare(
      `INSERT INTO estado_cuota (
        id, fecha_cuota_utc, session_id, peticiones_realizadas,
        indice_parada_actual, en_pausa_cuota, access_token, token_expira_utc, ultima_actualizacion_utc
      ) VALUES (1, ?, ?, 0, ?, 0, NULL, NULL, ?)
      ON CONFLICT(id) DO UPDATE SET
        fecha_cuota_utc = excluded.fecha_cuota_utc,
        session_id = excluded.session_id,
        peticiones_realizadas = 0,
        en_pausa_cuota = 0,
        ultima_actualizacion_utc = excluded.ultima_actualizacion_utc`
    )
      .bind(hoyUtc, nuevoSessionId, indicePrevio, ahoraIso)
      .run();
    estado = await env.DB.prepare("SELECT * FROM estado_cuota WHERE id = 1").first();
  }

  if (Number(estado.en_pausa_cuota) === 1 || Number(estado.peticiones_realizadas) >= LIMITE_DIARIO_EMT) {
    return `EMT STANDBY (${estado.peticiones_realizadas}/${LIMITE_DIARIO_EMT})`;
  }

  let token = await asegurarTokenEMT(env);

  const restantes = LIMITE_DIARIO_EMT - Number(estado.peticiones_realizadas);
  const nConsultas = Math.min(TAMANO_LOTE_EMT, restantes);
  const totalParadas = PARADAS_ESTRATIFICADAS.length;
  const idxInicial = Number(estado.indice_parada_actual) % totalParadas;

  const consultarParada = async (stopId: string | number, tok: string) => {
    const r = await fetch(`${BASE_URL_EMT}/transport/busemtmad/stops/${stopId}/arrives/`, {
      method: "POST",
      signal: AbortSignal.timeout(10000),
      headers: {
        accessToken: tok,
        "Content-Type": "application/json",
        Accept: "application/json",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ProyectoPuntualidadEMT/1.0",
      },
      body: JSON.stringify({
        cultureInfo: "ES",
        Text_StopRequired_YN: "N",
        Text_EstimationsRequired_YN: "Y",
        Text_IncidencesRequired_YN: "N",
        DateTime_Referenced_Incidencies_YYYYMMDD: "",
      }),
    });

    if (r.status === 401) throw new Error("TOKEN_EXPIRADO");
    if (!r.ok) throw new Error(`HTTP_${r.status}`);

    const texto = await r.text();
    let json: any;
    try {
      json = JSON.parse(texto);
    } catch {
      throw new Error("NO_JSON");
    }

    if (json?.code === "80") throw new Error("TOKEN_EXPIRADO");

    const lista = Array.isArray(json?.data) ? json.data : [];
    const primero = lista.at(0);
    return {
      ok: true as const,
      stopId,
      arrives: Array.isArray(primero?.Arrive) ? primero.Arrive : [],
    };
  };

  const ejecutarConRenovacion = async (stopId: string | number) => {
    try {
      return await consultarParada(stopId, token);
    } catch (err: any) {
      if (err?.message === "TOKEN_EXPIRADO") {
        token = await obtenerTokenEMT(env);
        const nuevaExpira = new Date(Date.now() + 4 * 3600 * 1000).toISOString();
        await env.DB.prepare(
          "UPDATE estado_cuota SET access_token = ?, token_expira_utc = ? WHERE id = 1"
        )
          .bind(token, nuevaExpira)
          .run();
        return await consultarParada(stopId, token);
      }
      throw err;
    }
  };

  type ResultadoParada =

    | { ok: true; stopId: string | number; arrives: any[] }
    | { ok: false; stopId: string | number; arrives: any[]; error: string };

  const resultados: ResultadoParada[] = [];

  // Buscar paradas con predicciones ciudadanas que ya estén en su ventana final de llegada (-3 min)
  const paradasSeguimiento: string[] = [];
  try {
    const pendSnap: any = await env.DB.prepare(
      `SELECT id, stop_id, timestamp_consulta_utc, pred_emt_seg, pred_ia_seg
       FROM predicciones_online
       WHERE llegada_real_utc IS NULL
       ORDER BY id ASC LIMIT 20`
    ).all();

    const ahoraMs = ahora.getTime();
    for (const p of pendSnap?.results || []) {
      const t0Ms = Date.parse(String(p.timestamp_consulta_utc));
      const transcurridoSeg = (ahoraMs - t0Ms) / 1000.0;
      const limiteCaducidadSeg = Math.max(
        3600,
        Math.max(Number(p.pred_emt_seg), Number(p.pred_ia_seg)) + 900
      );
      if (transcurridoSeg > 2400) {
        await env.DB.prepare("DELETE FROM predicciones_online WHERE id = ?").bind(p.id).run();
        continue;
      }
      const umbralInicioSeg = Math.max(
        60,
        Math.min(Number(p.pred_emt_seg), Number(p.pred_ia_seg)) - 180
      );
      const sId = String(p.stop_id).trim();
      if (transcurridoSeg >= umbralInicioSeg && sId && !paradasSeguimiento.includes(sId)) {
        paradasSeguimiento.push(sId);
      }
    }
  } catch {
    // Si aún no existe la tabla predicciones_online, continúa sin afectar la captura
  }

  const loteCompleto: (string | number)[] = [...paradasSeguimiento.slice(0, 3)];
  let offsetRotacion = 0;
  while (loteCompleto.length < nConsultas) {
    const candidata = PARADAS_ESTRATIFICADAS[(idxInicial + offsetRotacion) % totalParadas];
    offsetRotacion++;
    if (!loteCompleto.includes(String(candidata)) && !loteCompleto.includes(candidata)) {
      loteCompleto.push(candidata);
    }
  }

  // Ejecución en micro-lotes de 5 para no disparar bloqueos anti-DDoS de la EMT
  for (let i = 0; i < loteCompleto.length; i += 5) {
    const subLote = loteCompleto.slice(i, i + 5);

    const resSub = await Promise.all(
      subLote.map((stopId) =>
        ejecutarConRenovacion(stopId).catch(
          (err: any): ResultadoParada => ({
            ok: false,
            stopId,
            arrives: [],
            error: String(err?.message || "ERROR_RED"),
          })
        )
      )
    );
    resultados.push(...resSub);
  }

  const exitosas = resultados.filter((r) => r.ok);

  // Si fallaron todas (ej. caída 522 de la EMT), no gastamos cuota ni saltamos paradas
  if (exitosas.length === 0) {
    const motivo = resultados[0]?.ok === false ? resultados[0].error : "SIN_RESPUESTA";
    throw new Error(`Lote EMT fallido (0/${nConsultas} OK, motivo: ${motivo})`);
  }

  const inserts: D1PreparedStatement[] = [];
  const stmtInsert = env.DB.prepare(
    `INSERT INTO emt_llegadas (
      session_id, timestamp_captura_utc, stop_id, line, destination,
      bus_id, estimate_arrive_sec, distance_bus_m, position_type_bus, is_head
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
  );

  for (const res of exitosas) {
    for (const bus of res.arrives) {
      inserts.push(
        stmtInsert.bind(
          estado.session_id,
          ahoraIso,
          String(res.stopId),
          String(bus.line ?? ""),
          String(bus.destination ?? ""),
          String(bus.bus ?? ""),
          bus.estimateArrive != null ? Number(bus.estimateArrive) : null,
          bus.DistanceBus != null ? Number(bus.DistanceBus) : null,
          bus.positionTypeBus != null ? String(bus.positionTypeBus) : null,
          bus.isHead != null ? String(bus.isHead) : null
        )
      );
    }
  }

  // Cerrar validaciones Ground Truth pendientes en las paradas consultadas en este pulso
  if (paradasSeguimiento.length > 0) {
    try {
      const ahoraMs = ahora.getTime();
      for (const res of exitosas) {
        const stopStr = String(res.stopId).trim();
        if (!paradasSeguimiento.includes(stopStr)) continue;

        const pendStop: any = await env.DB.prepare(
          `SELECT id, line, timestamp_consulta_utc, pred_emt_seg, pred_ia_seg
           FROM predicciones_online
           WHERE stop_id = ? AND llegada_real_utc IS NULL`
        )
          .bind(stopStr)
          .all();

        for (const p of pendStop?.results || []) {
          const lineaObj = String(p.line || "").trim().toUpperCase();
          const t0Ms = Date.parse(String(p.timestamp_consulta_utc));
          const transcurridoSeg = (ahoraMs - t0Ms) / 1000.0;
          const busesLinea = res.arrives.filter(
            (b: any) => String(b.line ?? "").trim().toUpperCase() === lineaObj
          );

          let realSeg: number | null = null;
          const primerBus = busesLinea[0];
          if (primerBus) {
            const estSec = Number(primerBus.estimateArrive ?? 9999);
            const distM = Number(primerBus.DistanceBus ?? 9999);
            if (estSec <= 75 || distM <= 180) {
              realSeg = transcurridoSeg + Math.max(0, estSec);
            } else if (
              transcurridoSeg >= Math.max(Number(p.pred_emt_seg), Number(p.pred_ia_seg)) + 90 &&
              estSec > 240
            ) {
              // El autobús seguido pasó entre el pulso anterior (-3 min) y este pulso
              realSeg = Math.max(60, transcurridoSeg - 90);
            }
          } else if (
            transcurridoSeg >= Math.max(Number(p.pred_emt_seg), Number(p.pred_ia_seg)) + 120
          ) {
            realSeg = Math.max(60, transcurridoSeg - 90);
          }

          if (realSeg !== null && realSeg >= 60 && realSeg <= 3600) {
            const errEmt = Math.abs(Number(p.pred_emt_seg) - realSeg);
            const errIa = Math.abs(Number(p.pred_ia_seg) - realSeg);
            await env.DB.prepare(
              `UPDATE predicciones_online
               SET llegada_real_utc = ?, tiempo_real_seg = ?, error_emt_seg = ?, error_ia_seg = ?
               WHERE id = ?`
            )
              .bind(ahoraIso, Math.round(realSeg), Math.round(errEmt), Math.round(errIa), p.id)
              .run();
          }
        }
      }
    } catch {
      // No interrumpir el guardado principal si falla el cruce online
    }
  }

  if (inserts.length > 0) {
    await env.DB.batch(inserts);
  }

  const nuevasReqs = Number(estado.peticiones_realizadas) + exitosas.length;
  const nuevoIdx = (idxInicial + exitosas.length) % totalParadas;
  const enPausa = nuevasReqs >= LIMITE_DIARIO_EMT ? 1 : 0;

    await env.DB.prepare(
    `UPDATE estado_cuota
     SET peticiones_realizadas = ?, indice_parada_actual = ?, en_pausa_cuota = ?, ultima_actualizacion_utc = ?
     WHERE id = 1`
  )
    .bind(nuevasReqs, nuevoIdx, enPausa, ahoraIso)
    .run();

  if (enPausa === 1) {
    await notificarCambioEstado(
      env,
      "emt",
      "CONTINGENCIA",
      `⚠️ *EMT MobilityLabs:* Alcanzado tope preventivo diario (${nuevasReqs}/${LIMITE_DIARIO_EMT} peticiones). Ingesta en pausa hasta reinicio 00:00 UTC.`,
      ahoraIso
    );
  }

  return `EMT OK (${nuevasReqs}/${LIMITE_DIARIO_EMT} reqs | ${exitosas.length}/${nConsultas} paradas | ${inserts.length} llegadas)`;
}

async function notificarCambioEstado(
  env: Env,
  servicio: "trafico" | "emt" | "meteo" |"storage_d1",
  nuevoEstado: "NORMAL" | "CONTINGENCIA" | "CAIDA",
  mensaje: string,
  ahoraIso: string
): Promise<void> {
  try {
    const prev: any = await env.DB.prepare(
      "SELECT estado FROM estado_alertas WHERE servicio = ?"
    )
      .bind(servicio)
      .first();

    const estadoAnterior = prev?.estado || "NORMAL";
    if (estadoAnterior === nuevoEstado) {
      return;
    }

    await env.DB.prepare(
      `INSERT INTO estado_alertas (servicio, estado, ultimo_mensaje, actualizado_utc)
       VALUES (?, ?, ?, ?)
       ON CONFLICT(servicio) DO UPDATE SET
         estado = excluded.estado,
         ultimo_mensaje = excluded.ultimo_mensaje,
         actualizado_utc = excluded.actualizado_utc`
    )
      .bind(servicio, nuevoEstado, mensaje, ahoraIso)
      .run();

    if (env.TELEGRAM_BOT_TOKEN && env.TELEGRAM_CHAT_ID) {
      const hostTg = "api.telegram.org";
      const urlTg = `https://${hostTg}/bot${env.TELEGRAM_BOT_TOKEN}/sendMessage`;
      await fetch(urlTg, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          chat_id: env.TELEGRAM_CHAT_ID,
          text: mensaje,
          parse_mode: "Markdown",
        }),
      });
    }
  } catch (err) {
    console.error(`[ALERTA-${servicio}] Error gestionando notificación:`, err);
  }
}

function compararTokensSeguro(recibido: string | null, esperado: string | undefined): boolean {
  if (!recibido || !esperado) return false;
  const encoder = new TextEncoder();
  const a = encoder.encode(recibido);
  const b = encoder.encode(esperado);
  if (a.byteLength !== b.byteLength) return false;
  return crypto.subtle.timingSafeEqual(a, b);
}

const LIMITE_D1_BYTES = 5 * 1024 * 1024 * 1024; // 5 GB capa gratuita D1
const UMBRAL_D1_PCT = 75.0;

async function obtenerOcupacionD1(env: Env): Promise<{ bytesUsados: number; pctUsado: number }> {
  try {
    const resMeta: any = await env.DB.prepare("SELECT 1").run();
    const bytesUsados = Number(resMeta?.meta?.size_after ?? 0);
    const pctUsado = Number(((bytesUsados / LIMITE_D1_BYTES) * 100).toFixed(2));
    return { bytesUsados, pctUsado };
  } catch {
    return { bytesUsados: 0, pctUsado: 0 };
  }
}

async function vigilarAlmacenamientoD1(env: Env, ahoraIso: string): Promise<void> {
  const { bytesUsados, pctUsado } = await obtenerOcupacionD1(env);
  if (pctUsado < UMBRAL_D1_PCT) {
    await notificarCambioEstado(
      env,
      "storage_d1",
      "NORMAL",
      `✅ *Almacenamiento D1:* Ocupación normalizada (${pctUsado.toFixed(2)} %).`,
      ahoraIso
    );
    return;
  }

  const mbUsados = (bytesUsados / (1024 * 1024)).toFixed(1);
  let detalleContingencia = "";
  if (!env.GITHUB_PAT) {
    detalleContingencia =
      "⚠️ *Contingencia:* No se pudo lanzar automáticamente porque falta el secreto `GITHUB_PAT` en Cloudflare Worker.";
  } else {
    try {
      const ghHost = ["api", "github", "com"].join(".");
      const ghUrl = `https://${ghHost}/repos/HerasDuarte/Proyecto_puntualidad_emt/actions/workflows/sincronizar_nube_hf.yml/dispatches`;
      const respGh = await fetch(ghUrl, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.GITHUB_PAT}`,
          Accept: "application/vnd.github+json",
          "User-Agent": "EMT-Madrid-Worker-SRE",
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ ref: "main" }),
      });
      if (respGh.ok) {
        detalleContingencia =
          "✅ *Contingencia lanzada:* Workflow de volcado urgente a Hugging Face disparado (`HTTP 204`). Recibirás confirmación al finalizar el volcado.";
      } else {
        const errTxt = await respGh.text();
        detalleContingencia = `❌ *Error al lanzar contingencia:* GitHub API devolvió HTTP ${respGh.status} (${errTxt.slice(0, 140)}).`;
      }
    } catch (err: any) {
      detalleContingencia = `❌ *Error de red al lanzar contingencia:* ${err?.message || String(err)}`;
    }
  }

  await notificarCambioEstado(
    env,
    "storage_d1",
    "CONTINGENCIA",
    `🚨 *ALERTA ALMACENAMIENTO D1 (${pctUsado.toFixed(2)} % · ${mbUsados} MB / 5 GB)*\n${detalleContingencia}`,
    ahoraIso
  );
}

async function dispararWorkflowGitHub(env: Env, archivoWorkflow: string): Promise<void> {
  if (!env.GITHUB_PAT) return;
  try {
    const ghHost = ["api", "github", "com"].join(".");
    const ghUrl = `https://${ghHost}/repos/HerasDuarte/Proyecto_puntualidad_emt/actions/workflows/${archivoWorkflow}/dispatches`;
    await fetch(ghUrl, {
      method: "POST",
      signal: AbortSignal.timeout(8000),
      headers: {
        Authorization: `Bearer ${env.GITHUB_PAT}`,
        Accept: "application/vnd.github+json",
        "User-Agent": "EMT-Madrid-Worker-Scheduler",
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ ref: "main" }),
    });
  } catch {
    // Nunca interrumpir el cron principal si GitHub API tarda en responder
  }
}

export default {
  async scheduled(event: ScheduledEvent, env: Env, ctx: ExecutionContext): Promise<void> {
    const ahora = new Date();
    const ahoraIso = ahora.toISOString();

    const tareas: { servicio: "emt" | "trafico" | "meteo"; promesa: Promise<string> }[] = [];
    if (event.cron === "*/3 * * * *") {
      tareas.push({ servicio: "emt", promesa: capturarLoteEMT(env, ahora) });
    }
    if (event.cron === "*/5 * * * *") {
      tareas.push({ servicio: "trafico", promesa: capturarTrafico(env, ahoraIso) });
    }
    if (event.cron === "*/15 * * * *") {
      tareas.push({ servicio: "meteo", promesa: capturarMeteorologia(env, ahoraIso) });
      await vigilarAlmacenamientoD1(env, ahoraIso);
      await dispararWorkflowGitHub(env, "sonda_evaluacion.yml");
      if (
        ahora.getUTCDay() === 0 &&
        ahora.getUTCHours() === 3 &&
        ahora.getUTCMinutes() >= 30 &&
        ahora.getUTCMinutes() < 45
      ) {
        await dispararWorkflowGitHub(env, "reentrenar_modelos.yml");
      }
    }

    const resultados = await Promise.allSettled(tareas.map((t) => t.promesa));
    const resumen: any[] = [];

    for (let i = 0; i < resultados.length; i++) {
      const r = resultados[i];
      const srv = tareas[i].servicio;

            if (r.status === "fulfilled") {
        resumen.push({ ok: r.value });
        if (srv === "emt" && r.value.startsWith("EMT OK") && !r.value.startsWith(`EMT OK (${LIMITE_DIARIO_EMT}/`)) {
          await notificarCambioEstado(
            env,
            "emt",
            "NORMAL",
            "✅ *EMT MobilityLabs:* Servicio restablecido con normalidad.",
            ahoraIso
          );
        } else if (srv === "meteo") {

          const usaRespaldo = r.value.includes("MET-Norway") || r.value.includes("Open-Meteo");
          if (usaRespaldo) {
            await notificarCambioEstado(
              env,
              "meteo",
              "CONTINGENCIA",
              "⚠️ *Meteorología:* AEMET OpenData sin respuesta. Activado respaldo europeo (MET Norway).",
              ahoraIso
            );
          } else {
            await notificarCambioEstado(
              env,
              "meteo",
              "NORMAL",
              "✅ *Meteorología:* Servicio primario AEMET Retiro operativo con normalidad.",
              ahoraIso
            );
          }
        }
      } else {
        const errMsg = String(r.reason?.message || r.reason);
        resumen.push({ error: errMsg });
        if (srv === "emt") {
          await notificarCambioEstado(
            env,
            "emt",
            "CAIDA",
            `🚨 *EMT MobilityLabs:* Error o timeout en origen (${errMsg}). Cuota diaria protegida.`,
            ahoraIso
          );
        } else if (srv === "meteo") {
          await notificarCambioEstado(
            env,
            "meteo",
            "CAIDA",
            `🚨 *Meteorología:* Fallo en fuentes primaria y secundaria (${errMsg}).`,
            ahoraIso
          );
        }
      }
    }

    console.log(`[${ahoraIso}] [${event.cron}]`, JSON.stringify(resumen));
  },

  async fetch(request: Request, env: Env, ctx: ExecutionContext): Promise<Response> {
    const url = new URL(request.url);
    const authHeader = request.headers.get("Authorization") || "";
    const bearerToken = authHeader.startsWith("Bearer ") ? authHeader.slice(7).trim() : "";
    const token =
      request.headers.get("X-Sync-Token") ||
      bearerToken ||
      url.searchParams.get("token");

    if (url.pathname === "/api/export" || url.pathname === "/api/purge") {
      if (!compararTokensSeguro(token, env.SYNC_SECRET_TOKEN)) {
        return new Response("No autorizado", { status: 401 });
      }
    }

    if (url.pathname === "/api/export") {
      const tabla = url.searchParams.get("table") || "emt_llegadas";
      const permitidas = ["emt_llegadas", "trafico_xml_raw", "meteo_madrid"];
      if (!permitidas.includes(tabla)) {
        return new Response("Tabla no válida", { status: 400 });
      }
      const limite = tabla === "trafico_xml_raw" ? 30 : 5000;
      const rows = await env.DB.prepare(`SELECT * FROM ${tabla} ORDER BY id ASC LIMIT ?`)
        .bind(limite)
        .all();
      return Response.json({ table: tabla, count: rows.results.length, rows: rows.results });
    }

    if (url.pathname === "/api/purge" && request.method === "POST") {
      const body: any = await request.json();
      const tabla = body.table;
      const maxId = Number(body.max_id);
      const permitidas = ["emt_llegadas", "trafico_xml_raw", "meteo_madrid"];
      if (!permitidas.includes(tabla) || !Number.isFinite(maxId) || maxId <= 0) {
        return new Response("Parámetros no válidos", { status: 400 });
      }
      const res = await env.DB.prepare(`DELETE FROM ${tabla} WHERE id <= ?`).bind(maxId).run();
      return Response.json({ deleted: true, table: tabla, max_id: maxId, meta: res.meta });
    }

        if (url.pathname === "/api/live") {
      const hoyUtc = new Date().toISOString().slice(0, 10);
      const estadoLive: any = await env.DB.prepare(
        "SELECT fecha_cuota_utc, peticiones_realizadas, indice_parada_actual, en_pausa_cuota, ultima_actualizacion_utc FROM estado_cuota WHERE id = 1"
      ).first();
      const estadoWebRaw: any = await env.DB.prepare(
        "SELECT fecha_cuota_utc, peticiones_realizadas, ultima_actualizacion_utc FROM estado_cuota_web WHERE id = 1"
      ).first();
      const estadoWeb = estadoWebRaw && estadoWebRaw.fecha_cuota_utc === hoyUtc
        ? estadoWebRaw
        : { fecha_cuota_utc: hoyUtc, peticiones_realizadas: 0, ultima_actualizacion_utc: null };

      const meteoActual: any = await env.DB.prepare(
        "SELECT timestamp_captura_utc, temperatura_c, sensacion_termica_c, humedad_relativa_pct, es_de_dia, precipitacion_mm, lluvia_mm, visibilidad_m, codigo_tiempo_wmo, viento_velocidad_kmh FROM meteo_madrid ORDER BY id DESC LIMIT 1"
      ).first();

      const traficoActual: any = await env.DB.prepare(
        "SELECT id, timestamp_captura_utc, tamano_bytes_original FROM trafico_xml_raw ORDER BY id DESC LIMIT 1"
      ).first();

      const resumenLineas: any = await env.DB.prepare(
        `SELECT line,
                COUNT(*) AS lecturas,
                ROUND(AVG(estimate_arrive_sec) / 60.0, 1) AS espera_media_min,
                ROUND(MAX(estimate_arrive_sec) / 60.0, 1) AS espera_max_min
         FROM emt_llegadas
         WHERE id > (SELECT COALESCE(MAX(id) - 300, 0) FROM emt_llegadas)
           AND line IS NOT NULL
           AND estimate_arrive_sec IS NOT NULL
           AND estimate_arrive_sec < 90000
         GROUP BY line
         ORDER BY espera_media_min DESC
         LIMIT 10`
      ).all();

      const ultimasLlegadas: any = await env.DB.prepare(
        "SELECT timestamp_captura_utc, stop_id, line, destination, bus_id, estimate_arrive_sec, distance_bus_m, is_head FROM emt_llegadas WHERE estimate_arrive_sec IS NOT NULL AND estimate_arrive_sec < 90000 ORDER BY id DESC LIMIT 25"
      ).all();

      return new Response(
        JSON.stringify({
          generado_utc: new Date().toISOString(),
          atribucion: "Powered by EMT de Madrid (http://emtmadrid.es)",
          estado_cuota_emt: estadoLive || null,
          estado_cuota_web: estadoWeb,
          limites_emt: { cron_diario: LIMITE_DIARIO_EMT, web_diario: LIMITE_WEB_EMT },
          meteo_actual: meteoActual || null,
          trafico_actual: traficoActual || null,
          top_lineas_espera: resumenLineas.results || [],
          ultimas_llegadas: ultimasLlegadas.results || [],
        }),
        {
          headers: {
            "Content-Type": "application/json; charset=utf-8",
            "Cache-Control": "public, max-age=120",
          },
        }
      );
    }

    if (url.pathname === "/api/parada") {
      const stopId = (url.searchParams.get("id") || "").trim();
      if (!/^\d{1,6}$/.test(stopId)) {
        return Response.json(
          { error: "Parámetro 'id' de parada no válido." },
          { status: 400 }
        );
      }

      const cache = (caches as any).default;
      const cacheKey = new Request(url.toString(), { method: "GET" });
      try {
        const hit = await cache.match(cacheKey);
        if (hit) return hit;
      } catch {
        // Sin caché disponible en entorno local
      }

      const ahora = new Date();
      const hoyUtc = ahora.toISOString().slice(0, 10);
      const ahoraIso = ahora.toISOString();
      const tokenHdr = (request.headers.get("X-Sync-Token") || "").trim();
      const esSonda = Boolean(env.SYNC_SECRET_TOKEN && tokenHdr === env.SYNC_SECRET_TOKEN);
      const tablaCuota = esSonda ? "estado_cuota_sonda" : "estado_cuota_web";
      const limiteAplicable = esSonda ? LIMITE_SONDA_EVAL : LIMITE_WEB_EMT;

      if (esSonda) {
        await env.DB.prepare(
          `CREATE TABLE IF NOT EXISTS estado_cuota_sonda (
            id INTEGER PRIMARY KEY,
            fecha_cuota_utc TEXT NOT NULL,
            peticiones_realizadas INTEGER NOT NULL DEFAULT 0,
            ultima_actualizacion_utc TEXT NOT NULL
          )`
        ).run();
      }

      let webEstado: any = await env.DB.prepare(
        `SELECT fecha_cuota_utc, peticiones_realizadas FROM ${tablaCuota} WHERE id = 1`
      ).first();

      if (!webEstado || webEstado.fecha_cuota_utc !== hoyUtc) {
        await env.DB.prepare(
          `INSERT INTO ${tablaCuota} (id, fecha_cuota_utc, peticiones_realizadas, ultima_actualizacion_utc)
           VALUES (1, ?, 0, ?)
           ON CONFLICT(id) DO UPDATE SET
             fecha_cuota_utc = excluded.fecha_cuota_utc,
             peticiones_realizadas = 0,
             ultima_actualizacion_utc = excluded.ultima_actualizacion_utc`
        )
          .bind(hoyUtc, ahoraIso)
          .run();
        webEstado = { fecha_cuota_utc: hoyUtc, peticiones_realizadas: 0 };
      }

      const hechasHoy = Number(webEstado.peticiones_realizadas || 0);
      if (hechasHoy >= limiteAplicable) {
        const ultimasD1: any = await env.DB.prepare(
          `SELECT timestamp_captura_utc, line, destination, bus_id,
                  estimate_arrive_sec, distance_bus_m, is_head
           FROM emt_llegadas
           WHERE stop_id = ?
             AND timestamp_captura_utc = (
               SELECT MAX(timestamp_captura_utc) FROM emt_llegadas WHERE stop_id = ?
             )
             AND estimate_arrive_sec IS NOT NULL
             AND estimate_arrive_sec < 90000
           ORDER BY estimate_arrive_sec ASC`
        )
          .bind(stopId, stopId)
          .all();

        const filasD1 = ultimasD1.results || [];
        return Response.json({
          stop_id: stopId,
          en_vivo: false,
          cupo_web_agotado: true,
          peticiones_web_hoy: hechasHoy,
          limite_web_diario: LIMITE_WEB_EMT,
          reinicio_cuota_utc: "00:00 UTC",
          timestamp_lectura_utc: filasD1.length > 0 ? filasD1[0].timestamp_captura_utc : null,
          llegadas: filasD1,
        });
      }

      let jsonEmt: any;
      try {
        let tokenEmt = await asegurarTokenEMT(env);
        const consultarEmt = (tok: string) =>
          fetch(`${BASE_URL_EMT}/transport/busemtmad/stops/${stopId}/arrives/`, {
            method: "POST",
            signal: AbortSignal.timeout(12000),
            headers: {
              accessToken: tok,
              "Content-Type": "application/json",
              "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ProyectoPuntualidadEMT/1.0",
            },
            body: JSON.stringify({
              cultureInfo: "ES",
              Text_StopRequired_YN: "N",
              Text_EstimationsRequired_YN: "Y",
              Text_IncidencesRequired_YN: "N",
              DateTime_Referenced_Incidencies_YYYYMMDD: "",
            }),
          });

        let respEmt = await consultarEmt(tokenEmt);
        if (respEmt.status === 401) {
          tokenEmt = await obtenerTokenEMT(env);
          const nuevaExp = new Date(Date.now() + 4 * 3600 * 1000).toISOString();
          await env.DB.prepare(
            "UPDATE estado_cuota SET access_token = ?, token_expira_utc = ? WHERE id = 1"
          )
            .bind(tokenEmt, nuevaExp)
            .run();
          respEmt = await consultarEmt(tokenEmt);
        }

        if (!respEmt.ok) {
          return Response.json(
            { error: `Error al consultar EMT (${respEmt.status}).` },
            { status: 502 }
          );
        }
        jsonEmt = await respEmt.json();
        if (jsonEmt?.code === "80") {
          tokenEmt = await obtenerTokenEMT(env);
          const nuevaExp = new Date(Date.now() + 4 * 3600 * 1000).toISOString();
          await env.DB.prepare(
            "UPDATE estado_cuota SET access_token = ?, token_expira_utc = ? WHERE id = 1"
          )
            .bind(tokenEmt, nuevaExp)
            .run();
          const reintento = await consultarEmt(tokenEmt);
          if (reintento.ok) jsonEmt = await reintento.json();
        }
      } catch (err: any) {
        return Response.json(
          { error: `Fallo de red consultando EMT: ${err?.message || err}` },
          { status: 502 }
        );
      }
      const listaData = Array.isArray(jsonEmt?.data) ? jsonEmt.data : [];
      const arrivesRaw = Array.isArray(listaData.at(0)?.Arrive) ? listaData.at(0).Arrive : [];

      const nuevasWeb = hechasHoy + 1;
      await env.DB.prepare(
        `UPDATE ${tablaCuota}
         SET peticiones_realizadas = ?, ultima_actualizacion_utc = ?
         WHERE id = 1`
      )
        .bind(nuevasWeb, ahoraIso)
        .run();

      let sinEstimacion = 0;
      const llegadasLimpias = arrivesRaw
        .filter((bus: any) => {
          const seg = Number(bus.estimateArrive);
          if (!Number.isFinite(seg) || seg >= 90000) {
            sinEstimacion += 1;
            return false;
          }
          return true;
        })
        .map((bus: any) => ({
          line: String(bus.line ?? ""),
          destination: String(bus.destination ?? ""),
          bus_id: String(bus.bus ?? ""),
          estimate_arrive_sec: Number(bus.estimateArrive),
          distance_bus_m: bus.DistanceBus != null ? Number(bus.DistanceBus) : null,
          is_head: bus.isHead != null ? String(bus.isHead) : null,
        }))
        .sort((a: any, b: any) => a.estimate_arrive_sec - b.estimate_arrive_sec);

      const respuesta = new Response(
        JSON.stringify({
          stop_id: stopId,
          en_vivo: true,
          cupo_web_agotado: false,
          peticiones_web_hoy: nuevasWeb,
          limite_web_diario: LIMITE_WEB_EMT,
          reinicio_cuota_utc: "00:00 UTC",
          timestamp_lectura_utc: ahoraIso,
          sin_estimacion: sinEstimacion,
          llegadas: llegadasLimpias,
        }),
        {
          headers: {
            "Content-Type": "application/json; charset=utf-8",
            "Cache-Control": "public, max-age=120",
          },
        }
      );

      try {
        ctx.waitUntil(cache.put(cacheKey, respuesta.clone()));
      } catch {
        // Sin caché disponible en entorno local
      }
      return respuesta;
    }

    if (url.pathname === "/api/tension-hoy") {
      const hoyUtc = new Date().toISOString().slice(0, 10);
      const filasTension: any = await env.DB.prepare(
        `SELECT line,
                stop_id,
                destination,
                COUNT(*) AS lecturas,
                ROUND(AVG(estimate_arrive_sec) / 60.0, 1) AS espera_media_min,
                ROUND(MAX(estimate_arrive_sec) / 60.0, 1) AS espera_max_min,
                MAX(timestamp_captura_utc) AS ultima_captura_utc
         FROM emt_llegadas
         WHERE timestamp_captura_utc >= ?
           AND line IS NOT NULL
           AND estimate_arrive_sec IS NOT NULL
           AND estimate_arrive_sec < 90000
         GROUP BY line, stop_id, destination
         ORDER BY espera_media_min DESC
         LIMIT 120`
      )
        .bind(hoyUtc)
        .all();

      return new Response(
        JSON.stringify({
          generado_utc: new Date().toISOString(),
          fecha_utc: hoyUtc,
          registros: filasTension.results || [],
        }),
        {
          headers: {
            "Content-Type": "application/json; charset=utf-8",
            "Cache-Control": "public, max-age=300",
          },
        }
      );
    }

        if (url.pathname === "/api/trafico-live") {
      const ultimoTrafico: any = await env.DB.prepare(
        "SELECT id, timestamp_captura_utc, tamano_bytes_original, xml_gzip_base64 FROM trafico_xml_raw ORDER BY id DESC LIMIT 1"
      ).first();

      return new Response(
        JSON.stringify({
          generado_utc: new Date().toISOString(),
          trafico: ultimoTrafico || null,
        }),
        {
          headers: {
            "Content-Type": "application/json; charset=utf-8",
            "Cache-Control": "public, max-age=300",
          },
        }
      );
    }

        if (url.pathname === "/api/registrar-prediccion" && request.method === "POST") {
      try {
        await env.DB.prepare(
          `CREATE TABLE IF NOT EXISTS predicciones_online (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp_consulta_utc TEXT NOT NULL,
            stop_id TEXT NOT NULL,
            line TEXT NOT NULL,
            destination TEXT,
            distance_bus_m REAL,
            pred_emt_seg REAL NOT NULL,
            pred_ia_seg REAL NOT NULL,
            modelo_version TEXT,
            llegada_real_utc TEXT,
            tiempo_real_seg REAL,
            error_emt_seg REAL,
            error_ia_seg REAL
          )`
        ).run();

        const body: any = await request.json();
        const ahoraIso = new Date().toISOString();
        const ahoraMs = Date.now();
        const stopId = String(body.stop_id || "").trim();
        const line = String(body.line || "").trim().toUpperCase();
        const destination = String(body.destination || "").trim();
        const distM = Number(body.distance_bus_m ?? 0);
        const predEmt = Number(body.pred_emt_seg ?? 0);
        const predIa = Number(body.pred_ia_seg ?? 0);
        const modeloVer = String(body.modelo_version || "LightGBM").trim();
        const origenPred = String(body.origen || "HUMANO").trim().toUpperCase();
        try {
          await env.DB.prepare(
            "ALTER TABLE predicciones_online ADD COLUMN origen TEXT DEFAULT 'HUMANO'"
          ).run();
        } catch {
          // La columna origen ya existe
        }

        if (!stopId || !line || predEmt <= 0 || predIa <= 0) {
          return Response.json({ ok: false, error: "Datos incompletos" }, { status: 400 });
        }

        // 1) Si el bus actual está llegando (<= 60 s o <= 150 m), cerrar predicciones previas de esa parada/línea
        if (predEmt <= 60 || (distM > 0 && distM <= 150)) {
          const pendientes: any = await env.DB.prepare(
            `SELECT id, timestamp_consulta_utc, pred_emt_seg, pred_ia_seg
             FROM predicciones_online
             WHERE stop_id = ? AND line = ? AND llegada_real_utc IS NULL
             ORDER BY id DESC LIMIT 5`
          )
            .bind(stopId, line)
            .all();

          for (const row of pendientes.results || []) {
            const t0Ms = Date.parse(String(row.timestamp_consulta_utc));
            const realSeg = (ahoraMs - t0Ms) / 1000.0 + predEmt;
            if (realSeg >= 90 && realSeg <= 3600) {
              const errEmt = Math.abs(Number(row.pred_emt_seg) - realSeg);
              const errIa = Math.abs(Number(row.pred_ia_seg) - realSeg);
              await env.DB.prepare(
                `UPDATE predicciones_online
                 SET llegada_real_utc = ?, tiempo_real_seg = ?, error_emt_seg = ?, error_ia_seg = ?
                 WHERE id = ?`
              )
                .bind(ahoraIso, Math.round(realSeg), Math.round(errEmt), Math.round(errIa), row.id)
                .run();
            }
          }
        }

        // 2) Registrar nueva predicción si el bus está a > 2 min (evita duplicar la misma consulta)
        if (predEmt >= 120) {
          await env.DB.prepare(
            `INSERT INTO predicciones_online
             (timestamp_consulta_utc, stop_id, line, destination, distance_bus_m, pred_emt_seg, pred_ia_seg, modelo_version, origen)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`
          )
            .bind(ahoraIso, stopId, line, destination, distM, predEmt, predIa, modeloVer, origenPred)
            .run();

          // Mantener acotada la tabla a las últimas 5.000 predicciones
          await env.DB.prepare(
            `DELETE FROM predicciones_online
             WHERE id NOT IN (SELECT id FROM predicciones_online ORDER BY id DESC LIMIT 5000)`
          ).run();
        }

        return Response.json({ ok: true });
      } catch (err: any) {
        return Response.json({ ok: false, error: err?.message || String(err) }, { status: 500 });
      }
    }

    if (url.pathname === "/api/evaluacion-online") {
      try {
        const stats: any = await env.DB.prepare(
          `SELECT
             COUNT(*) as total_registradas,
             SUM(CASE WHEN llegada_real_utc IS NOT NULL THEN 1 ELSE 0 END) as total_validadas,
             AVG(error_emt_seg) as mae_emt_seg,
             AVG(error_ia_seg) as mae_ia_seg
           FROM predicciones_online`
        ).first();

        const ultimas: any = await env.DB.prepare(
          `SELECT timestamp_consulta_utc, stop_id, line, destination,
                  COALESCE(origen, 'HUMANO') as origen,
                  ROUND(pred_emt_seg / 60.0, 1) as pred_emt_min,
                  ROUND(pred_ia_seg / 60.0, 1) as pred_ia_min,
                  ROUND(tiempo_real_seg / 60.0, 1) as real_min,
                  ROUND(error_emt_seg / 60.0, 1) as error_emt_min,
                  ROUND(error_ia_seg / 60.0, 1) as error_ia_min
           FROM predicciones_online
           WHERE llegada_real_utc IS NOT NULL
           ORDER BY id DESC LIMIT 500`
        ).all();

        return Response.json({
          total_registradas: Number(stats?.total_registradas ?? 0),
          total_validadas: Number(stats?.total_validadas ?? 0),
          mae_emt_vivo_seg: stats?.mae_emt_seg != null ? Number(Number(stats.mae_emt_seg).toFixed(1)) : null,
          mae_ia_vivo_seg: stats?.mae_ia_seg != null ? Number(Number(stats.mae_ia_seg).toFixed(1)) : null,
          ultimas_validadas: ultimas?.results || [],
        });
      } catch {
        return Response.json({
          total_registradas: 0,
          total_validadas: 0,
          mae_emt_vivo_seg: null,
          mae_ia_vivo_seg: null,
          ultimas_validadas: [],
        });
      }
    }

    const estado: any = await env.DB.prepare("SELECT id, fecha_cuota_utc, session_id, peticiones_realizadas, indice_parada_actual, en_pausa_cuota, token_expira_utc, ultima_actualizacion_utc FROM estado_cuota WHERE id = 1").first();
    const cEmt: any = await env.DB.prepare("SELECT COUNT(*) as total FROM emt_llegadas").first();
    const cTraf: any = await env.DB.prepare("SELECT COUNT(*) as total FROM trafico_xml_raw").first();
    const cMet: any = await env.DB.prepare("SELECT COUNT(*) as total FROM meteo_madrid").first();
    const ocupacionD1 = await obtenerOcupacionD1(env);

    return Response.json({
      servicio: "Orquestador Tiempo Real EMT Madrid (Cloudflare Workers)",
      atribucion: "Powered by EMT de Madrid (http://emtmadrid.es)",
      almacenamiento_d1_bytes: ocupacionD1.bytesUsados,
      almacenamiento_d1_pct: ocupacionD1.pctUsado,
      estado_cuota_emt: estado || "Esperando primer cron...",
      filas_pendientes_descarga: {
        emt_llegadas: cEmt?.total ?? 0,
        trafico_xml_raw: cTraf?.total ?? 0,
        meteo_madrid: cMet?.total ?? 0,
      },
    });
  },
};
