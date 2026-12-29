-- Registro de modelos y predicciones de TODAS las temporalidades (plans/PLAN_PG_3FN_PREDICCIONES_VIVO_2026_10_22.md §2, subconjunto ADITIVO de F3;
-- plans/PLAN_TIALIFMS_TODAS_TF_VIVO_2026_10_22.md §5; revisión r340 Q8 y r341). No modifica ninguna tabla existente. Idempotente.
-- Reglas que garantiza la BASE (no solo el código):
--   * prediccion es un registro INMUTABLE: UPDATE, DELETE y TRUNCATE se rechazan;
--   * la hora de cada predicción la pone el servidor con clock_timestamp() (no now(), que es la hora de la transacción);
--   * una predicción 'vivo' se rechaza si llega antes de que abra su vela (t_ms) o después de t_ms + plazo_decision_ms del modelo;
--   * el resultado y el acierto NO se guardan: los calcula la vista v_prediccion_resultado desde las velas.
BEGIN;
SET LOCAL search_path = btc_cloud;

CREATE TABLE IF NOT EXISTS intervalo (intervalo text PRIMARY KEY, ms bigint NOT NULL UNIQUE CHECK (ms > 0));
INSERT INTO intervalo VALUES ('1s', 1000), ('1m', 60000), ('5m', 300000), ('15m', 900000), ('1h', 3600000), ('2h', 7200000), ('4h', 14400000),
                             ('1d', 86400000), ('1w', 604800000) ON CONFLICT DO NOTHING;
CREATE TABLE IF NOT EXISTS mercado (mercado text PRIMARY KEY, descripcion text NOT NULL);
INSERT INTO mercado VALUES ('binance_spot', 'Binance spot'), ('binance_usdm', 'Binance futuros perpetuos USDⓈ-M') ON CONFLICT DO NOTHING;
CREATE TABLE IF NOT EXISTS simbolo (simbolo text PRIMARY KEY, base text NOT NULL, cotizada text NOT NULL);
INSERT INTO simbolo VALUES ('BTCUSDT', 'BTC', 'USDT') ON CONFLICT DO NOTHING;
CREATE TABLE IF NOT EXISTS familia_modelo (familia text PRIMARY KEY, descripcion text NOT NULL);
INSERT INTO familia_modelo VALUES ('tialifms', 'TIA-LIF-MS: tiafix_atencion.RedTIAFix(enc_ln) + AtencionFix(CFG F2) (= tiafix_real MS)')
  ON CONFLICT DO NOTHING;
CREATE TABLE IF NOT EXISTS objetivo (objetivo text PRIMARY KEY, descripcion text NOT NULL);
INSERT INTO objetivo VALUES ('signo_cierre_siguiente', '1[c(t+1) > c(t)] del cierre de la vela siguiente; empates sin resultado')
  ON CONFLICT DO NOTHING;
INSERT INTO objetivo VALUES ('signo_cierre_horizonte', '1[c(t+h) > c(t)] del cierre h velas después (h = modelo.horizonte_velas; solo «velas:vela_1d»); empates sin resultado')
  ON CONFLICT DO NOTHING;

CREATE TABLE IF NOT EXISTS modelo (
  modelo_id          serial PRIMARY KEY,
  familia            text   NOT NULL REFERENCES familia_modelo,
  objetivo           text   NOT NULL REFERENCES objetivo,
  mercado            text   NOT NULL REFERENCES mercado,
  simbolo            text   NOT NULL REFERENCES simbolo,
  intervalo          text   NOT NULL REFERENCES intervalo,
  horizonte_velas    int    NOT NULL DEFAULT 1 CHECK (horizonte_velas >= 1),
  version            text   NOT NULL,                  -- p. ej. 'tiatf_1h_20261022_1530'
  version_entradas   text   NOT NULL,                  -- tiatf_rasgos.version_rasgos()
  version_resultado  text   NOT NULL CHECK (version_resultado IN ('velas:fut_velas_1m', 'velas:ohlcv_5m', 'velas:ohlcv_1h', 'velas:vela_1d')),
  plazo_decision_ms  int    NOT NULL CHECK (plazo_decision_ms > 0),
  entreno_desde_ms   bigint, entreno_hasta_ms bigint, prueba_desde_ms bigint,
  ruta               text   NOT NULL,
  sha256             text   NOT NULL,                  -- de pesos.pt
  sha256_artefactos  text   NOT NULL,                  -- del manifiesto: pesos, escalado, calibración, config, métricas y prueba (r341 Q4)
  creado             timestamptz NOT NULL DEFAULT clock_timestamp(),
  activo             boolean NOT NULL DEFAULT false,
  UNIQUE (familia, intervalo, version));
CREATE UNIQUE INDEX IF NOT EXISTS modelo_un_activo ON modelo (familia, mercado, simbolo, intervalo) WHERE activo;
-- 2026-10-24 (revisión r359 P6, forward diario de la pista del gas): resultado desde las velas DIARIAS de btc_cloud.vela (sql/datos_externos_3fn.sql).
DO $$ BEGIN
  IF pg_get_constraintdef((SELECT oid FROM pg_constraint WHERE conname = 'modelo_version_resultado_check')) NOT LIKE '%velas:vela_1d%' THEN
    ALTER TABLE modelo DROP CONSTRAINT modelo_version_resultado_check;
    ALTER TABLE modelo ADD CONSTRAINT modelo_version_resultado_check
      CHECK (version_resultado IN ('velas:fut_velas_1m', 'velas:ohlcv_5m', 'velas:ohlcv_1h', 'velas:vela_1d'));
  END IF;
END $$;

CREATE TABLE IF NOT EXISTS modelo_metrica (
  modelo_id int  NOT NULL REFERENCES modelo,
  conjunto  text NOT NULL CHECK (conjunto IN ('validacion', 'prueba')),
  metrica   text NOT NULL,                             -- auc_tia, auc_et, auc_logistica, auc_repite, acierto_tia, brier_tia, dif_et…
  valor     double precision,
  ic_bajo   double precision, ic_alto double precision,
  n         int,
  PRIMARY KEY (modelo_id, conjunto, metrica));

CREATE TABLE IF NOT EXISTS entreno (
  entreno_id serial PRIMARY KEY,
  familia    text NOT NULL REFERENCES familia_modelo,
  intervalo  text NOT NULL REFERENCES intervalo,
  modelo_id  int REFERENCES modelo,
  inicio     timestamptz NOT NULL DEFAULT clock_timestamp(),
  fin        timestamptz,
  estado     text NOT NULL CHECK (estado IN ('pendiente', 'cargando', 'entrenando', 'evaluando', 'registrando', 'hecho', 'error', 'cancelar', 'cancelado')),
  pid        int,
  error      text,
  parametros jsonb NOT NULL DEFAULT '{}'::jsonb,       -- documento de entrada (no se consulta por campo)
  progreso   jsonb);                                   -- estado transitorio para la GUI (porcentaje, ETA); las épocas van en entreno_epoca

CREATE TABLE IF NOT EXISTS entreno_epoca (
  entreno_id int NOT NULL REFERENCES entreno,
  epoca      int NOT NULL CHECK (epoca >= 1),
  loss_tr    real, loss_val real, auc_val real, ventanas int, segundos real,
  PRIMARY KEY (entreno_id, epoca));

CREATE TABLE IF NOT EXISTS prediccion (
  modelo_id   int    NOT NULL REFERENCES modelo,
  t_ms        bigint NOT NULL,                         -- apertura de la vela PREDICHA (decisión con todo lo cerrado antes de t_ms)
  p_sube      real   NOT NULL CHECK (p_sube >= 0 AND p_sube <= 1),
  p_cruda     real   CHECK (p_cruda >= 0 AND p_cruda <= 1),
  creado      timestamptz NOT NULL DEFAULT clock_timestamp(),
  latencia_ms real,
  origen      text   NOT NULL CHECK (origen IN ('vivo', 'reconstruida')),
  PRIMARY KEY (modelo_id, t_ms));
CREATE INDEX IF NOT EXISTS prediccion_origen ON prediccion (modelo_id, origen, t_ms);

-- Aperturas programadas SIN predicción en vivo y su motivo (r341 Q6: «después registrar omisión, nunca retrofechar»). La cobertura se mide
-- contra TODAS las aperturas programadas de la cohorte, estén o no aquí.
CREATE TABLE IF NOT EXISTS prediccion_omision (
  modelo_id  int    NOT NULL REFERENCES modelo,
  t_ms       bigint NOT NULL,
  motivo     text   NOT NULL,
  registrado timestamptz NOT NULL DEFAULT clock_timestamp(),
  PRIMARY KEY (modelo_id, t_ms));

-- Velas de base reemitidas por Binance con valores DISTINTOS a los ya guardados (r341 Q1/Q6: ON CONFLICT DO NOTHING no debe ocultarlas).
CREATE TABLE IF NOT EXISTS vela_divergencia (
  tabla      text   NOT NULL,                          -- 'fut_velas_1m' | 'ohlcv_5m' | 'ohlcv_1h'
  t_ms       bigint NOT NULL,
  campo      text   NOT NULL,
  valor_pg   double precision,
  valor_nuevo double precision,
  detectado  timestamptz NOT NULL DEFAULT clock_timestamp(),
  PRIMARY KEY (tabla, t_ms, campo, detectado));

CREATE OR REPLACE FUNCTION prediccion_guarda() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE plazo int;
BEGIN
  IF TG_OP <> 'INSERT' THEN
    RAISE EXCEPTION 'btc_cloud.prediccion es un registro inmutable: % no está permitido', TG_OP;
  END IF;
  NEW.creado := clock_timestamp();                     -- la hora la pone el servidor
  IF NEW.origen = 'vivo' THEN
    SELECT plazo_decision_ms INTO plazo FROM btc_cloud.modelo WHERE modelo_id = NEW.modelo_id;
    IF NEW.creado < to_timestamp(NEW.t_ms / 1000.0) THEN
      RAISE EXCEPTION 'predicción en vivo antes de que abra su vela (t_ms %, servidor %)', NEW.t_ms, NEW.creado;
    END IF;
    IF NEW.creado > to_timestamp((NEW.t_ms + plazo) / 1000.0) THEN
      RAISE EXCEPTION 'predicción en vivo fuera de plazo: % ms después de abrir la vela (plazo % ms)',
        round(extract(epoch FROM NEW.creado) * 1000 - NEW.t_ms), plazo;
    END IF;
  END IF;
  RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS prediccion_guarda ON prediccion;
CREATE TRIGGER prediccion_guarda BEFORE INSERT OR UPDATE OR DELETE ON prediccion FOR EACH ROW EXECUTE FUNCTION prediccion_guarda();
CREATE OR REPLACE FUNCTION prediccion_sin_truncate() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN RAISE EXCEPTION 'btc_cloud.prediccion es un registro inmutable: TRUNCATE no está permitido'; END $$;
DROP TRIGGER IF EXISTS prediccion_sin_truncate ON prediccion;
CREATE TRIGGER prediccion_sin_truncate BEFORE TRUNCATE ON prediccion FOR EACH STATEMENT EXECUTE FUNCTION prediccion_sin_truncate();

-- Resultado de cada predicción desde las velas de su base (búsquedas por clave primaria): cierre de la vela ANTERIOR (su última vela de base)
-- y cierre de la vela PREDICHA (su última vela de base). Si falta alguna (vela en curso o hueco) → sin resultado. Empate → acierto NULL.
CREATE OR REPLACE VIEW v_prediccion_resultado AS
SELECT p.modelo_id, m.intervalo, p.t_ms, p.p_sube, p.p_cruda, p.creado, p.latencia_ms, p.origen, r.c_ant, r.c_fin,
       sign(r.c_fin - r.c_ant)::int AS signo_real,
       CASE WHEN r.c_fin IS NULL OR r.c_ant IS NULL OR r.c_fin = r.c_ant THEN NULL ELSE (r.c_fin > r.c_ant) = (p.p_sube > 0.5) END AS acierto
FROM btc_cloud.prediccion p
JOIN btc_cloud.modelo m USING (modelo_id)
JOIN btc_cloud.intervalo i ON i.intervalo = m.intervalo
LEFT JOIN LATERAL (
  SELECT
    CASE m.version_resultado
      WHEN 'velas:fut_velas_1m' THEN (SELECT v.c FROM btc_cloud.fut_velas_1m v WHERE v.simbolo = m.simbolo AND v.t_ms = p.t_ms - 60000)
      WHEN 'velas:ohlcv_5m' THEN (SELECT v.close::float8 FROM btc_cloud.ohlcv v WHERE v.simbolo = m.simbolo AND v.intervalo = '5m' AND v.open_time_ms = p.t_ms - 300000)
      WHEN 'velas:ohlcv_1h' THEN (SELECT v.close::float8 FROM btc_cloud.ohlcv v WHERE v.simbolo = m.simbolo AND v.intervalo = '1h' AND v.open_time_ms = p.t_ms - 3600000)
      WHEN 'velas:vela_1d' THEN (SELECT v.c FROM btc_cloud.vela v WHERE v.mercado = m.mercado AND v.simbolo = m.simbolo AND v.intervalo = '1d' AND v.t_ms = p.t_ms - 86400000)
    END AS c_ant,
    CASE m.version_resultado
      WHEN 'velas:fut_velas_1m' THEN (SELECT v.c FROM btc_cloud.fut_velas_1m v WHERE v.simbolo = m.simbolo AND v.t_ms = p.t_ms + i.ms - 60000)
      WHEN 'velas:ohlcv_5m' THEN (SELECT v.close::float8 FROM btc_cloud.ohlcv v WHERE v.simbolo = m.simbolo AND v.intervalo = '5m' AND v.open_time_ms = p.t_ms + i.ms - 300000)
      WHEN 'velas:ohlcv_1h' THEN (SELECT v.close::float8 FROM btc_cloud.ohlcv v WHERE v.simbolo = m.simbolo AND v.intervalo = '1h' AND v.open_time_ms = p.t_ms + i.ms - 3600000)
      WHEN 'velas:vela_1d' THEN (SELECT v.c FROM btc_cloud.vela v WHERE v.mercado = m.mercado AND v.simbolo = m.simbolo AND v.intervalo = '1d' AND v.t_ms = p.t_ms + m.horizonte_velas * i.ms - 86400000)
    END AS c_fin
) r ON true;

COMMIT;
