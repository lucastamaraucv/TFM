-- Duelo EN VIVO ExtraTrees vs TIA-LIF-MS a 1 s (plans/PLAN_DUELO_ET_TIA_1S_2026_10_23.md; revisión r351 y r353). IDEMPOTENTE.
-- revisión r351: «registrar antes del resultado, sin reemplazos». Solo afecta a los modelos marcados inmutables (las pruebas automáticas crean y
-- borran modelos de prueba con inmutable = false, que quedan como antes).
SET search_path = btc_cloud;

-- 1. Modelos: familia, rival de qué modelo y bandera de inmutabilidad
ALTER TABLE tia1s_modelos ADD COLUMN IF NOT EXISTS familia   text    NOT NULL DEFAULT 'tialifms';
ALTER TABLE tia1s_modelos ADD COLUMN IF NOT EXISTS rival_de  int     REFERENCES tia1s_modelos(id);
ALTER TABLE tia1s_modelos ADD COLUMN IF NOT EXISTS inmutable boolean NOT NULL DEFAULT false;
DO $$ BEGIN
  -- v4 (2026-10-25, revisión r382): se admite la familia 'e20' (E20-A0C adaptada a 1 s, tia1s_e20.py) como tercer modelo del duelo.
  IF EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'tia1s_modelos_familia_chk'
             AND pg_get_constraintdef(oid) NOT LIKE '%e20%') THEN
    ALTER TABLE tia1s_modelos DROP CONSTRAINT tia1s_modelos_familia_chk;
  END IF;
  IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'tia1s_modelos_familia_chk') THEN
    ALTER TABLE tia1s_modelos ADD CONSTRAINT tia1s_modelos_familia_chk CHECK (familia IN ('tialifms', 'extratrees', 'e20'));
  END IF;
  IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'tia1s_modelos_rival_chk') THEN   -- un rival nunca es el modelo activo
    ALTER TABLE tia1s_modelos ADD CONSTRAINT tia1s_modelos_rival_chk CHECK (rival_de IS NULL OR (rival_de <> id AND NOT activo));
  END IF;
END $$;
UPDATE tia1s_modelos SET inmutable = true WHERE id = 1 AND NOT inmutable;                 -- TIA congelado (modelo en vivo desde el 2026-10-21)

CREATE OR REPLACE FUNCTION tia1s_modelos_guarda() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  IF TG_OP = 'DELETE' THEN
    IF OLD.inmutable THEN RAISE EXCEPTION 'tia1s_modelos: el modelo % es inmutable', OLD.id; END IF;
    RETURN OLD;
  END IF;
  IF OLD.inmutable AND (NOT NEW.inmutable OR ROW(NEW.id, NEW.ruta, NEW.sha256, NEW.config, NEW.familia, NEW.rival_de)
                        IS DISTINCT FROM ROW(OLD.id, OLD.ruta, OLD.sha256, OLD.config, OLD.familia, OLD.rival_de)) THEN
    RAISE EXCEPTION 'tia1s_modelos: el modelo % es inmutable (ruta, sha256, config, familia y rival_de no cambian)', OLD.id;
  END IF;
  RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS tia1s_modelos_guarda ON tia1s_modelos;
CREATE TRIGGER tia1s_modelos_guarda BEFORE UPDATE OR DELETE ON tia1s_modelos FOR EACH ROW EXECUTE FUNCTION tia1s_modelos_guarda();

-- 2. Predicciones (v2, revisión r353 Q3): plazo g ≤ creado < g + 1000 con el reloj del servidor (vigilado por el predictor frente a Binance),
--    sin resultado al registrar, sin reemplazos; estado EXPLÍCITO pendiente → resuelta / sin_cambio / invalida / caducada UNA vez, calculado
--    por la base desde la fuente autorizada (vivo_fut_rasgos_1s, fuente 'vivo') y solo después del vencimiento. Se protegen OLD y NEW (no se
--    puede mover una fila a un modelo protegido). Filas anteriores (estado NULL): regla v1 (resultado una vez).
ALTER TABLE vivo_pred_1s ADD COLUMN IF NOT EXISTS estado text;
-- v3 (2026-10-23 20:20): reloj corregido con la hora de Binance (el servicio de hora de Windows está detenido; la PC va ≈ 0,85 s detrás).
-- desfase_reloj_ms = reloj local − Binance medido por el predictor; el plazo se comprueba con la hora corregida = local − desfase.
ALTER TABLE vivo_pred_1s ADD COLUMN IF NOT EXISTS desfase_reloj_ms real;
-- v4 (2026-10-25 21:00, revisión r381, textual): «Restaurar margen de 100 ms más incertidumbre temporal, comprobado al insertar; guardar incertidumbre y
-- antigüedad de la medición. Si no cabe, reducir latencia; no ampliar el plazo». incertidumbre_reloj_ms = ida y vuelta / 2 de la medida del desfase
-- con Binance; antiguedad_medida_ms = edad de esa medida al predecir (≤ 180 s: 3 medidas de 60 s). Plazo: hora corregida + 100 + incertidumbre < g + 1000.
ALTER TABLE vivo_pred_1s ADD COLUMN IF NOT EXISTS incertidumbre_reloj_ms real;
ALTER TABLE vivo_pred_1s ADD COLUMN IF NOT EXISTS antiguedad_medida_ms real;
-- v5 (2026-10-25 21:03, revisión r383): en los modelos inmutables el desfase también es OBLIGATORIO («SQL todavía acepta desfase_reloj_ms = NULL como
-- cero»: reemplazo textual «IF NEW.desfase_reloj_ms IS NULL OR (...)»). Solo afecta a las inserciones nuevas; las filas ya registradas no cambian.
DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'vivo_pred_1s_estado_chk') THEN
    ALTER TABLE vivo_pred_1s ADD CONSTRAINT vivo_pred_1s_estado_chk
      CHECK (estado IS NULL OR estado IN ('pendiente', 'resuelta', 'sin_cambio', 'invalida', 'caducada'));
  END IF;
END $$;
CREATE OR REPLACE FUNCTION vivo_pred_1s_guarda() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE inm_old boolean := false; inm_new boolean := false; ahora bigint; corr bigint; r_d1 real; r_v boolean; hay boolean;
BEGIN
  ahora := floor(extract(epoch FROM clock_timestamp()) * 1000)::bigint;
  IF TG_OP IN ('UPDATE', 'DELETE') THEN SELECT coalesce(m.inmutable, false) INTO inm_old FROM btc_cloud.tia1s_modelos m WHERE m.id = OLD.modelo_id; END IF;
  IF TG_OP IN ('UPDATE', 'INSERT') THEN SELECT coalesce(m.inmutable, false) INTO inm_new FROM btc_cloud.tia1s_modelos m WHERE m.id = NEW.modelo_id; END IF;
  inm_old := coalesce(inm_old, false); inm_new := coalesce(inm_new, false);
  IF TG_OP = 'INSERT' THEN
    IF NOT inm_new THEN RETURN NEW; END IF;
    NEW.creado := clock_timestamp(); NEW.estado := 'pendiente';
    IF NEW.d1_real IS NOT NULL OR NEW.acierto IS NOT NULL THEN
      RAISE EXCEPTION 'vivo_pred_1s: la predicción se registra SIN resultado (modelo %, t_ms %)', NEW.modelo_id, NEW.t_ms;
    END IF;
    IF NEW.desfase_reloj_ms IS NULL OR (NEW.desfase_reloj_ms = 'NaN'::real OR abs(NEW.desfase_reloj_ms) > 3000) THEN        -- v5: sin desfase, no
      RAISE EXCEPTION 'vivo_pred_1s: desfase de reloj inválido (modelo %, t_ms %, desfase %)', NEW.modelo_id, NEW.t_ms, NEW.desfase_reloj_ms;
    END IF;
    IF NEW.incertidumbre_reloj_ms IS NULL OR NEW.incertidumbre_reloj_ms = 'NaN'::real OR NEW.incertidumbre_reloj_ms < 0 OR NEW.incertidumbre_reloj_ms > 1000
       OR NEW.antiguedad_medida_ms IS NULL OR NEW.antiguedad_medida_ms = 'NaN'::real OR NEW.antiguedad_medida_ms < 0 OR NEW.antiguedad_medida_ms > 180000 THEN
      RAISE EXCEPTION 'vivo_pred_1s: falta o es inválida la incertidumbre o la antigüedad de la medida del reloj (modelo %, t_ms %)', NEW.modelo_id, NEW.t_ms;
    END IF;                                                                                               -- v4
    corr := ahora - round(NEW.desfase_reloj_ms)::bigint;                                                 -- hora corregida (≈ Binance)
    IF NEW.t_ms % 1000 <> 0 OR corr < NEW.t_ms OR corr + 100 + ceil(NEW.incertidumbre_reloj_ms)::bigint >= NEW.t_ms + 1000 THEN   -- v4: margen + incertidumbre
      RAISE EXCEPTION 'vivo_pred_1s: fuera de plazo (modelo %, t_ms %, hora corregida %)', NEW.modelo_id, NEW.t_ms, corr;
    END IF;
    RETURN NEW;
  END IF;
  IF TG_OP = 'DELETE' THEN
    IF inm_old THEN RAISE EXCEPTION 'vivo_pred_1s: registro inmutable (modelo %, t_ms %)', OLD.modelo_id, OLD.t_ms; END IF;
    RETURN OLD;
  END IF;
  IF NOT (inm_old OR inm_new) THEN RETURN NEW; END IF;                                                    -- modelos de prueba: libres
  IF ROW(NEW.modelo_id, NEW.t_ms, NEW.p_sube, NEW.p_cruda, NEW.mid, NEW.obi, NEW.latencia_ms, NEW.creado, NEW.desfase_reloj_ms, NEW.incertidumbre_reloj_ms, NEW.antiguedad_medida_ms)
     IS DISTINCT FROM ROW(OLD.modelo_id, OLD.t_ms, OLD.p_sube, OLD.p_cruda, OLD.mid, OLD.obi, OLD.latencia_ms, OLD.creado, OLD.desfase_reloj_ms, OLD.incertidumbre_reloj_ms, OLD.antiguedad_medida_ms) THEN
    RAISE EXCEPTION 'vivo_pred_1s: solo se completa el resultado (modelo %, t_ms %)', OLD.modelo_id, OLD.t_ms;
  END IF;
  IF OLD.estado IS NULL THEN                                                                              -- filas anteriores a v2
    IF NEW.estado IS NOT NULL OR ((OLD.d1_real IS NOT NULL OR OLD.acierto IS NOT NULL)
       AND ROW(NEW.d1_real, NEW.acierto) IS DISTINCT FROM ROW(OLD.d1_real, OLD.acierto)) THEN
      RAISE EXCEPTION 'vivo_pred_1s: el resultado ya estaba registrado (modelo %, t_ms %)', OLD.modelo_id, OLD.t_ms;
    END IF;
    RETURN NEW;
  END IF;
  IF OLD.estado <> 'pendiente' THEN
    IF ROW(NEW.d1_real, NEW.acierto, NEW.estado) IS DISTINCT FROM ROW(OLD.d1_real, OLD.acierto, OLD.estado) THEN
      RAISE EXCEPTION 'vivo_pred_1s: el resultado ya estaba registrado (modelo %, t_ms %)', OLD.modelo_id, OLD.t_ms;
    END IF;
    RETURN NEW;
  END IF;
  IF ahora < OLD.t_ms + 1000 THEN RAISE EXCEPTION 'vivo_pred_1s: no se resuelve antes del vencimiento (modelo %, t_ms %)', OLD.modelo_id, OLD.t_ms; END IF;
  SELECT r.d1, r.valido1, true INTO r_d1, r_v, hay FROM btc_cloud.vivo_fut_rasgos_1s r WHERE r.fuente = 'vivo' AND r.t_ms = OLD.t_ms;
  IF coalesce(hay, false) AND (r_v IS NOT NULL OR r_d1 IS NOT NULL) THEN                                  -- la BASE calcula el resultado
    NEW.d1_real := CASE WHEN r_d1 = 'NaN'::real THEN NULL ELSE r_d1 END;
    IF coalesce(r_v, false) AND r_d1 IS NOT NULL AND r_d1 <> 'NaN'::real THEN
      IF r_d1 = 0 THEN NEW.estado := 'sin_cambio'; NEW.acierto := NULL;
      ELSE NEW.estado := 'resuelta'; NEW.acierto := ((r_d1 > 0) = (OLD.p_sube > 0.5)); END IF;
    ELSE NEW.estado := 'invalida'; NEW.acierto := NULL; END IF;
    RETURN NEW;
  END IF;
  IF NEW.estado = 'caducada' AND ahora >= OLD.t_ms + 600000 THEN NEW.d1_real := NULL; NEW.acierto := NULL; RETURN NEW; END IF;
  IF ROW(NEW.d1_real, NEW.acierto, NEW.estado) IS DISTINCT FROM ROW(OLD.d1_real, OLD.acierto, OLD.estado) THEN
    RAISE EXCEPTION 'vivo_pred_1s: la fuente aún no tiene el resultado (modelo %, t_ms %)', OLD.modelo_id, OLD.t_ms;
  END IF;
  RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS vivo_pred_1s_guarda ON vivo_pred_1s;
CREATE TRIGGER vivo_pred_1s_guarda BEFORE INSERT OR UPDATE OR DELETE ON vivo_pred_1s FOR EACH ROW EXECUTE FUNCTION vivo_pred_1s_guarda();
CREATE OR REPLACE FUNCTION vivo_pred_1s_sin_truncate() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN RAISE EXCEPTION 'vivo_pred_1s: TRUNCATE prohibido (registro inmutable)'; END $$;
DROP TRIGGER IF EXISTS vivo_pred_1s_sin_truncate ON vivo_pred_1s;
CREATE TRIGGER vivo_pred_1s_sin_truncate BEFORE TRUNCATE ON vivo_pred_1s FOR EACH STATEMENT EXECUTE FUNCTION vivo_pred_1s_sin_truncate();

-- 3. Duelos: cohorte congelada (inicio, mínimos, protocolo y su sha256); solo se puede cerrar una vez
CREATE TABLE IF NOT EXISTS tia1s_duelos (
  id               serial PRIMARY KEY,
  tia_id           int    NOT NULL REFERENCES tia1s_modelos(id),
  rival_id         int    NOT NULL REFERENCES tia1s_modelos(id),
  fuente           text   NOT NULL DEFAULT 'vivo',
  inicio_ms        bigint NOT NULL,
  dias_min         int    NOT NULL CHECK (dias_min >= 1),
  cobertura_min_s  int    NOT NULL CHECK (cobertura_min_s BETWEEN 1 AND 86400),   -- segundos con predicción conjunta para un día evaluable
  protocolo        text   NOT NULL,                                                 -- ruta del plan congelado
  protocolo_sha256 text   NOT NULL,
  creado           timestamptz NOT NULL DEFAULT clock_timestamp(),
  cerrado_ms       bigint,
  CHECK (tia_id <> rival_id),
  UNIQUE (tia_id, rival_id, inicio_ms));
-- v2 (revisión r353): sellos sha256 de TODOS los artefactos de ambos modelos (incluidos los calibradores), N de cierre y fecha máxima congelados
ALTER TABLE tia1s_duelos ADD COLUMN IF NOT EXISTS sellos       jsonb;
ALTER TABLE tia1s_duelos ADD COLUMN IF NOT EXISTS n_dias_cierre int;
ALTER TABLE tia1s_duelos ADD COLUMN IF NOT EXISTS fecha_max_ms bigint;
CREATE OR REPLACE FUNCTION tia1s_duelos_guarda() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  IF TG_OP = 'DELETE' THEN RAISE EXCEPTION 'tia1s_duelos: un duelo no se borra (id %)', OLD.id; END IF;
  IF OLD.cerrado_ms IS NOT NULL OR ROW(NEW.id, NEW.tia_id, NEW.rival_id, NEW.fuente, NEW.inicio_ms, NEW.dias_min, NEW.cobertura_min_s,
     NEW.protocolo, NEW.protocolo_sha256, NEW.creado, NEW.sellos, NEW.n_dias_cierre, NEW.fecha_max_ms)
     IS DISTINCT FROM ROW(OLD.id, OLD.tia_id, OLD.rival_id, OLD.fuente, OLD.inicio_ms, OLD.dias_min, OLD.cobertura_min_s, OLD.protocolo,
     OLD.protocolo_sha256, OLD.creado, OLD.sellos, OLD.n_dias_cierre, OLD.fecha_max_ms) THEN
    RAISE EXCEPTION 'tia1s_duelos: solo se registra el cierre, una vez (id %)', OLD.id;
  END IF;
  RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS tia1s_duelos_guarda ON tia1s_duelos;
CREATE TRIGGER tia1s_duelos_guarda BEFORE UPDATE OR DELETE ON tia1s_duelos FOR EACH ROW EXECUTE FUNCTION tia1s_duelos_guarda();

-- 4. Sin TRUNCATE en modelos ni duelos (revisión r353)
CREATE OR REPLACE FUNCTION tia1s_sin_truncate() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN RAISE EXCEPTION '%: TRUNCATE prohibido (registro del duelo)', TG_TABLE_NAME; END $$;
DROP TRIGGER IF EXISTS tia1s_modelos_sin_truncate ON tia1s_modelos;
CREATE TRIGGER tia1s_modelos_sin_truncate BEFORE TRUNCATE ON tia1s_modelos FOR EACH STATEMENT EXECUTE FUNCTION tia1s_sin_truncate();
DROP TRIGGER IF EXISTS tia1s_duelos_sin_truncate ON tia1s_duelos;
CREATE TRIGGER tia1s_duelos_sin_truncate BEFORE TRUNCATE ON tia1s_duelos FOR EACH STATEMENT EXECUTE FUNCTION tia1s_sin_truncate();
