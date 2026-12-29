-- AUSENCIAS EXPLÍCITAS por versión (revisión r388, textual: «`*` significa no publicado, nunca cero. Guardar instantánea completa, ausencias
-- explícitas, procedencia por fila y hora final de descarga»). observacion_version exige valor NOT NULL (lo usan ALFRED y P-G3), así que una fecha
-- que la fuente lista SIN valor publicado (p. ej. «*» de las estadísticas de intermediarios de la Fed de Nueva York) se guarda aquí, con la misma
-- clave de versión y su descarga. Una fecha no puede estar a la vez con valor y ausente en la misma versión.
-- Aplicar: psql -1 -v ON_ERROR_STOP=1 -f sql/version_ausencia.sql   (idempotente)
SET search_path = btc_cloud;
CREATE TABLE IF NOT EXISTS observacion_version_ausencia (
  metrica_id  integer NOT NULL REFERENCES metrica (metrica_id),
  activo      text    NOT NULL REFERENCES activo (activo),
  t_ms        bigint  NOT NULL,
  version_ms  bigint  NOT NULL,
  motivo      text    NOT NULL CHECK (motivo IN ('no_publicado')),
  descarga_id bigint  NOT NULL REFERENCES descarga_dato (descarga_id),
  PRIMARY KEY (metrica_id, activo, t_ms, version_ms),
  CHECK (t_ms <= version_ms + 86400000)
);
-- v2 (2026-10-25 22:52, revisión r389, textual): «La exclusión valor/ausencia se comprobará en ambas tablas y ambos órdenes, serializando las
-- escrituras por clave». Cada escritura toma un cerrojo de transacción por clave (metrica, activo, t, versión) ANTES de comprobar la otra tabla;
-- la segunda transacción espera a que la primera termine y, como la consulta del disparador toma una instantánea nueva (función VOLATILE en
-- READ COMMITTED), ve la fila ya confirmada y se rechaza.
-- Cerrojo por (métrica, activo, VERSIÓN), no por fila: una carga masiva (miles de filas de una versión en una transacción) toma UNA sola entrada
-- de la tabla de cerrojos compartida (max_locks_per_transaction 64 × max_connections 100); la comprobación sigue siendo fila a fila. t queda en la
-- firma por claridad y no entra en la clave.
CREATE OR REPLACE FUNCTION version_clave_cerrojo(m integer, a text, t bigint, v bigint) RETURNS void LANGUAGE sql AS $$
  SELECT pg_advisory_xact_lock(hashtextextended('obsver|' || m || '|' || a || '|' || v, 0));
$$;
CREATE OR REPLACE FUNCTION version_ausencia_guarda() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  PERFORM btc_cloud.version_clave_cerrojo(NEW.metrica_id, NEW.activo, NEW.t_ms, NEW.version_ms);
  IF EXISTS (SELECT 1 FROM btc_cloud.observacion_version v WHERE v.metrica_id = NEW.metrica_id AND v.activo = NEW.activo AND v.t_ms = NEW.t_ms
             AND v.version_ms = NEW.version_ms) THEN
    RAISE EXCEPTION 'observacion_version_ausencia: % ya tiene valor en la versión %', NEW.t_ms, NEW.version_ms;
  END IF;
  RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS version_ausencia_guarda ON observacion_version_ausencia;
CREATE TRIGGER version_ausencia_guarda BEFORE INSERT OR UPDATE ON observacion_version_ausencia FOR EACH ROW EXECUTE FUNCTION version_ausencia_guarda();
CREATE OR REPLACE FUNCTION version_valor_guarda() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  PERFORM btc_cloud.version_clave_cerrojo(NEW.metrica_id, NEW.activo, NEW.t_ms, NEW.version_ms);
  IF EXISTS (SELECT 1 FROM btc_cloud.observacion_version_ausencia a WHERE a.metrica_id = NEW.metrica_id AND a.activo = NEW.activo AND a.t_ms = NEW.t_ms
             AND a.version_ms = NEW.version_ms) THEN
    RAISE EXCEPTION 'observacion_version: % está registrada como NO PUBLICADA en la versión %', NEW.t_ms, NEW.version_ms;
  END IF;
  RETURN NEW;
END $$;
DROP TRIGGER IF EXISTS version_valor_guarda ON observacion_version;
CREATE TRIGGER version_valor_guarda BEFORE INSERT OR UPDATE ON observacion_version FOR EACH ROW EXECUTE FUNCTION version_valor_guarda();
