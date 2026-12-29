-- ENTRADAS DE CADA PREDICCIÓN (revisión r367 Q2: «guardar rasgos, versión y última observación con cada predicción»). 3FN e inmutable como
-- btc_cloud.prediccion. Se aplica al congelar un forward que lo use (forward_epu.py congelar); no cambia nada de P6 ni de P-LIQ.
SET search_path TO btc_cloud;

CREATE TABLE IF NOT EXISTS prediccion_rasgo (
  modelo_id int    NOT NULL,
  t_ms      bigint NOT NULL,
  rasgo     text   NOT NULL,                                   -- nombre de la columna de entrada (p. ej. 'ng_r20', 'epu_rt')
  valor     double precision NOT NULL,
  PRIMARY KEY (modelo_id, t_ms, rasgo),
  FOREIGN KEY (modelo_id, t_ms) REFERENCES prediccion (modelo_id, t_ms));

CREATE TABLE IF NOT EXISTS prediccion_version_dato (
  modelo_id   int    NOT NULL,
  t_ms        bigint NOT NULL,
  metrica_id  int    NOT NULL REFERENCES metrica (metrica_id),  -- serie con versiones (p. ej. usepuindxd)
  version_ms  bigint NOT NULL,                                  -- versión ALFRED usada (día, 00:00 UTC)
  t_ultimo_ms bigint NOT NULL,                                  -- última observación de esa versión que entró en el rasgo
  PRIMARY KEY (modelo_id, t_ms, metrica_id),
  FOREIGN KEY (modelo_id, t_ms) REFERENCES prediccion (modelo_id, t_ms),
  CHECK (t_ultimo_ms <= version_ms AND version_ms < t_ms));

CREATE OR REPLACE FUNCTION entrada_inmutable() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN RAISE EXCEPTION '% es un registro inmutable: % no está permitido', TG_TABLE_NAME, TG_OP; END $$;
DROP TRIGGER IF EXISTS prediccion_rasgo_inmutable ON prediccion_rasgo;
CREATE TRIGGER prediccion_rasgo_inmutable BEFORE UPDATE OR DELETE ON prediccion_rasgo FOR EACH ROW EXECUTE FUNCTION entrada_inmutable();
DROP TRIGGER IF EXISTS prediccion_rasgo_sin_truncate ON prediccion_rasgo;
CREATE TRIGGER prediccion_rasgo_sin_truncate BEFORE TRUNCATE ON prediccion_rasgo FOR EACH STATEMENT EXECUTE FUNCTION entrada_inmutable();
DROP TRIGGER IF EXISTS prediccion_version_inmutable ON prediccion_version_dato;
CREATE TRIGGER prediccion_version_inmutable BEFORE UPDATE OR DELETE ON prediccion_version_dato FOR EACH ROW EXECUTE FUNCTION entrada_inmutable();
DROP TRIGGER IF EXISTS prediccion_version_sin_truncate ON prediccion_version_dato;
CREATE TRIGGER prediccion_version_sin_truncate BEFORE TRUNCATE ON prediccion_version_dato FOR EACH STATEMENT EXECUTE FUNCTION entrada_inmutable();
