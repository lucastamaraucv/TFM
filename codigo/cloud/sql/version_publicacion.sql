-- FECHA HISTÓRICA DE PUBLICACIÓN de una versión, separada de su CAPTURA (revisión r388, textual: «Separar fecha histórica de publicación y captura
-- actual»). observacion_version.version_ms es el instante en que se OBSERVÓ esa versión (captura propia o copia de la Wayback Machine); aquí se
-- guarda, para esa misma versión, cuándo la publicó oficialmente la fuente y de dónde sale esa fecha (crudo del calendario oficial).
-- Aplicar: psql -1 -v ON_ERROR_STOP=1 -f sql/version_publicacion.sql   (idempotente)
SET search_path = btc_cloud;
CREATE TABLE IF NOT EXISTS version_publicacion (
  metrica_id             integer NOT NULL REFERENCES metrica (metrica_id),
  activo                 text    NOT NULL REFERENCES activo (activo),
  version_ms             bigint  NOT NULL,                                -- captura (la de observacion_version)
  periodo_mas_reciente_ms bigint NOT NULL,                                -- último periodo que trae esa versión
  publicado_ms           bigint  NOT NULL,                                -- publicación oficial de ese periodo
  calendario_descarga_id bigint  NOT NULL REFERENCES descarga_dato (descarga_id),
  PRIMARY KEY (metrica_id, activo, version_ms),
  CHECK (publicado_ms <= version_ms)                                      -- una copia no puede ser anterior a su publicación
);
