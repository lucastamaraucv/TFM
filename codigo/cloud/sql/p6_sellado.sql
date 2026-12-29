-- EJECUCIONES Y VALORACIONES DIARIAS SIMULADAS DE P6, SELLADAS (revisión r379 y r383, textual: «persistir precio/hora/hash y valoración diaria de P6»).
-- Motivo: btc_cloud.vela se ACTUALIZA cuando una descarga posterior trae otra versión de la vela (ON CONFLICT DO UPDATE en datos_3fn_eth.VELA) y
-- evaluar_p6.py usaba el precio vigente, así que una ejecución pasada podía cambiar. Aquí cada precio usado queda congelado en su PRIMER uso:
-- vela (t_ms), precio, descarga (descarga_dato guarda el sha256 del raw) y un sello sha256 de la fila. Solo se insertan filas FINALES (ventana ya
-- cerrada); nunca se actualizan ni se borran. La base comprueba al insertar que la ventana es la que corresponde, que el precio es el de la vela
-- (apertura, con volumen > 0) y que «sin_precio» solo se registra si de verdad no hay vela válida en la ventana.
-- Aplicar: psql -1 -v ON_ERROR_STOP=1 -f sql/p6_sellado.sql   (idempotente)
SET search_path = btc_cloud;

-- Ejecución simulada de cada decisión: primera vela de 1 min de Bitstamp BTCUSD con o > 0 y v > 0 que empieza en [primer minuto entero
-- posterior al registro de la decisión, + 30 min). Sin vela válida: 'sin_precio' (no se opera y la posición sigue).
CREATE TABLE IF NOT EXISTS p6_ejecucion (
  modelo_id        integer NOT NULL,
  t_ms             bigint  NOT NULL,
  ventana_desde_ms bigint  NOT NULL,
  ventana_hasta_ms bigint  NOT NULL,
  vela_t_ms        bigint,
  precio           double precision,
  descarga_id      integer REFERENCES descarga_dato (descarga_id),
  estado           text    NOT NULL CHECK (estado IN ('ejecutada', 'sin_precio')),
  sello_sha256     text    NOT NULL CHECK (sello_sha256 ~ '^[0-9a-f]{64}$'),
  registrado       timestamptz NOT NULL DEFAULT clock_timestamp(),
  PRIMARY KEY (modelo_id, t_ms),
  FOREIGN KEY (modelo_id, t_ms) REFERENCES prediccion (modelo_id, t_ms),
  CHECK (ventana_hasta_ms = ventana_desde_ms + 30 * 60000),
  CHECK ((estado = 'ejecutada') = (vela_t_ms IS NOT NULL AND precio > 0 AND descarga_id IS NOT NULL)),
  CHECK (estado = 'ejecutada' OR (vela_t_ms IS NULL AND precio IS NULL AND descarga_id IS NULL)),
  CHECK (vela_t_ms IS NULL OR (vela_t_ms >= ventana_desde_ms AND vela_t_ms < ventana_hasta_ms))
);

-- Valoración diaria (aunque ese día no haya decisión): primera vela de 1 min de Bitstamp BTCUSD con o > 0 y v > 0 en [día 00:00, día 00:10) UTC.
CREATE TABLE IF NOT EXISTS p6_valoracion (
  dia              date    PRIMARY KEY,
  ventana_desde_ms bigint  NOT NULL,
  ventana_hasta_ms bigint  NOT NULL,
  vela_t_ms        bigint,
  precio           double precision,
  descarga_id      integer REFERENCES descarga_dato (descarga_id),
  estado           text    NOT NULL CHECK (estado IN ('valorada', 'sin_precio')),
  sello_sha256     text    NOT NULL CHECK (sello_sha256 ~ '^[0-9a-f]{64}$'),
  registrado       timestamptz NOT NULL DEFAULT clock_timestamp(),
  CHECK (ventana_hasta_ms = ventana_desde_ms + 10 * 60000),
  CHECK ((estado = 'valorada') = (vela_t_ms IS NOT NULL AND precio > 0 AND descarga_id IS NOT NULL)),
  CHECK (estado = 'valorada' OR (vela_t_ms IS NULL AND precio IS NULL AND descarga_id IS NULL)),
  CHECK (vela_t_ms IS NULL OR (vela_t_ms >= ventana_desde_ms AND vela_t_ms < ventana_hasta_ms))
);

CREATE OR REPLACE FUNCTION p6_sellado_guarda() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE ahora bigint; desde bigint; cre timestamptz; pri bigint;
BEGIN
  IF TG_OP <> 'INSERT' THEN RAISE EXCEPTION '%: registro sellado (no se modifica ni se borra)', TG_TABLE_NAME; END IF;
  ahora := floor(extract(epoch FROM clock_timestamp()) * 1000)::bigint;
  IF NEW.ventana_hasta_ms + 60000 > ahora THEN RAISE EXCEPTION '%: la ventana aún no cerró', TG_TABLE_NAME; END IF;
  IF TG_TABLE_NAME = 'p6_ejecucion' THEN
    SELECT p.creado INTO cre FROM btc_cloud.prediccion p WHERE p.modelo_id = NEW.modelo_id AND p.t_ms = NEW.t_ms;
    desde := (floor(extract(epoch FROM cre) * 1000)::bigint / 60000 + 1) * 60000;                        -- primer minuto entero tras el registro
  ELSE
    desde := floor(extract(epoch FROM NEW.dia::timestamp AT TIME ZONE 'UTC') * 1000)::bigint;           -- día 00:00 UTC
  END IF;
  IF NEW.ventana_desde_ms <> desde THEN
    RAISE EXCEPTION '%: ventana % distinta de la que corresponde (%)', TG_TABLE_NAME, NEW.ventana_desde_ms, desde;
  END IF;
  SELECT min(v.t_ms) INTO pri FROM btc_cloud.vela v
   WHERE v.mercado = 'bitstamp_spot' AND v.simbolo = 'BTCUSD' AND v.intervalo = '1m' AND v.t_ms >= NEW.ventana_desde_ms AND v.t_ms < NEW.ventana_hasta_ms
     AND v.o > 0 AND v.v > 0;
  IF NEW.vela_t_ms IS NULL THEN
    IF pri IS NOT NULL THEN RAISE EXCEPTION '%: hay vela válida en la ventana (%): no es «sin precio»', TG_TABLE_NAME, pri; END IF;
  ELSIF pri IS DISTINCT FROM NEW.vela_t_ms OR NOT EXISTS (
      SELECT 1 FROM btc_cloud.vela v WHERE v.mercado = 'bitstamp_spot' AND v.simbolo = 'BTCUSD' AND v.intervalo = '1m' AND v.t_ms = NEW.vela_t_ms
         AND v.o = NEW.precio AND v.descarga_id = NEW.descarga_id) THEN
    RAISE EXCEPTION '%: precio o vela distintos de la primera vela válida vigente (%)', TG_TABLE_NAME, pri;
  END IF;
  NEW.registrado := clock_timestamp();
  RETURN NEW;
END $$;

CREATE OR REPLACE FUNCTION p6_sellado_sin_truncate() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN RAISE EXCEPTION '%: TRUNCATE prohibido (registro sellado)', TG_TABLE_NAME; END $$;

DROP TRIGGER IF EXISTS p6_ejecucion_guarda ON p6_ejecucion;
CREATE TRIGGER p6_ejecucion_guarda BEFORE INSERT OR UPDATE OR DELETE ON p6_ejecucion FOR EACH ROW EXECUTE FUNCTION p6_sellado_guarda();
DROP TRIGGER IF EXISTS p6_ejecucion_sin_truncate ON p6_ejecucion;
CREATE TRIGGER p6_ejecucion_sin_truncate BEFORE TRUNCATE ON p6_ejecucion FOR EACH STATEMENT EXECUTE FUNCTION p6_sellado_sin_truncate();
DROP TRIGGER IF EXISTS p6_valoracion_guarda ON p6_valoracion;
CREATE TRIGGER p6_valoracion_guarda BEFORE INSERT OR UPDATE OR DELETE ON p6_valoracion FOR EACH ROW EXECUTE FUNCTION p6_sellado_guarda();
DROP TRIGGER IF EXISTS p6_valoracion_sin_truncate ON p6_valoracion;
CREATE TRIGGER p6_valoracion_sin_truncate BEFORE TRUNCATE ON p6_valoracion FOR EACH STATEMENT EXECUTE FUNCTION p6_sellado_sin_truncate();
