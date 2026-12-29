-- DATOS EXTERNOS en 3FN (pedido del usuario 2026-10-24: «se debe insertar en pg con las mejores prácticas de diseño de base de datos hasta la
-- tercera forma»). IDEMPOTENTE. Se integra con los catálogos existentes: mercado, simbolo, intervalo.
-- 1FN: valores atómicos, una fila por (métrica, activo, instante). 2FN: todo atributo de observacion depende de la clave COMPLETA.
-- 3FN: sin dependencias transitivas (nombre/unidad/intervalo de la serie viven en metrica; licencia/URL del proveedor en fuente_dato;
-- procedencia en descarga_dato; significado de cada estado en estado_dato).
SET search_path = btc_cloud;

CREATE TABLE IF NOT EXISTS fuente_dato (
  fuente      text PRIMARY KEY,
  nombre      text NOT NULL,
  url_base    text NOT NULL,
  licencia    text NOT NULL,
  descripcion text NOT NULL);

CREATE TABLE IF NOT EXISTS activo (
  activo text PRIMARY KEY,
  nombre text NOT NULL);

CREATE TABLE IF NOT EXISTS estado_dato (
  estado      text PRIMARY KEY,
  descripcion text NOT NULL);

CREATE TABLE IF NOT EXISTS metrica (
  metrica_id  serial PRIMARY KEY,
  fuente      text NOT NULL REFERENCES fuente_dato,
  codigo      text NOT NULL,
  nombre      text NOT NULL,
  unidad      text NOT NULL,
  intervalo   text NOT NULL REFERENCES intervalo,
  descripcion text,
  UNIQUE (fuente, codigo));

CREATE TABLE IF NOT EXISTS descarga_dato (
  descarga_id serial PRIMARY KEY,
  fuente      text NOT NULL REFERENCES fuente_dato,
  url         text NOT NULL,
  archivo     text NOT NULL,
  sha256      char(64) NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'),
  bytes       bigint NOT NULL CHECK (bytes >= 0),
  utc         timestamptz NOT NULL DEFAULT now());

CREATE TABLE IF NOT EXISTS observacion (
  metrica_id  int    NOT NULL REFERENCES metrica,
  activo      text   NOT NULL REFERENCES activo,
  t_ms        bigint NOT NULL CHECK (t_ms > 0),                    -- inicio del periodo en UTC (00:00 en las diarias)
  valor       double precision NOT NULL CHECK (valor = valor),     -- sin NaN
  estado      text   NOT NULL REFERENCES estado_dato,
  descarga_id int    NOT NULL REFERENCES descarga_dato,          -- la última descarga que escribió el valor
  PRIMARY KEY (metrica_id, activo, t_ms));
CREATE INDEX IF NOT EXISTS observacion_t ON observacion (t_ms);
CREATE INDEX IF NOT EXISTS observacion_descarga ON observacion (descarga_id);

CREATE TABLE IF NOT EXISTS vela (
  mercado     text   NOT NULL REFERENCES mercado,
  simbolo     text   NOT NULL REFERENCES simbolo,
  intervalo   text   NOT NULL REFERENCES intervalo,
  t_ms        bigint NOT NULL CHECK (t_ms > 0),
  o double precision NOT NULL, h double precision NOT NULL, l double precision NOT NULL, c double precision NOT NULL,
  v double precision NOT NULL CHECK (v >= 0),
  descarga_id int    NOT NULL REFERENCES descarga_dato,
  PRIMARY KEY (mercado, simbolo, intervalo, t_ms),
  CHECK (h >= l AND h >= o AND h >= c AND l <= o AND l <= c));

INSERT INTO estado_dato VALUES
  ('flash',     'CoinMetrics: valor provisional del último día; se revisa después'),
  ('revisado',  'CoinMetrics: valor revisado'),
  ('publicado', 'publicado por la fuente sin estado de revisión')
ON CONFLICT (estado) DO NOTHING;
INSERT INTO activo VALUES ('BTC', 'Bitcoin') ON CONFLICT (activo) DO NOTHING;
INSERT INTO mercado VALUES ('bitstamp_spot', 'Bitstamp spot') ON CONFLICT (mercado) DO NOTHING;
INSERT INTO simbolo VALUES ('BTCUSD', 'BTC', 'USD') ON CONFLICT (simbolo) DO NOTHING;
INSERT INTO intervalo VALUES ('8h', 28800000) ON CONFLICT DO NOTHING;
INSERT INTO intervalo VALUES ('1M', 2629746000) ON CONFLICT DO NOTHING;   -- mes medio (365,2425/12 días); series mensuales (M2, balance del BoJ)
INSERT INTO fuente_dato VALUES
  ('coinmetrics',    'Coin Metrics Community API v4', 'https://community-api.coinmetrics.io/v4', 'Coin Metrics Community (CC BY-NC 4.0, con atribución)', 'Métricas de la cadena de BTC (diarias)'),
  ('blockchain.com', 'Blockchain.com Charts API',     'https://api.blockchain.info/charts',     'Términos de uso de Blockchain.com', 'Gráficos de la red de BTC'),
  ('binance_usdm',   'Binance USDⓈ-M Futures API',    'https://fapi.binance.com',               'Términos de la API pública de Binance', 'Financiación y prima del perpetuo BTCUSDT'),
  ('deribit',        'Deribit API v2 (pública)',      'https://www.deribit.com/api/v2/public',  'Términos de la API pública de Deribit', 'Índice de volatilidad implícita DVOL de BTC'),
  ('alternative.me', 'Crypto Fear & Greed Index',     'https://api.alternative.me/fng',         'Uso con atribución a alternative.me', 'Índice de miedo y codicia del mercado cripto'),
  ('defillama',      'DefiLlama Stablecoins API',     'https://stablecoins.llama.fi',           'Datos abiertos de DefiLlama', 'Oferta total de stablecoins en USD'),
  ('bitstamp',       'Bitstamp API v2',               'https://www.bitstamp.net/api/v2',        'Términos de la API pública de Bitstamp', 'Velas diarias de BTC/USD desde 2011')
ON CONFLICT (fuente) DO NOTHING;

-- Vistas de compatibilidad (mismos nombres y columnas que las tablas provisionales de la mañana)
CREATE OR REPLACE VIEW v_observacion_diaria AS
SELECT m.fuente, m.codigo AS metrica, m.nombre, m.unidad, o.activo, (to_timestamp(o.t_ms / 1000.0) AT TIME ZONE 'UTC')::date AS fecha,
       o.valor, o.estado, o.descarga_id
  FROM observacion o JOIN metrica m USING (metrica_id) WHERE m.intervalo = '1d';
