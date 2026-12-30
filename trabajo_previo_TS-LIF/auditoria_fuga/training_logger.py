"""
training_logger.py — Responsabilidad única: persistencia de logs de entrenamiento.

Guarda todo el historial de entrenamiento TIA-LIF en una base de datos SQLite
normalizada hasta la Tercera Forma Normal (3FN).

Schema (7 tablas):
  training_run        — identidad y ciclo de vida de la sesión
  run_hyperparams     — hiperparámetros (1:1 con training_run)
  epoch_summary       — pérdidas y LR por epoch
  epoch_math_checks   — checks booleanos TS-LIF y Atención + porcentajes
  epoch_tslif_metrics — métricas de neuronas TS-LIF (embed, Q, FFN)
  epoch_attn_metrics  — métricas de atención TS-33/34/35/36/42/43/50/51
  epoch_stability     — estabilidad Schur + pérdidas de regularización

Cumplimiento 3FN:
  1FN: cada atributo es atómico, sin grupos repetidos.
  2FN: no hay dependencias parciales (todas las no-clave dependen de toda la PK).
  3FN: no hay dependencias transitivas (ninguna no-clave depende de otra no-clave).

Este módulo no importa torch ni ningún componente del modelo TIA-LIF.
No modifica ninguna ecuación matemática (TS-1..TS-91).
"""

import datetime
import sqlite3
from pathlib import Path
from typing import Dict


class TrainingLogger:
    """
    Registra el historial de entrenamiento TIA-LIF en SQLite normalizado (3FN).

    Uso típico desde tia_lif_btc_model.py:
        from training_logger import TrainingLogger

        logger = TrainingLogger(Path("logs/tia_lif_training.db"))
        run_id = logger.start_run(args, device_str)

        for epoch in range(1, args.epochs + 1):
            # ... entrenamiento ...
            logger.log_epoch(run_id, epoch, train_total, train_mse,
                             val_mse, lr, trace_avg, check_pack)

        logger.end_run(run_id)
        logger.close()
    """

    # ──────────────────────────────────────────────────────────────────────────
    # DDL — definición de las 7 tablas en 3FN
    # ──────────────────────────────────────────────────────────────────────────
    _DDL = """
    CREATE TABLE IF NOT EXISTS training_run (
        run_id     INTEGER PRIMARY KEY AUTOINCREMENT,
        started_at TEXT    NOT NULL,
        ended_at   TEXT,
        device     TEXT    NOT NULL,
        model_out  TEXT    NOT NULL,
        csv_file   TEXT    NOT NULL,
        end_date   TEXT    NOT NULL
    );

    CREATE TABLE IF NOT EXISTS run_hyperparams (
        run_id           INTEGER PRIMARY KEY REFERENCES training_run(run_id),
        seq_len          INTEGER NOT NULL,
        d_model          INTEGER NOT NULL,
        d_ff             INTEGER NOT NULL,
        n_heads          INTEGER NOT NULL,
        ts_steps         INTEGER NOT NULL,
        att_steps        INTEGER NOT NULL,
        epochs           INTEGER NOT NULL,
        batch_size       INTEGER NOT NULL,
        lr               REAL    NOT NULL,
        train_ratio      REAL    NOT NULL,
        lambda2          REAL    NOT NULL,
        lambda3          REAL    NOT NULL,
        schur_margin     REAL    NOT NULL,
        c_max            REAL    NOT NULL,
        g_encoder        REAL    NOT NULL,
        last_step_weight REAL    NOT NULL,
        attn_content_min REAL    NOT NULL,
        task             TEXT    DEFAULT 'regression'
    );

    CREATE TABLE IF NOT EXISTS epoch_summary (
        epoch_id           INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id             INTEGER NOT NULL REFERENCES training_run(run_id),
        epoch              INTEGER NOT NULL,
        train_total        REAL    NOT NULL,
        train_mse          REAL    NOT NULL,
        val_mse            REAL    NOT NULL,
        learning_rate      REAL    NOT NULL,
        recorded_at        TEXT    NOT NULL,
        epoch_duration_sec REAL,
        UNIQUE(run_id, epoch)
    );

    CREATE TABLE IF NOT EXISTS epoch_math_checks (
        check_id                INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id                  INTEGER NOT NULL REFERENCES training_run(run_id),
        epoch                   INTEGER NOT NULL,
        tslif_pct               REAL    NOT NULL,
        attn_pct                REAL    NOT NULL,
        overall_pct             REAL    NOT NULL,
        checks_passed           INTEGER NOT NULL,
        checks_total            INTEGER NOT NULL,
        tslif_sd_binary_q       INTEGER NOT NULL,
        tslif_ss_binary_q       INTEGER NOT NULL,
        tslif_smix_range_q      INTEGER NOT NULL,
        tslif_sd_binary_ffn     INTEGER NOT NULL,
        tslif_ss_binary_ffn     INTEGER NOT NULL,
        embed_smix_in_01        INTEGER NOT NULL,
        schur_stable            INTEGER NOT NULL,
        attn_causal_future_zero INTEGER NOT NULL,
        attn_ts50_row_norm      INTEGER NOT NULL,
        attn_clip_ok            INTEGER NOT NULL,
        attn_score_finite       INTEGER NOT NULL,
        attn_anorm_finite       INTEGER NOT NULL,
        attn_content_active     INTEGER NOT NULL,
        UNIQUE(run_id, epoch)
    );

    CREATE TABLE IF NOT EXISTS epoch_tslif_metrics (
        tslif_id         INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id           INTEGER NOT NULL REFERENCES training_run(run_id),
        epoch            INTEGER NOT NULL,
        embed_spike_rate REAL,
        embed_smix_min   REAL,
        embed_smix_max   REAL,
        embed_sd_rate    REAL,
        embed_ss_rate    REAL,
        q_sd_rate        REAL,
        q_ss_rate        REAL,
        q_smix_min       REAL,
        q_smix_max       REAL,
        ff1_sd_rate      REAL,
        ff1_ss_rate      REAL,
        UNIQUE(run_id, epoch)
    );

    CREATE TABLE IF NOT EXISTS epoch_attn_metrics (
        attn_id             INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id              INTEGER NOT NULL REFERENCES training_run(run_id),
        epoch               INTEGER NOT NULL,
        sim_d_mean          REAL,
        sim_s_mean          REAL,
        sim_mix_mean        REAL,
        sim_norm_mean       REAL,
        tau_d_mean          REAL,
        tau_s_mean          REAL,
        a_step_mean         REAL,
        a_accum_mean        REAL,
        a_norm_mean         REAL,
        a_norm_max_mean     REAL,   -- Run27: media del max por fila (metrica real de selectividad WTA)
        gamma_att           REAL,   -- Run28: peso aprendible de attn_out en Z=s0+gamma*attn
        row_dev_max         REAL,
        clip_frac           REAL,
        future_nonzero_rate REAL,
        score_finite_rate   REAL,
        a_norm_finite_rate  REAL,
        UNIQUE(run_id, epoch)
    );

    CREATE TABLE IF NOT EXISTS epoch_stability (
        stability_id        INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id              INTEGER NOT NULL REFERENCES training_run(run_id),
        epoch               INTEGER NOT NULL,
        schur_max_violation REAL,
        loss_stab           REAL,
        loss_current        REAL,
        UNIQUE(run_id, epoch)
    );
    """

    # ──────────────────────────────────────────────────────────────────────────
    # Ciclo de vida
    # ──────────────────────────────────────────────────────────────────────────

    def __init__(self, db_path: Path) -> None:
        """Abre (o crea) la base de datos y aplica el DDL."""
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path))
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA journal_mode = WAL")
        for stmt in self._DDL.strip().split(";"):
            stmt = stmt.strip()
            if stmt:
                self._conn.execute(stmt)
        self._conn.commit()
        # Migracion: agrega epoch_duration_sec si la DB fue creada antes de esta version.
        existing = {
            row[1]
            for row in self._conn.execute("PRAGMA table_info(epoch_summary)").fetchall()
        }
        if "epoch_duration_sec" not in existing:
            self._conn.execute(
                "ALTER TABLE epoch_summary ADD COLUMN epoch_duration_sec REAL DEFAULT NULL"
            )
            self._conn.commit()
        # Migracion Run27: agrega a_norm_max_mean a epoch_attn_metrics si no existe.
        existing_attn = {
            row[1]
            for row in self._conn.execute("PRAGMA table_info(epoch_attn_metrics)").fetchall()
        }
        if "a_norm_max_mean" not in existing_attn:
            self._conn.execute(
                "ALTER TABLE epoch_attn_metrics ADD COLUMN a_norm_max_mean REAL DEFAULT NULL"
            )
            self._conn.commit()
        # Migracion Run28: agrega gamma_att a epoch_attn_metrics si no existe.
        if "gamma_att" not in existing_attn:
            self._conn.execute(
                "ALTER TABLE epoch_attn_metrics ADD COLUMN gamma_att REAL DEFAULT NULL"
            )
            self._conn.commit()

    def close(self) -> None:
        """Cierra la conexión SQLite."""
        try:
            self._conn.close()
        except Exception:
            pass

    # ──────────────────────────────────────────────────────────────────────────
    # API pública
    # ──────────────────────────────────────────────────────────────────────────

    def start_run(self, args, device_str: str) -> int:
        """
        Registra una nueva sesión de entrenamiento.
        Inserta en training_run y run_hyperparams.
        Devuelve el run_id asignado.
        """
        now = self._now()
        cur = self._conn.execute(
            "INSERT INTO training_run (started_at, device, model_out, csv_file, end_date) "
            "VALUES (?, ?, ?, ?, ?)",
            (now, device_str, str(args.model_out), str(args.csv), str(args.end_date)),
        )
        run_id = cur.lastrowid
        self._conn.execute(
            """INSERT INTO run_hyperparams
               (run_id, seq_len, d_model, d_ff, n_heads, ts_steps, att_steps,
                epochs, batch_size, lr, train_ratio, lambda2, lambda3,
                schur_margin, c_max, g_encoder, last_step_weight, attn_content_min, task)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (run_id, args.seq_len, args.d_model, args.d_ff, args.n_heads,
             args.ts_steps, args.att_steps, args.epochs, args.batch_size,
             args.lr, args.train_ratio, args.lambda2, args.lambda3,
             args.schur_margin, args.c_max, args.g_encoder,
             args.last_step_weight, args.attn_content_min,
             getattr(args, 'task', 'regression')),
        )
        self._conn.commit()
        return run_id

    def log_epoch(
        self,
        run_id: int,
        epoch: int,
        train_total: float,
        train_mse: float,
        val_mse: float,
        learning_rate: float,
        trace_avg: Dict[str, float],
        check_pack: Dict[str, object],
        epoch_duration_sec: float = None,
    ) -> None:
        """
        Inserta las métricas de un epoch en las 5 tablas temáticas:
          epoch_summary, epoch_math_checks, epoch_tslif_metrics,
          epoch_attn_metrics, epoch_stability.
        Todo se escribe en una única transacción.
        epoch_duration_sec: tiempo real de wall-clock del epoch (segundos).
        """
        now = self._now()
        tc      = check_pack.get("tslif_checks", {})
        ac      = check_pack.get("attn_checks", {})
        overall = check_pack.get("overall_checks", {})

        checks_passed = sum(1 for v in overall.values() if v)
        checks_total  = len(overall)

        with self._conn:
            self._insert_epoch_summary(
                run_id, epoch, train_total, train_mse, val_mse,
                learning_rate, now, epoch_duration_sec,
            )
            self._insert_math_checks(
                run_id, epoch, check_pack, tc, ac, checks_passed, checks_total
            )
            self._insert_tslif_metrics(run_id, epoch, trace_avg)
            self._insert_attn_metrics(run_id, epoch, trace_avg)
            self._insert_stability(run_id, epoch, trace_avg)

    def end_run(self, run_id: int) -> None:
        """Sella la sesión con el timestamp de fin."""
        self._conn.execute(
            "UPDATE training_run SET ended_at = ? WHERE run_id = ?",
            (self._now(), run_id),
        )
        self._conn.commit()

    # ──────────────────────────────────────────────────────────────────────────
    # Métodos privados — un método por tabla epoch
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _now() -> str:
        return datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"

    @staticmethod
    def _b(d: dict, k: str) -> int:
        """Convierte un booleano del dict de checks a 0/1 para SQLite."""
        return 1 if d.get(k, False) else 0

    @staticmethod
    def _g(trace: dict, k: str, default: float = 0.0) -> float:
        """Extrae un float de trace_avg con valor por defecto."""
        return trace.get(k, default)

    def _insert_epoch_summary(
        self,
        run_id: int, epoch: int,
        train_total: float, train_mse: float, val_mse: float,
        learning_rate: float, now: str,
        epoch_duration_sec: float = None,
    ) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO epoch_summary "
            "(run_id, epoch, train_total, train_mse, val_mse, "
            " learning_rate, recorded_at, epoch_duration_sec) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (run_id, epoch, train_total, train_mse, val_mse,
             learning_rate, now, epoch_duration_sec),
        )

    def _insert_math_checks(
        self,
        run_id: int, epoch: int,
        check_pack: dict, tc: dict, ac: dict,
        checks_passed: int, checks_total: int,
    ) -> None:
        b = self._b
        self._conn.execute(
            """INSERT OR REPLACE INTO epoch_math_checks
               (run_id, epoch, tslif_pct, attn_pct, overall_pct,
                checks_passed, checks_total,
                tslif_sd_binary_q, tslif_ss_binary_q, tslif_smix_range_q,
                tslif_sd_binary_ffn, tslif_ss_binary_ffn,
                embed_smix_in_01, schur_stable,
                attn_causal_future_zero, attn_ts50_row_norm, attn_clip_ok,
                attn_score_finite, attn_anorm_finite, attn_content_active)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (run_id, epoch,
             check_pack.get("tslif_pct",    0.0),
             check_pack.get("attn_pct",     0.0),
             check_pack.get("overall_pct",  0.0),
             checks_passed, checks_total,
             b(tc, "tslif_sd_binary_q"),    b(tc, "tslif_ss_binary_q"),
             b(tc, "tslif_smix_range_q"),   b(tc, "tslif_sd_binary_ffn"),
             b(tc, "tslif_ss_binary_ffn"),  b(tc, "embed_smix_in_01"),
             b(tc, "schur_stable"),
             b(ac, "attn_causal_future_zero"), b(ac, "attn_ts50_row_norm"),
             b(ac, "attn_clip_ok"),            b(ac, "attn_score_finite"),
             b(ac, "attn_anorm_finite"),       b(ac, "attn_content_active")),
        )

    def _insert_tslif_metrics(
        self, run_id: int, epoch: int, t: Dict[str, float]
    ) -> None:
        g = self._g
        self._conn.execute(
            """INSERT OR REPLACE INTO epoch_tslif_metrics
               (run_id, epoch,
                embed_spike_rate, embed_smix_min, embed_smix_max,
                embed_sd_rate, embed_ss_rate,
                q_sd_rate, q_ss_rate, q_smix_min, q_smix_max,
                ff1_sd_rate, ff1_ss_rate)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (run_id, epoch,
             g(t, "embed_spike_rate"), g(t, "embed_smix_min"), g(t, "embed_smix_max"),
             g(t, "embed_ts_sd_rate"), g(t, "embed_ts_ss_rate"),
             g(t, "attn_q_ts_sd_rate"), g(t, "attn_q_ts_ss_rate"),
             g(t, "attn_q_ts_smix_min"), g(t, "attn_q_ts_smix_max"),
             g(t, "ffn_ff1_ts_sd_rate"), g(t, "ffn_ff1_ts_ss_rate")),
        )

    def _insert_attn_metrics(
        self, run_id: int, epoch: int, t: Dict[str, float]
    ) -> None:
        g = self._g
        self._conn.execute(
            """INSERT OR REPLACE INTO epoch_attn_metrics
               (run_id, epoch,
                sim_d_mean, sim_s_mean, sim_mix_mean, sim_norm_mean,
                tau_d_mean, tau_s_mean, a_step_mean, a_accum_mean,
                a_norm_mean, a_norm_max_mean, gamma_att, row_dev_max, clip_frac,
                future_nonzero_rate, score_finite_rate, a_norm_finite_rate)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (run_id, epoch,
             g(t, "attn_ts33_sim_d_mean"),   g(t, "attn_ts34_sim_s_mean"),
             g(t, "attn_ts35_sim_mix_mean"),  g(t, "attn_ts36_sim_norm_mean"),
             g(t, "attn_ts42_tau_d_mean"),    g(t, "attn_ts43_tau_s_mean"),
             g(t, "attn_ts46_a_step_mean"),   g(t, "attn_ts49_a_accum_mean"),
             g(t, "attn_ts50_a_norm_mean"),   g(t, "attn_ts50_a_norm_max_mean"),
             g(t, "gamma_att"),
             g(t, "attn_ts50_row_dev_max"),
             g(t, "attn_ts51_clip_frac"),
             g(t, "attn_future_nonzero_rate"), g(t, "attn_score_finite_rate"),
             g(t, "attn_a_norm_finite_rate")),
        )

    def _insert_stability(
        self, run_id: int, epoch: int, t: Dict[str, float]
    ) -> None:
        g = self._g
        self._conn.execute(
            """INSERT OR REPLACE INTO epoch_stability
               (run_id, epoch, schur_max_violation, loss_stab, loss_current)
               VALUES (?,?,?,?,?)""",
            (run_id, epoch,
             g(t, "schur_max_violation"),
             g(t, "loss_stab"), g(t, "loss_current")),
        )

    # ──────────────────────────────────────────────────────────────────────────
    # INDICADORES SQL — consultas directas por ecuacion TIA-LIF
    #
    # Cada metodo ejecuta una consulta SQLite y devuelve lista de dicts.
    # Parametro run_id=None -> usa el run mas reciente automaticamente.
    # Referencia ecuaciones: TS-1..TS-91 (base matematica TIA-LIF).
    # ──────────────────────────────────────────────────────────────────────────

    def _resolve_run(self, run_id) -> int:
        """Resuelve run_id: None -> MAX(run_id) de training_run."""
        if run_id is not None:
            return run_id
        row = self._conn.execute(
            "SELECT MAX(run_id) FROM training_run"
        ).fetchone()
        return row[0] if row and row[0] is not None else 1

    def _q(self, sql: str, params: tuple = ()) -> list:
        """Ejecuta SQL y devuelve lista de dicts con nombres de columna."""
        cur = self._conn.execute(sql, params)
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    # --- TS-1..5: Neurona TS-LIF dual-compartment (dendrita + soma) ----------

    def q_ts1_dead_dendrite(self, run_id=None) -> list:
        """
        TS-1: vd[t] = a1*vd[t-1] + b1*vs[t-1] + (1-a1)*c[t] - g1*sd[t-1]
        Detecta si la dendrita del FFN esta muerta (ff1_sd_rate=0).
        Un sd_rate=0 implica que vd[t] nunca supera vth -> gradiente bloqueado.
        """
        rid = self._resolve_run(run_id)
        return self._q("""
            SELECT epoch, ff1_sd_rate, ff1_ss_rate,
                   CASE WHEN ff1_sd_rate = 0.0 THEN 'MUERTA' ELSE 'ACTIVA' END AS dendrita_ffn,
                   CASE WHEN ff1_ss_rate > 0.4  THEN 'SATURADA' ELSE 'OK'  END AS soma_ffn
            FROM epoch_tslif_metrics WHERE run_id = ? ORDER BY epoch
        """, (rid,))

    def q_ts5_smix_evolution(self, run_id=None) -> list:
        """
        TS-5: sd[t]=H(vd[t]-vth), ss[t]=H(vs[t]-vth)
        TS-6: smix[t] = k*sd[t] + (1-k)*ss[t]  (mezcla multi-escala)
        Evolucion de embed_spike_rate y tasas sd/ss en embed, Q, FFN.
        smix debe estar en [0,1] para TS-70 (Z = Attn + S).
        """
        rid = self._resolve_run(run_id)
        return self._q("""
            SELECT epoch,
                   embed_spike_rate, embed_smix_min, embed_smix_max,
                   embed_sd_rate, embed_ss_rate,
                   q_sd_rate, q_ss_rate,
                   ff1_sd_rate, ff1_ss_rate
            FROM epoch_tslif_metrics WHERE run_id = ? ORDER BY epoch
        """, (rid,))

    # --- TS-8a: Condicion Schur de estabilidad --------------------------------

    def q_ts8a_schur_stability(self, run_id=None) -> list:
        """
        TS-8a: a1 + a2 + b1*b2 < 1 + a1*a2  (condicion Schur)
        Consulta schur_max_violation por epoch.
        0.0 = condicion satisfecha (estable). >0 = violacion detectada.
        """
        rid = self._resolve_run(run_id)
        return self._q("""
            SELECT epoch, schur_max_violation, loss_stab, loss_current,
                   CASE WHEN schur_max_violation = 0.0 THEN 'ESTABLE'
                        ELSE 'VIOLACION'
                   END AS estado_schur
            FROM epoch_stability WHERE run_id = ? ORDER BY epoch
        """, (rid,))

    # --- TS-33..36: Spike Coincidence Attention -------------------------------

    def q_ts33_sim_evolution(self, run_id=None) -> list:
        """
        TS-33: Simd = (Sd_q * Sd_k^T) / (dk * Ts)   [coincidencia dendritica]
        TS-34: Sims = (Ss_q * Ss_k^T) / (dk * Ts)   [coincidencia somatica]
        TS-35: Sim  = w*Simd + (1-w)*Sims            [similitud mixta]
        TS-36: Sim_norm = Sim / max(Sim)             [normalizacion]
        Evolucion de similitudes de spikes. Si sim_mix_mean es constante
        entre epochs, la atencion no esta diferenciando patrones.
        """
        rid = self._resolve_run(run_id)
        return self._q("""
            SELECT epoch,
                   sim_d_mean, sim_s_mean, sim_mix_mean, sim_norm_mean,
                   a_norm_mean
            FROM epoch_attn_metrics WHERE run_id = ? ORDER BY epoch
        """, (rid,))

    def q_ts35_attention_learning(self, run_id=None) -> list:
        """
        TS-35: Verifica si la atencion esta aprendiendo midiendo la variacion
        de sim_mix y a_norm entre epochs (MAX - MIN).
        Variacion < 0.05 -> atencion colapsada (proyecciones Q/K congeladas).
        """
        rid = self._resolve_run(run_id)
        rows = self._q("""
            SELECT MIN(sim_mix_mean) AS sim_mix_min, MAX(sim_mix_mean) AS sim_mix_max,
                   MIN(a_norm_mean)  AS a_norm_min,  MAX(a_norm_mean)  AS a_norm_max,
                   COUNT(*)          AS n_epochs
            FROM epoch_attn_metrics WHERE run_id = ?
        """, (rid,))
        if rows:
            r = rows[0]
            smx = (r["sim_mix_max"] or 0.0) - (r["sim_mix_min"] or 0.0)
            anv = (r["a_norm_max"]  or 0.0) - (r["a_norm_min"]  or 0.0)
            r["sim_mix_variacion"] = round(smx, 6)
            r["a_norm_variacion"]  = round(anv, 6)
            r["atencion_colapso"]  = smx < 0.05
        return rows

    # --- TS-42/43: Umbral adaptativo WTA ------------------------------------

    def q_ts42_tau_evolution(self, run_id=None) -> list:
        """
        TS-42: tau_d = max(Ud) - Delta   [umbral adaptativo dendritico]
        TS-43: tau_s = max(Us) - Delta   [umbral adaptativo somatico]
        Evolucion de umbrales adaptativos. Si tau es constante, el WTA
        no esta ajustando su selectividad entre epochs.
        """
        rid = self._resolve_run(run_id)
        return self._q("""
            SELECT epoch, tau_d_mean, tau_s_mean, clip_frac, future_nonzero_rate
            FROM epoch_attn_metrics WHERE run_id = ? ORDER BY epoch
        """, (rid,))

    # --- TS-50/51: A_norm + clip C_max=10 ------------------------------------

    def q_ts50_anorm_clip(self, run_id=None) -> list:
        """
        TS-50: A_norm = A_accum / sum(A_accum)   [atencion normalizada]
        TS-51: clip(A_norm, C_max=10)
        a_norm_mean debe variar entre epochs (proyecciones aprendiendo).
        clip_frac > 0.01 indica saturacion de atencion.
        """
        rid = self._resolve_run(run_id)
        return self._q("""
            SELECT epoch, a_norm_mean, a_step_mean, a_accum_mean,
                   clip_frac,
                   CASE WHEN clip_frac > 0.01 THEN 'SATURADO' ELSE 'OK' END AS clip_estado
            FROM epoch_attn_metrics WHERE run_id = ? ORDER BY epoch
        """, (rid,))

    # --- TS-70: Z = Attn + S (mascara causal + smix en [0,1]) ----------------

    def q_ts70_causal_mask(self, run_id=None) -> list:
        """
        TS-70: Z = Attn + S  (ambos deben estar en [0,1])
        future_nonzero_rate = 0 -> mascara causal correcta (no hay fuga).
        embed_smix_in_01 = 1 -> S ∈ [0,1] como exige TS-70.
        """
        rid = self._resolve_run(run_id)
        return self._q("""
            SELECT a.epoch, a.future_nonzero_rate,
                   m.embed_smix_in_01,
                   CASE WHEN a.future_nonzero_rate = 0.0 THEN 'CAUSAL OK'
                        ELSE 'FUGA FUTURA'
                   END AS mascara_causal,
                   CASE WHEN m.embed_smix_in_01 = 1 THEN 'smix OK'
                        ELSE 'smix FUERA [0,1]'
                   END AS smix_rango
            FROM epoch_attn_metrics a
            JOIN epoch_math_checks  m USING (run_id, epoch)
            WHERE a.run_id = ? ORDER BY a.epoch
        """, (rid,))

    # --- TS-75: Output = TS_LIF(FF2 + Z) (residual del FFN) ------------------

    def q_ts75_ffn_health(self, run_id=None) -> list:
        """
        TS-75: Output = TS_LIF(FF2 + Z)
        El compartimiento dendritico (TS-1) en el FFN debe generar spikes
        para que el gradiente fluya correctamente por esta ecuacion.
        ff1_sd_rate=0 implica que el camino TS-75 esta bloqueado.
        """
        rid = self._resolve_run(run_id)
        return self._q("""
            SELECT epoch, ff1_sd_rate, ff1_ss_rate,
                   CASE
                       WHEN ff1_sd_rate = 0.0 AND ff1_ss_rate < 0.01 THEN 'MUERTA TOTAL'
                       WHEN ff1_sd_rate = 0.0                         THEN 'DENDRITA MUERTA'
                       WHEN ff1_ss_rate > 0.4                         THEN 'SOMA SATURADA'
                       ELSE 'SALUDABLE'
                   END AS estado_ts75
            FROM epoch_tslif_metrics WHERE run_id = ? ORDER BY epoch
        """, (rid,))

    # --- TS-81 BTC: L = L_MSE + 0.01*L_stab + 0.001*L_current ---------------

    def q_ts81_loss_evolution(self, run_id=None) -> list:
        """
        TS-81 BTC: L = L_MSE + 0.01*L_stab + 0.001*L_current
        Evolucion de todas las componentes de la perdida por epoch.
        train_mse >= 0.99 constantemente = predictor trivial (y=0 siempre).
        Con targets z-scored, MSE=1.0 es el baseline trivial.
        """
        rid = self._resolve_run(run_id)
        return self._q("""
            SELECT s.epoch, s.train_mse, s.val_mse, s.train_total,
                   st.loss_stab, st.loss_current,
                   CASE WHEN s.train_mse >= 0.99 THEN 'TRIVIAL' ELSE 'APRENDIENDO' END AS estado
            FROM epoch_summary  s
            JOIN epoch_stability st USING (run_id, epoch)
            WHERE s.run_id = ? ORDER BY s.epoch
        """, (rid,))

    # --- Diagnostico global ---------------------------------------------------

    def q_trivial_predictor_check(self, run_id=None) -> list:
        """
        Detecta si la red es un predictor trivial (predice siempre la media).
        Devuelve: n_trivial, n_total, avg/min/max train_mse, best_val_mse.
        """
        rid = self._resolve_run(run_id)
        rows = self._q("""
            SELECT COUNT(*) AS n_total,
                   SUM(CASE WHEN train_mse >= 0.99 THEN 1 ELSE 0 END) AS n_trivial,
                   AVG(train_mse) AS avg_train_mse,
                   MIN(train_mse) AS min_train_mse,
                   MAX(train_mse) AS max_train_mse,
                   MIN(val_mse)   AS best_val_mse
            FROM epoch_summary WHERE run_id = ?
        """, (rid,))
        if rows:
            r = rows[0]
            r["es_trivial"] = (r["n_trivial"] or 0) == (r["n_total"] or 0)
        return rows

    def q_diagnostico_completo(self, run_id=None) -> list:
        """
        Diagnostico global: une todas las tablas por epoch y expone el estado
        de cada componente matematico TIA-LIF en una sola consulta.
        Columnas clave: predictor_trivial, dendrita_muerta, schur, causal.
        """
        rid = self._resolve_run(run_id)
        return self._q("""
            SELECT
                s.epoch,
                s.train_mse,
                s.val_mse,
                t.embed_spike_rate,
                t.ff1_sd_rate,
                t.ff1_ss_rate,
                a.sim_mix_mean,
                a.a_norm_mean,
                a.future_nonzero_rate,
                st.schur_max_violation,
                st.loss_stab,
                m.overall_pct,
                CASE WHEN s.train_mse >= 0.99      THEN 'SI'   ELSE 'NO'   END AS predictor_trivial,
                CASE WHEN t.ff1_sd_rate = 0.0      THEN 'SI'   ELSE 'NO'   END AS dendrita_muerta,
                CASE WHEN st.schur_max_violation=0  THEN 'OK'  ELSE 'VIOL' END AS schur,
                CASE WHEN a.future_nonzero_rate=0   THEN 'OK'  ELSE 'FUGA' END AS causal
            FROM epoch_summary        s
            JOIN epoch_tslif_metrics  t  USING (run_id, epoch)
            JOIN epoch_attn_metrics   a  USING (run_id, epoch)
            JOIN epoch_stability       st USING (run_id, epoch)
            JOIN epoch_math_checks     m  USING (run_id, epoch)
            WHERE s.run_id = ? ORDER BY s.epoch
        """, (rid,))

    def print_report(self, run_id=None) -> None:
        """
        Imprime un reporte completo de indicadores TIA-LIF para el run dado.
        Llama a todos los indicadores SQL y formatea la salida en consola.
        """
        rid = self._resolve_run(run_id)
        SEP = "-" * 72

        print("=" * 72)
        print(f"  REPORTE INDICADORES TIA-LIF  run_id={rid}")
        print("=" * 72)

        # TS-81: perdida
        print("\n[TS-81 BTC] L = L_MSE + 0.01*L_stab + 0.001*L_current")
        print(SEP)
        print(f"  {'ep':>3}  {'mse_tr':>8}  {'mse_val':>8}  {'L_stab':>10}  "
              f"{'L_curr':>10}  estado")
        for r in self.q_ts81_loss_evolution(rid):
            print(f"  {r['epoch']:>3}  {r['train_mse']:>8.5f}  {r['val_mse']:>8.5f}  "
                  f"{r['loss_stab']:>10.2e}  {r['loss_current']:>10.2e}  {r['estado']}")

        # TS-1: dendrita muerta
        print("\n[TS-1/TS-75] Dendritas TS-LIF (sd_rate) y soma (ss_rate)")
        print(SEP)
        print(f"  {'ep':>3}  {'ff1_sd':>8}  {'ff1_ss':>8}  estado_ts75")
        for r in self.q_ts75_ffn_health(rid):
            print(f"  {r['epoch']:>3}  {r['ff1_sd_rate']:>8.4f}  "
                  f"{r['ff1_ss_rate']:>8.4f}  {r['estado_ts75']}")

        # TS-33..36: atencion
        print("\n[TS-33..36] Spike Coincidence Attention (sim_d, sim_s, sim_mix)")
        print(SEP)
        print(f"  {'ep':>3}  {'sim_d':>7}  {'sim_s':>7}  {'sim_mix':>8}  {'a_norm':>8}")
        for r in self.q_ts33_sim_evolution(rid):
            sd = r["sim_d_mean"]  if r["sim_d_mean"]  is not None else float("nan")
            ss = r["sim_s_mean"]  if r["sim_s_mean"]  is not None else float("nan")
            sm = r["sim_mix_mean"] if r["sim_mix_mean"] is not None else float("nan")
            an = r["a_norm_mean"] if r["a_norm_mean"] is not None else float("nan")
            print(f"  {r['epoch']:>3}  {sd:>7.4f}  {ss:>7.4f}  {sm:>8.4f}  {an:>8.4f}")

        al = self.q_ts35_attention_learning(rid)
        if al:
            r = al[0]
            print(f"\n  sim_mix variacion={r['sim_mix_variacion']:.4f}  "
                  f"a_norm variacion={r['a_norm_variacion']:.6f}  "
                  f"colapso={'SI' if r['atencion_colapso'] else 'NO'}")

        # TS-8a: Schur
        print("\n[TS-8a] Estabilidad Schur")
        print(SEP)
        print(f"  {'ep':>3}  {'schur_viol':>12}  {'loss_stab':>10}  estado")
        for r in self.q_ts8a_schur_stability(rid):
            print(f"  {r['epoch']:>3}  {r['schur_max_violation']:>12.2e}  "
                  f"{r['loss_stab']:>10.2e}  {r['estado_schur']}")

        # TS-70: causalidad
        print("\n[TS-70] Mascara causal (future_nonzero) y smix en [0,1]")
        print(SEP)
        for r in self.q_ts70_causal_mask(rid):
            print(f"  epoch={r['epoch']:>3}  future_nz={r['future_nonzero_rate']:.2e}  "
                  f"{r['mascara_causal']}  {r['smix_rango']}")

        # Trivial predictor
        print("\n[DIAGNOSTICO] Predictor trivial (MSE >= 0.99)")
        print(SEP)
        tp = self.q_trivial_predictor_check(rid)
        if tp:
            r = tp[0]
            print(f"  epochs_triviales={r['n_trivial']}/{r['n_total']}  "
                  f"avg_mse_train={r['avg_train_mse']:.5f}  "
                  f"best_val_mse={r['best_val_mse']:.5f}")
            print(f"  ES PREDICTOR TRIVIAL: {'SI' if r['es_trivial'] else 'NO'}")

        print("\n" + "=" * 72)
