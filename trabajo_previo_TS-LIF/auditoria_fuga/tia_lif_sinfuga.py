import argparse
import json
import math
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

from training_logger import TrainingLogger

# ── Autodetectar g++ de WinLibs si no está en PATH (Windows sin compilador en PATH) ──
_WINLIBS_GPP = Path(os.environ.get("LOCALAPPDATA", "")) / (
    "Microsoft/WinGet/Packages/"
    "BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe/"
    "mingw64/bin"
)
if _WINLIBS_GPP.exists() and str(_WINLIBS_GPP) not in os.environ.get("PATH", ""):
    os.environ["PATH"] = str(_WINLIBS_GPP) + os.pathsep + os.environ.get("PATH", "")
    try:
        import torch._inductor.config as _ind_cfg
        _ind_cfg.cpp.cxx = [str(_WINLIBS_GPP / "g++.exe")]
    except Exception:
        pass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

try:
    import numba
    from numba import jit, prange, float64, int64, boolean
    from numba import set_num_threads as numba_set_num_threads
    NUMBA_AVAILABLE = True
except Exception:
    NUMBA_AVAILABLE = False
    numba_set_num_threads = None

try:
    import torch_directml
    DML_AVAILABLE = torch_directml.is_available()
except Exception:
    torch_directml = None
    DML_AVAILABLE = False

HAS_NUMBA = NUMBA_AVAILABLE


# ── Single-instance lock ───────────────────────────────────────────────────────
# Ocupa un puerto TCP local para garantizar que solo corra una instancia a la vez.
# Si el puerto ya está tomado → otra instancia está entrenando → salimos.
# El OS libera el puerto automáticamente cuando el proceso termina (normal o crash).
class SingleInstanceLock:
    """
    Previene ejecuciones simultáneas del script de entrenamiento TIA-LIF.
    Usa un socket TCP en localhost como mutex del sistema operativo.
    No modifica ninguna base matemática del modelo.
    """
    _PORT = 47321   # puerto arbitrario solo para este script

    def __init__(self):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 0)
        try:
            self._sock.bind(("127.0.0.1", self._PORT))
            # bind exitoso: somos la única instancia
        except OSError:
            print(
                f"\n[TIA-LIF] ¡INSTANCIA DUPLICADA DETECTADA!\n"
                f"  Ya hay un entrenamiento corriendo (puerto {self._PORT} ocupado).\n"
                f"  Detené el proceso anterior antes de lanzar uno nuevo.\n"
                f"  Saliendo para evitar corrupción del modelo.\n"
            )
            sys.exit(1)

    def release(self):
        """Libera el lock manualmente (normalmente el OS lo hace al salir)."""
        try:
            self._sock.close()
        except Exception:
            pass
# ──────────────────────────────────────────────────────────────────────────────


class SurrogateHeaviside(torch.autograd.Function):
    """
    TS-14/TS-15/TS-16
    Forward: Heaviside exacta.
    Backward: alpha / (beta + |x|^2).
    """

    @staticmethod
    def forward(ctx, x, alpha, beta):
        ctx.save_for_backward(x, alpha, beta)
        return (x >= 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        x, alpha, beta = ctx.saved_tensors
        grad = alpha / (beta + x.pow(2))
        return grad_output * grad, None, None


def spike_fn(x, alpha=1.0, beta=1.0):
    a = torch.tensor(alpha, device=x.device, dtype=x.dtype)
    b = torch.tensor(beta, device=x.device, dtype=x.dtype)
    return SurrogateHeaviside.apply(x, a, b)


class MaxWithLSEGrad(torch.autograd.Function):
    """
    TS-44 oficial:
    Forward: max exacto.
    Backward: softmax(x / T_temp), T_temp=0.1.
    """

    @staticmethod
    def forward(ctx, x, temp):
        ctx.save_for_backward(x, temp)
        return torch.max(x, dim=-1, keepdim=True).values

    @staticmethod
    def backward(ctx, grad_output):
        x, temp = ctx.saved_tensors
        probs = torch.softmax(x / temp, dim=-1)
        return grad_output * probs, None


def max_with_lse_grad(x: torch.Tensor, temp: float = 0.1) -> torch.Tensor:
    t = torch.tensor(temp, device=x.device, dtype=x.dtype)
    return MaxWithLSEGrad.apply(x, t)


def linear_over_time(layer: nn.Linear, x_seq: torch.Tensor) -> torch.Tensor:
    # x_seq: [B, T, D_in, Ts] -> [B, T, D_out, Ts]
    # RENDIMIENTO: una sola llamada al kernel lineal en lugar de Ts llamadas separadas.
    # Matematicamente identico: la misma transformacion W·x+b aplicada a cada micro-timestep.
    B, T, D_in, Ts = x_seq.shape
    # Fusionar B, T, Ts en batch dim → un solo matmul → separar dimensiones
    x_flat = x_seq.permute(0, 1, 3, 2).reshape(B * T * Ts, D_in).contiguous()   # [B*T*Ts, D_in]
    out_flat = layer(x_flat)                                                      # [B*T*Ts, D_out]
    D_out = out_flat.shape[-1]
    return out_flat.reshape(B, T, Ts, D_out).permute(0, 1, 3, 2).contiguous()  # [B, T, D_out, Ts]


SHIFT_FUTURE = False   # --shift-future (TIA-LIF Run64). Con --horizon 2 el canal t+1 es 'hoy', no fuga.


def apply_temporal_shift_snn(s0_att: torch.Tensor, alpha: float = 0.3, Ck: int = 8) -> torch.Tensor:
    """Run61 [TS-SNN]: Temporal Shift Module adaptado de SNN_PREDICTOR a TIA-LIF.
    Aplica desplazamiento temporal diferenciable sobre el tensor de spikes antes de la atención.
    s0_att: [B, T, d_model, Ts]
    - Grupo 1 (canales 0..Cfold-1):        ven t+1  (información futura)
    - Grupo 2 (canales Cfold..4*Cfold-1):  ven t-1  (información pasada)
    - Grupo 3 (canales 4*Cfold..end):      ven t    (presente, sin cambio)
    Residual: Z' = alpha * Z + (1-alpha) * s0_att  [alpha=0.3 según SNN_PREDICTOR]
    Diferenciable: solo operaciones de indexing y aritmética → gradiente fluye limpio.
    Efecto esperado: canales Q_d y Q_s reciben mezclas temporales distintas → q_sd ≠ q_ss natural.
    """
    B, T, D, Ts_steps = s0_att.shape
    Cfold = max(1, D // Ck)      # 128//8 = 16 canales por grupo base
    g1 = 1                        # 1 grupo futuro  → canales 0..15
    g2 = Ck // 2                  # 4 grupos pasado → canales 16..63; presente: 64..127

    Z = torch.zeros_like(s0_att)

    # Grupo 1: futuro — canal[i] en t recibe s0[t+1]
    end_fwd = g1 * Cfold
    if T > 1 and end_fwd > 0:
        Z[:, :-1, :end_fwd, :] = s0_att[:, 1:, :end_fwd, :]
        Z[:, -1,  :end_fwd, :] = s0_att[:, -1, :end_fwd, :]  # borde: repite último

    # Grupo 2: pasado — canal[i] en t recibe s0[t-1]
    s_bwd = g1 * Cfold
    e_bwd = min(g2 * Cfold, D)
    if T > 1 and e_bwd > s_bwd:
        Z[:, 1:, s_bwd:e_bwd, :] = s0_att[:, :-1, s_bwd:e_bwd, :]
        Z[:, 0,  s_bwd:e_bwd, :] = s0_att[:, 0,   s_bwd:e_bwd, :]  # borde: repite primero

    # Grupo 3: presente — sin shift
    if g2 * Cfold < D:
        Z[:, :, g2 * Cfold:, :] = s0_att[:, :, g2 * Cfold:, :]

    # Residual: Z' = α·Z + (1-α)·X  (α=0.3: 70% info original, 30% desplazada)
    return alpha * Z + (1.0 - alpha) * s0_att


def prefix_metrics(prefix: str, metrics: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {f"{prefix}{k}": v for k, v in metrics.items()}


def average_metric_dicts(metric_dicts: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    if not metric_dicts:
        return {}
    agg: Dict[str, torch.Tensor] = {}
    for md in metric_dicts:
        for k, v in md.items():
            agg[k] = agg[k] + v if k in agg else v
    n = float(len(metric_dicts))
    return {k: v / n for k, v in agg.items()}


class DeltaSigmaEncoder(nn.Module):
    """
    Codificador oficial cerrado (seccion 1):
    Entrada X: [B, T, C]
    Salida S: [B, Ts, T, 2C]
    theta=1, acumuladores sigma-delta por polaridad.
    """

    def __init__(self, ts_steps: int = 6, g: float = 1.0, theta: float = 1.0):
        super().__init__()
        self.ts_steps = ts_steps
        self.g = g
        self.theta = theta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Delta para t>=1; t=0 queda 0
        delta = torch.zeros_like(x)
        delta[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]

        dx_pos = torch.clamp(delta, min=0.0)
        dx_neg = torch.clamp(-delta, min=0.0)

        a_pos = torch.zeros_like(dx_pos)
        a_neg = torch.zeros_like(dx_neg)

        B, T, C = x.shape
        # Acumular pasos en lista y apilar al final (compatible con DirectML)
        steps = []
        for tau in range(self.ts_steps):
            # a^+[tau] = a^+[tau-1] + g * DeltaX+
            a_pos = a_pos + self.g * dx_pos
            s_pos = spike_fn(a_pos - self.theta)
            # reset sigma-delta
            a_pos = a_pos - self.theta * s_pos

            # a^-[tau] = a^-[tau-1] + g * DeltaX-
            a_neg = a_neg + self.g * dx_neg
            s_neg = spike_fn(a_neg - self.theta)
            a_neg = a_neg - self.theta * s_neg

            # empaquetado [+, -] por canal
            steps.append(torch.cat([s_pos, s_neg], dim=-1))  # [B, T, 2C]

        # [B, Ts, T, 2C]
        return torch.stack(steps, dim=1)


class ContinuousEncoder(nn.Module):
    """
    Run32 [H3-Fix]: Encoder continuo que reemplaza DeltaSigmaEncoder.
    Diagnóstico H3: DeltaSigmaEncoder computa delta[t]=x[t]-x[t-1] + binarización,
    destruyendo niveles absolutos y precisión continua.
    Este encoder preserva AMBAS propiedades:
      - Sin diferencias: usa x[t] directamente (conserva ret_5d, ret_20d, etc.)
      - Sin binarización: usa sigmoid(x) en (0,1) continuo (no spikes)
    Salida: [B, Ts, T, 2C] — misma forma que DeltaSigmaEncoder (compatible con in_proj).
    Descomposición: x_pos=sigmoid(x), x_neg=sigmoid(-x) → siempre en (0,1), suma=1.
    El resto del pipeline (in_proj, ts_embed, attn, ffn) queda IDÉNTICO.
    """

    def __init__(self, ts_steps: int = 6):
        super().__init__()
        self.ts_steps = ts_steps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C] — features normalizados, valores en R
        x_pos = torch.sigmoid(x)        # [B, T, C] en (0,1) — componente positiva
        x_neg = torch.sigmoid(-x)       # [B, T, C] en (0,1) — componente negativa
        x_2c = torch.cat([x_pos, x_neg], dim=-1)  # [B, T, 2C]
        # Expandir a [B, Ts, T, 2C]: misma representación en cada paso Ts.
        # TSLIF generará dinámica interna (decay, threshold) desde estos valores continuos.
        B, T, C2 = x_2c.shape
        return x_2c.unsqueeze(1).expand(B, self.ts_steps, T, C2).contiguous()


class TSLIF(nn.Module):
    """
    TS-1..TS-5 exacto con orden causal oficial.
    """

    def __init__(self, ts_steps: int = 6, alpha1_init: float = 0.95, alpha2_init: float = 0.05, vth_init: float = 0.0):
        super().__init__()
        self.ts_steps = ts_steps

        self.p_alpha1 = nn.Parameter(torch.tensor(math.log(alpha1_init / (1 - alpha1_init)), dtype=torch.float32))
        self.p_alpha2 = nn.Parameter(torch.tensor(math.log(alpha2_init / (1 - alpha2_init)), dtype=torch.float32))
        # β₁=0 FIJO: solucion analitica exacta (SNN_PREDICTOR V1 OK).
        # H_d(z)|z=1 = 1 → β₁=0 (no retroalimentacion soma→dendrita).
        # Con β₁=0: Schur = α₁+α₂ < 1+α₁α₂ siempre satisfecha (margen ≥0.04).
        # requires_grad=False: el optimizador y enforce_schur_projection lo ignoran.
        self.beta1 = nn.Parameter(torch.tensor(0.0), requires_grad=False)
        # Run23-Palanca1: beta2=-0.2 (era -0.5). Menos inhibicion soma→dendrita.
        # Diagnostico Run22: tau_d=-0.20 en ep35 con q_sd_rate=4.5% (muy bajo).
        # Con beta2=-0.5, el soma suprime fuertemente la dendrita → vd acumula menos
        # → sd_rate bajo → sim_d no crece → tau_d nunca positivo.
        # Con beta2=-0.2: menos supresion → dendrita mas libre de acumular carga
        # → q_sd_rate deberia subir de 4.5% a 10-15% → sim_d crece → tau_d positivo.
        # TS-3: vs = alpha2*vs_prev + beta2*vd + (1-alpha2)*c — beta2 acopla dendrita->soma.
        self.beta2 = nn.Parameter(torch.tensor(-0.2))
        self.p_gamma1 = nn.Parameter(torch.tensor(-1.5))
        self.p_gamma2 = nn.Parameter(torch.tensor(-1.5))
        # Run23-Palanca2: vth separado para dendrita (p_vth_d) y soma (p_vth).
        # Run22: ts_q usaba el MISMO vth para ambos compartimentos. Con vth=0.475:
        # dendrita necesita 8+ micro-pasos para alcanzar threshold → q_sd_rate=4.5%.
        # Solucion: p_vth_d independiente → umbral dentritico puede aprenderse mas bajo.
        # Para Q: p_vth_d se inicializa en -2.0 → vth_d=softplus(-2.0)+1e-3≈0.128 → mas facilidad.
        # p_vth sigue siendo el umbral SOMA (unchanged en semantica).
        self.p_vth = nn.Parameter(torch.tensor(float(vth_init)))    # soma threshold
        self.p_vth_d = nn.Parameter(torch.tensor(float(vth_init)))  # dendrite threshold (Run23 separado)
        self.p_kappa = nn.Parameter(torch.tensor(0.0))

    def params(self) -> Tuple[torch.Tensor, ...]:
        alpha1 = torch.sigmoid(self.p_alpha1)
        alpha2 = torch.sigmoid(self.p_alpha2)
        gamma1 = F.softplus(self.p_gamma1)
        gamma2 = F.softplus(self.p_gamma2)
        vth_s = F.softplus(self.p_vth) + 1e-3    # soma threshold
        vth_d = F.softplus(self.p_vth_d) + 1e-3  # dendrite threshold (Run23)
        kappa = torch.sigmoid(self.p_kappa)
        # beta2 clamp [-2.0, 0.5]: con beta1=0 la condicion Schur no acota beta2;
        # sin clamp beta2 puede derivar a -10 (soma muerta) o +5 (soma explota).
        # Rango [-2.0, 0.5]: permite acoplamiento inhibitorio fuerte (SNN_PREDICTOR
        # usa -0.9) sin bloqueo total. Tecnica de SNNTorch: clip en cada forward.
        beta2_clamped = self.beta2.clamp(-2.0, 0.5)
        # Retorna 9 valores: alpha1, alpha2, beta1, beta2, gamma1, gamma2, vth_s, kappa, vth_d
        return alpha1, alpha2, self.beta1, beta2_clamped, gamma1, gamma2, vth_s, kappa, vth_d

    def schur_violation(self, margin: float = 0.1) -> torch.Tensor:
        alpha1, alpha2, beta1, beta2, _, _, _, _, _ = self.params()
        s_l = alpha1 + alpha2 + beta1 * beta2
        p_l = alpha1 * alpha2
        return torch.relu(s_l - (1.0 + p_l) + margin)

    def forward(self, c_seq: torch.Tensor) -> Dict[str, torch.Tensor]:
        # c_seq: [B, T, D, Ts]
        bsz, seq_len, dim, ts_steps = c_seq.shape
        if ts_steps != self.ts_steps:
            raise ValueError(f"TS mismatch: expected {self.ts_steps}, got {ts_steps}")

        # Run23: params() retorna 9 valores con vth_s (soma) y vth_d (dendrita) separados
        alpha1, alpha2, beta1, beta2, gamma1, gamma2, vth_s, kappa, vth_d = self.params()

        vd_prev = torch.zeros((bsz, seq_len, dim), device=c_seq.device, dtype=c_seq.dtype)
        vs_prev = torch.zeros((bsz, seq_len, dim), device=c_seq.device, dtype=c_seq.dtype)
        sd_prev = torch.zeros((bsz, seq_len, dim), device=c_seq.device, dtype=c_seq.dtype)
        ss_prev = torch.zeros((bsz, seq_len, dim), device=c_seq.device, dtype=c_seq.dtype)

        # Acumular en listas (compatible con DirectML — evita in-place indexed assignment)
        vd_list, vs_list, sd_list, ss_list, smix_list = [], [], [], [], []

        for tau in range(self.ts_steps):
            c_t = c_seq[:, :, :, tau]

            # TS-1: dendrita usa vth_d (threshold independiente, Run23)
            vd_t = alpha1 * vd_prev + beta1 * vs_prev + (1.0 - alpha1) * c_t - gamma1 * vth_d * sd_prev
            # TS-2
            sd_t = spike_fn(vd_t - vth_d)
            # TS-3: soma usa vth_s (threshold independiente, Run23)
            vs_t = alpha2 * vs_prev + beta2 * vd_t + (1.0 - alpha2) * c_t - gamma2 * vth_s * ss_prev
            # TS-4
            ss_t = spike_fn(vs_t - vth_s)
            # TS-5
            smix_t = kappa * sd_t + (1.0 - kappa) * ss_t

            vd_list.append(vd_t)
            vs_list.append(vs_t)
            sd_list.append(sd_t)
            ss_list.append(ss_t)
            smix_list.append(smix_t)

            vd_prev, vs_prev = vd_t, vs_t
            sd_prev, ss_prev = sd_t, ss_t

        vd_out   = torch.stack(vd_list,   dim=-1)  # [bsz, seq_len, dim, ts_steps]
        vs_out   = torch.stack(vs_list,   dim=-1)
        sd_out   = torch.stack(sd_list,   dim=-1)
        ss_out   = torch.stack(ss_list,   dim=-1)
        smix_out = torch.stack(smix_list, dim=-1)

        return {
            "vd": vd_out,
            "vs": vs_out,
            "sd": sd_out,
            "ss": ss_out,
            "smix": smix_out,
            "current_abs": c_seq.abs(),
            "trace": {
                "ts_sd_rate":         sd_out.mean(),
                "ts_ss_rate":         ss_out.mean(),
                "ts_smix_mean":       smix_out.mean(),
                "ts_sd_min":          sd_out.min(),
                "ts_sd_max":          sd_out.max(),
                "ts_ss_min":          ss_out.min(),
                "ts_ss_max":          ss_out.max(),
                "ts_smix_min":        smix_out.min(),
                "ts_smix_max":        smix_out.max(),
                "ts_vd_mean":         vd_out.mean(),
                "ts_vs_mean":         vs_out.mean(),
                "ts_current_abs_mean": c_seq.abs().mean(),
            },
        }


class TIAAttentionHead(nn.Module):
    def __init__(self, in_dim: int, d_k: int, d_v: int, ts_steps: int, att_steps: int, c_max: float = 10.0, seq_len: int = 64):
        super().__init__()
        self.ts_steps = ts_steps
        self.att_steps = att_steps
        self.c_max = c_max
        # ud_max: cap para tau_d (no para ud). Actua sobre el UMBRAL adaptivo,
        # no sobre el potencial. Previene sobre-concentracion (a_step < 2%)
        # sin bloquear gradientes hacia W_q/W_k (path ud->score->W_q no pasa por tau_d).
        # Zona optima observada en Run2: tau_d 0.5-1.26 → a_step 5-9%.
        self.ud_max = 1.5
        self.t_temp = 0.1  # oficial
        # rpb_range dinamico: cubre todas las distancias relativas posibles para seq_len
        self.rpb_range = seq_len
        self.rpb = nn.Parameter(torch.zeros(2 * self.rpb_range + 1))

        self.w_q = nn.Linear(in_dim, d_k)
        self.w_k = nn.Linear(in_dim, d_k)
        self.w_v = nn.Linear(in_dim, d_v)

        self.ts_q = TSLIF(ts_steps=ts_steps)
        self.ts_k = TSLIF(ts_steps=ts_steps)
        self.ts_v = TSLIF(ts_steps=ts_steps)
        self._init_attention_non_degenerate()

        # TS-35
        self.p_omega = nn.Parameter(torch.tensor(0.0))

        # TS-38..TS-48 (atencion dual)
        # Run27: p_alpha1_att 2.0->0.0 (alpha1_att: 0.880->0.500).
        # Condicion de selectividad WTA (derivada Run27):
        #   banda = delta_c / (1-alpha1_att) < f * std(sim_norm)
        #   Con alpha1=0.880: banda=0.083=2.0*sigma -> top 43% dispara (NO selectivo)
        #   Con alpha1=0.500: banda=0.020=0.5*sigma -> top  5% dispara (selectivo!)
        # Clamp p_alpha1_att<=0.0 en att_params() para evitar drift durante training.
        self.p_alpha1_att = nn.Parameter(torch.tensor(0.0))
        self.p_alpha2_att = nn.Parameter(torch.tensor(-2.0))
        self.beta1_att = nn.Parameter(torch.tensor(0.0))
        self.beta2_att = nn.Parameter(torch.tensor(0.0))
        self.p_gamma1_att = nn.Parameter(torch.tensor(-1.5))
        self.p_gamma2_att = nn.Parameter(torch.tensor(-1.5))
        self.p_vth_att = nn.Parameter(torch.tensor(0.0))
        self.p_kappa_att = nn.Parameter(torch.tensor(0.0))
        # delta_d/delta_s: gap del umbral WTA (TS-42/TS-43): tau = max(U) - delta.
        # Con score_norm tipico en [0.01, 0.15] y delta=0.3, tau = max-0.3 era
        # siempre negativo -> TODOS los pares de posicion disparaban -> atencion
        # uniforme (a_norm=1/T fijo). Run16: delta=0.20 -> WTA necesita que el par
        # ganador tenga score 4x mayor que el tipico (0.05 era demasiado pequenio:
        # spread ud << 0.05 -> todos disparaban igual -> a_norm=1/64 permanente).
        # delta_d y delta_s son parametros APRENDIBLES (TS-42/43 no cambian).
        # Run21: delta 0.20 → 0.010. Causa raiz WTA stuck: sim_norm≈0.02 y delta=0.20
        # → ud_ss = sim_norm/(1-α₁) = 0.02/0.120 = 0.167
        # → tau = max(ud)-delta = 0.167-0.20 = -0.033 NEGATIVO → todos los pares disparan.
        # Con delta=0.010: tau=0.167-0.010=0.157 → solo posiciones con ud>0.157 disparan
        # → atención selectiva. Rango sim_norm ~ [0, 0.078] (Poisson(2)/64).
        # Run25: delta CLAMPED a max=0.05 en forward (no aqui). Causa raiz Run24:
        # delta aprendio delta≈0.19 durante entrenamiento → tau_d=max(ud)-0.19≈-0.13
        # permanente aunque max(ud)≈0.06. Con clamp: delta ≤ 0.05 ≤ sim_norm_max.
        self.delta_d = nn.Parameter(torch.tensor(0.010))
        self.delta_s = nn.Parameter(torch.tensor(0.010))

        # TS-56 output mixing + TS-57..TS-61
        self.p_kappa_out = nn.Parameter(torch.tensor(0.0))
        self.ts_out = TSLIF(ts_steps=ts_steps, vth_init=-2.0)  # igual que ts_q/k/v

    def _init_attention_non_degenerate(self) -> None:
        """
        Keep formulas unchanged, but avoid dead Q/K spike paths at startup.
        """
        with torch.no_grad():
            # W_Q / W_K: init ortogonal con gain=1.5.
            # Ortogonal garantiza que cada fila de W_Q extrae una dimension
            # distinta del espacio de entrada -> spikes Q/K diversos por
            # posicion -> sim_d/sim_s no uniformes -> atencion no congelada.
            # Gain=1.5 amplifica ligeramente la magnitud para que las corrientes
            # c_q = W_q * s0 sean suficientemente grandes con s0 in [0,1].
            # Las ecuaciones TS-33..TS-36 no cambian; solo cambia el punto de
            # partida de W_Q y W_K antes de que el optimizador los actualice.
            nn.init.orthogonal_(self.w_q.weight, gain=1.5)
            nn.init.orthogonal_(self.w_k.weight, gain=1.5)
            # Run22: bias=0 para Q y K → spikes content-driven y position-specific.
            # Problema raiz Run21: w_k.bias=0.05 > threshold_K=0.026 (=vth_K×(1-α₁))
            # → K fires from bias alone (position-invariant) → sim_s[i,j]=constante ∀j
            # → row_dev=0 → WTA: todos los j iguales → todos disparan → a_norm=1/T.
            # Con bias=0: Q_cur = W_q×smix, K_cur = W_k×smix (content-driven)
            # → smix varia por posicion (PE+encoder) → Q/K position-specific ✓
            nn.init.zeros_(self.w_q.bias)
            nn.init.zeros_(self.w_k.bias)
            # Umbrales Q/K ajustados para sparsidad selectiva (q_ss_rate ~5-8%).
            # Diagnostico Run17 (16 epocas): Q ss_rate=17% → sim_s UNIFORME → WTA stuck.
            # Run18 insight: con Q firing 17%, cualquier par (q,k) tiene coincidencia
            #   esperada uniforme: E[sim_s]=ss_q*ss_k*d_k*Ts = constante → WTA stuck.
            # Solucion: reducir Q threshold → Q dispara solo cuando el input ES MUY FUERTE.
            #   Con 5-8% Q rate: solo los canales MAS ACTIVADOS disparan → fingerprint
            #   especifico por posicion → sim_s varia por par → WTA puede ser selectivo.
            # p_vth=-0.5 → vth=softplus(-0.5)+1e-3≈0.475 → target Q ss_rate ~7%
            # (calibrado: 17% a vth=0.313, con sigma~0.328: P(Z>0.475/0.328)~7.4%)
            # K mantiene p_vth=-1.3 para heterogeneidad Q≠K (SNN_PREDICTOR insight).
            # V mantiene vth bajo (0.128): necesita alta tasa de paso de valores.
            self.ts_q.p_vth.copy_(torch.tensor(-0.5))    # vth_s≈0.475 → q_ss_target ~10-20% (soma)
            self.ts_k.p_vth.copy_(torch.tensor(-1.3))    # vth_s≈0.220 → heterogeneidad Q/K (soma)
            self.ts_v.p_vth.copy_(torch.tensor(-2.0))    # vth_s≈0.128 → V alta tasa (soma)
            # Run23-Palanca2: p_vth_d independiente para dendrita de Q y K.
            # q_sd_rate=4.5% en Run22 con vth_d=0.475 (mismo que soma). Con alpha1=0.95
            # y Ts=8, la dendrita necesita 8+ pasos para alcanzar 0.475 → pocas fires.
            # p_vth_d=-2.0 → vth_d=softplus(-2.0)+1e-3≈0.128: umbral dentritico 3.7x mas bajo.
            # Con vth_d=0.128: con c_q≈0.5 y alpha1=0.95 → vd alcanza 0.128 en ~3 pasos.
            # Target q_sd_rate: 15-25% (vs 4.5% en Run22). Mas sim_d → tau_d positivo.
            self.ts_q.p_vth_d.copy_(torch.tensor(-2.0))  # vth_d≈0.128 → q_sd_rate target ~15-25%
            self.ts_k.p_vth_d.copy_(torch.tensor(-2.0))  # vth_d≈0.128 → k_sd_rate target ~25-35%
            # ts_v.p_vth_d: V no usa dendrita en sim (solo sim_s/sim_d de Q y K). Deja default.

    def att_params(self):
        # Run27: clamp p_alpha1_att<=0.0 -> alpha1_att<=0.500 -> (1-alpha1)>=0.500
        # Garantiza banda_WTA = delta_c/(1-alpha1) <= 0.020 (top-5% selectividad).
        alpha1 = torch.sigmoid(self.p_alpha1_att.clamp(max=0.0))
        alpha2 = torch.sigmoid(self.p_alpha2_att)
        gamma1 = F.softplus(self.p_gamma1_att)
        gamma2 = F.softplus(self.p_gamma2_att)
        vth = F.softplus(self.p_vth_att) + 1e-3
        kappa = torch.sigmoid(self.p_kappa_att)
        return alpha1, alpha2, self.beta1_att, self.beta2_att, gamma1, gamma2, vth, kappa

    def schur_violation(self, margin: float = 0.1) -> torch.Tensor:
        alpha1, alpha2, beta1, beta2, _, _, _, _ = self.att_params()
        s_l = alpha1 + alpha2 + beta1 * beta2
        p_l = alpha1 * alpha2
        return torch.relu(s_l - (1.0 + p_l) + margin)

    def forward(self, s_seq: torch.Tensor, causal_valid: torch.Tensor, schur_margin: float = 0.1) -> Dict[str, torch.Tensor]:
        # s_seq: [B, T, in_dim, Ts]
        c_q = linear_over_time(self.w_q, s_seq)
        c_k = linear_over_time(self.w_k, s_seq)
        c_v = linear_over_time(self.w_v, s_seq)

        q = self.ts_q(c_q)
        k = self.ts_k(c_k)
        v = self.ts_v(c_v)

        # TS-33/TS-34
        sim_d = torch.einsum("bikt,bjkt->bij", q["sd"], k["sd"])
        sim_s = torch.einsum("bikt,bjkt->bij", q["ss"], k["ss"])
        omega = torch.sigmoid(self.p_omega)
        sim = omega * sim_d + (1.0 - omega) * sim_s
        d_k = q["sd"].shape[2]
        t_s = q["sd"].shape[3]
        sim_norm = sim / (d_k * t_s)

        # Relative positional bias por head: B_h(i,j)
        t_len = sim_norm.shape[-1]
        idx = torch.arange(t_len, device=sim_norm.device)
        rel = idx[:, None] - idx[None, :]
        rel = rel.clamp(-self.rpb_range, self.rpb_range) + self.rpb_range
        bias = self.rpb[rel]
        bias = bias.unsqueeze(0).expand(sim_norm.size(0), -1, -1)

        # Causal mask exacta por score aditivo
        neg_inf = torch.full_like(sim_norm, -1e9)
        mask = torch.where(causal_valid > 0, torch.zeros_like(sim_norm), neg_inf)
        score = sim_norm + bias + mask

        alpha1, alpha2, beta1, beta2, gamma1, gamma2, vth, kappa_att = self.att_params()

        ud_prev = torch.zeros_like(sim_norm)
        us_prev = torch.zeros_like(sim_norm)
        sd_prev = torch.zeros_like(sim_norm)
        ss_prev = torch.zeros_like(sim_norm)
        a_accum = torch.zeros_like(sim_norm)
        # Acumular en listas (compatible con DirectML — evita in-place indexed assignment)
        tau_d_list, tau_s_list, a_step_list = [], [], []

        for step in range(self.att_steps):
            # TS-38
            ud = alpha1 * ud_prev + beta1 * us_prev + (1.0 - alpha1) * score - gamma1 * vth * sd_prev
            # Run25: delta clamped max=0.05 → tau_d=-0.065 (mejoró vs Run24=-0.126).
            # Run26: reducir max=0.05→0.010. Causa: sim_norm≈0.057, max(U_d)≈0.012-0.015.
            # Con max=0.05: delta>>max(U_d) → tau_d siempre negativo → WTA cicla (a_norm=1/T).
            # Con max=0.010: delta≈max(U_d) → tau_d≈+0.002 (positivo) → WTA concentra.
            dd_c = self.delta_d.clamp(min=1e-4, max=0.010)
            ds_c = self.delta_s.clamp(min=1e-4, max=0.010)
            tau_d = max_with_lse_grad(ud, temp=self.t_temp) - dd_c  # TS-42 + TS-44
            # Clamp tau_d (no ud): previene sobre-concentracion (a_step < 2%)
            # sin bloquear gradientes a W_q/W_k. El path ud→score→W_q no pasa por tau_d,
            # solo la parte delta_d→tau_d se bloquea cuando tau_d=ud_max. Correcto.
            tau_d = tau_d.clamp(max=self.ud_max)
            sd = spike_fn(ud - tau_d) * causal_valid  # TS-39

            # TS-40
            us = alpha2 * us_prev + beta2 * ud + (1.0 - alpha2) * score - gamma2 * vth * ss_prev
            tau_s = max_with_lse_grad(us, temp=self.t_temp) - ds_c  # TS-43 + TS-44
            tau_s = tau_s.clamp(max=self.ud_max)  # consistent con tau_d
            ss = spike_fn(us - tau_s) * causal_valid  # TS-41

            a_t = kappa_att * sd + (1.0 - kappa_att) * ss  # TS-46
            tau_d_list.append(tau_d)
            tau_s_list.append(tau_s)
            a_step_list.append(a_t)

            # TS-47/TS-48
            ud = ud - gamma1 * vth * sd
            us = us - gamma2 * vth * ss

            a_accum = a_accum + a_t  # TS-49

            ud_prev, us_prev = ud, us
            sd_prev, ss_prev = sd, ss

        a_accum = a_accum * causal_valid
        denom = torch.sum(a_accum, dim=-1, keepdim=True).clamp(min=1e-8)
        a_norm_raw = a_accum / denom  # TS-50
        clipped_frac = (a_norm_raw > self.c_max).float().mean()
        a_norm = a_norm_raw
        a_norm = torch.clamp(a_norm, 0.0, self.c_max)  # TS-51
        future_mask = 1.0 - causal_valid
        future_nonzero_rate = (a_norm * future_mask > 0).float().mean()
        active_rows = (torch.sum(a_accum, dim=-1) > 0).float()
        row_sum = torch.sum(a_norm, dim=-1)
        row_dev = torch.abs(row_sum - 1.0) * active_rows
        active_count = active_rows.sum().clamp(min=1.0)
        ts50_row_dev_mean = row_dev.sum() / active_count
        ts50_row_dev_max = row_dev.max()

        # TS-54/TS-55
        od = torch.einsum("bij,bjkt->bikt", a_norm, v["sd"])
        os = torch.einsum("bij,bjkt->bikt", a_norm, v["ss"])
        kappa_out = torch.sigmoid(self.p_kappa_out)
        c_out = kappa_out * od + (1.0 - kappa_out) * os  # TS-56

        # TS-57..TS-61
        out = self.ts_out(c_out)

        trace = {}
        trace.update(prefix_metrics("q_", q["trace"]))
        trace.update(prefix_metrics("k_", k["trace"]))
        trace.update(prefix_metrics("v_", v["trace"]))
        trace.update(prefix_metrics("out_", out["trace"]))
        trace.update(
            {
                "ts33_sim_d_mean": sim_d.mean(),
                "ts34_sim_s_mean": sim_s.mean(),
                "ts35_sim_mix_mean": sim.mean(),
                "ts36_sim_norm_mean": sim_norm.mean(),
                "score_mean": score.mean(),
                "bias_mean": bias.mean(),
                "ts42_tau_d_mean": torch.stack(tau_d_list).mean(),
                "ts43_tau_s_mean": torch.stack(tau_s_list).mean(),
                "ts46_a_step_mean": torch.stack(a_step_list).mean(),
                "ts49_a_accum_mean": a_accum.mean(),
                "ts50_a_norm_mean": a_norm.mean(),
                # Run27: a_norm_max_mean = media del maximo por fila (metrica REAL de selectividad WTA).
                # WTA uniforme: a_norm_max_mean = 1/T = 0.015625 (igual que a_norm_mean).
                # WTA selectivo (top-3 ganan): a_norm_max_mean >> 1/T, aprox 1/3 = 0.333.
                # Esta es la metrica correcta; a_norm_mean = 1/T es trivialmente cierto siempre.
                "ts50_a_norm_max_mean": a_norm.max(dim=-1).values.mean(),
                "ts50_row_dev_mean": ts50_row_dev_mean,
                "ts50_row_dev_max": ts50_row_dev_max,
                "ts51_clip_frac": clipped_frac,
                "future_nonzero_rate": future_nonzero_rate,
                "score_finite_rate": torch.isfinite(score).float().mean(),
                "a_norm_finite_rate": torch.isfinite(a_norm).float().mean(),
            }
        )

        return {
            "head_seq": out["smix"],
            "currents": [q["current_abs"], k["current_abs"], v["current_abs"], c_out.abs()],
            "schur": [
                self.ts_q.schur_violation(margin=schur_margin),
                self.ts_k.schur_violation(margin=schur_margin),
                self.ts_v.schur_violation(margin=schur_margin),
                self.ts_out.schur_violation(margin=schur_margin),
                self.schur_violation(margin=schur_margin),
            ],
            "trace": trace,
        }


class MultiHeadTIAAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ts_steps: int, att_steps: int, c_max: float = 10.0, seq_len: int = 64):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.d_v = d_model // n_heads

        self.heads = nn.ModuleList(
            [TIAAttentionHead(d_model, self.d_k, self.d_v, ts_steps, att_steps, c_max=c_max, seq_len=seq_len) for _ in range(n_heads)]
        )
        self.w_o = nn.Linear(d_model, d_model)
        self.ts_o = TSLIF(ts_steps=ts_steps, vth_init=-2.0)  # igual que ts_q/k/v

    def forward(self, s_seq: torch.Tensor, schur_margin: float = 0.1) -> Dict[str, torch.Tensor]:
        # s_seq: [B, T, D, Ts]
        # Paralelizacion de heads: todos los H heads se procesan en una sola
        # pasada tensorial. Matematicamente identico al loop secuencial anterior:
        # las ecuaciones TS-1..TS-67 se aplican independientemente por head,
        # equivalente a H llamadas separadas — solo cambia el layout de memoria.
        B, T, D, Ts = s_seq.shape
        H  = self.n_heads
        dk = self.d_k

        # ── Mascara causal [1, 1, T, T] — broadcast sobre B y H ──────────────
        causal_valid = torch.tril(
            torch.ones(T, T, device=s_seq.device, dtype=s_seq.dtype)
        ).unsqueeze(0).unsqueeze(0)                                     # [1, 1, T, T]

        # ── Schur violations (solo params, sin forward) ───────────────────────
        schur = [self.ts_o.schur_violation(margin=schur_margin)]
        for head in self.heads:
            schur.extend([
                head.ts_q.schur_violation(margin=schur_margin),
                head.ts_k.schur_violation(margin=schur_margin),
                head.ts_v.schur_violation(margin=schur_margin),
                head.ts_out.schur_violation(margin=schur_margin),
                head.schur_violation(margin=schur_margin),
            ])

        # ══════════════════════════════════════════════════════════════════════
        # PASO 1: Proyecciones lineales Q/K/V para todos los heads en paralelo
        # Un solo matmul reemplaza H*3 llamadas a linear_over_time.
        # Matematica: identica — lineal sobre cada posicion temporal/ts.
        # ══════════════════════════════════════════════════════════════════════
        W_q = torch.stack([h.w_q.weight for h in self.heads])   # [H, dk, D]
        b_q = torch.stack([h.w_q.bias   for h in self.heads])   # [H, dk]
        W_k = torch.stack([h.w_k.weight for h in self.heads])
        b_k = torch.stack([h.w_k.bias   for h in self.heads])
        W_v = torch.stack([h.w_v.weight for h in self.heads])
        b_v = torch.stack([h.w_v.bias   for h in self.heads])

        # [B, T, D, Ts] → [B*T*Ts, D]  (mismo layout que linear_over_time)
        s_flat = s_seq.permute(0, 1, 3, 2).reshape(B * T * Ts, D)      # [B*T*Ts, D]

        # Un matmul para los H*dk canales: [B*T*Ts, H*dk]
        c_q_flat = s_flat @ W_q.reshape(H * dk, D).t() + b_q.reshape(H * dk)
        c_k_flat = s_flat @ W_k.reshape(H * dk, D).t() + b_k.reshape(H * dk)
        c_v_flat = s_flat @ W_v.reshape(H * dk, D).t() + b_v.reshape(H * dk)

        # [B*T*Ts, H*dk] → [B, H, T, dk, Ts]
        def _reshape_proj(x_flat: torch.Tensor) -> torch.Tensor:
            return (x_flat.reshape(B, T, Ts, H, dk)
                          .permute(0, 3, 1, 4, 2)
                          .contiguous())

        c_q = _reshape_proj(c_q_flat)   # [B, H, T, dk, Ts]
        c_k = _reshape_proj(c_k_flat)
        c_v = _reshape_proj(c_v_flat)

        # ══════════════════════════════════════════════════════════════════════
        # PASO 2: TSLIF batched para Q, K, V (TS-1..TS-5)
        # Aplica TS-1..TS-5 sobre [B, H, T, dk, Ts] con params por head [H].
        # Matematicamente identico a H modulos TSLIF independientes:
        # cada head h opera solo sobre c_all[:, h, :, :, :] con sus propios
        # alpha1[h], alpha2[h], etc. — ningun canal cruza fronteras de head.
        # ══════════════════════════════════════════════════════════════════════
        def _stack_tslif_params(modules: list) -> tuple:
            """Extrae y apila 9 params escalares de H modulos TSLIF → [H] cada uno.
            Run23: incluye vth_d (dendrite threshold) separado de vth_s (soma threshold)."""
            return (
                torch.stack([torch.sigmoid(m.p_alpha1) for m in modules]),
                torch.stack([torch.sigmoid(m.p_alpha2) for m in modules]),
                torch.stack([m.beta1  for m in modules]),
                torch.stack([m.beta2  for m in modules]),
                torch.stack([F.softplus(m.p_gamma1) for m in modules]),
                torch.stack([F.softplus(m.p_gamma2) for m in modules]),
                torch.stack([F.softplus(m.p_vth) + 1e-3 for m in modules]),    # vth_s (soma)
                torch.stack([torch.sigmoid(m.p_kappa) for m in modules]),
                torch.stack([F.softplus(m.p_vth_d) + 1e-3 for m in modules]),  # vth_d (dendrita, Run23)
            )

        def _tslif_h(
            c_all: torch.Tensor,
            a1: torch.Tensor, a2: torch.Tensor,
            b1: torch.Tensor, b2: torch.Tensor,
            g1: torch.Tensor, g2: torch.Tensor,
            vt_s: torch.Tensor, kp: torch.Tensor,
            vt_d: torch.Tensor,
        ) -> tuple:
            """
            TS-1..TS-5 sobre [B, H, T, dk, Ts] con params por head [H].
            Broadcast: [H] → [1, H, 1, 1] opera sobre [B, H, T, dk].
            Run23: vt_d (dendrita) y vt_s (soma) son thresholds independientes.
            """
            # [H] → [1, H, 1, 1]  para broadcast sobre [B, H, T, dk]
            a1_ = a1[None, :, None, None]
            a2_ = a2[None, :, None, None]
            b1_ = b1[None, :, None, None]
            b2_ = b2[None, :, None, None]
            g1_ = g1[None, :, None, None]
            g2_ = g2[None, :, None, None]
            vt_s_ = vt_s[None, :, None, None]  # soma threshold
            vt_d_ = vt_d[None, :, None, None]  # dendrite threshold (Run23)
            kp_ = kp[None, :, None, None]

            _B, _H, _T, _dk, _Ts = c_all.shape
            vd = torch.zeros(_B, _H, _T, _dk, device=c_all.device, dtype=c_all.dtype)
            vs = torch.zeros_like(vd)
            sd = torch.zeros_like(vd)
            ss = torch.zeros_like(vd)
            sd_list, ss_list, smix_list = [], [], []

            for tau in range(_Ts):
                c_t  = c_all[..., tau]                                              # [B, H, T, dk]
                vd_t = a1_ * vd + b1_ * vs + (1 - a1_) * c_t - g1_ * vt_d_ * sd  # TS-1 usa vth_d
                sd_t = spike_fn(vd_t - vt_d_)                                       # TS-2 usa vth_d
                vs_t = a2_ * vs + b2_ * vd_t + (1 - a2_) * c_t - g2_ * vt_s_ * ss # TS-3 usa vth_s
                ss_t = spike_fn(vs_t - vt_s_)                                       # TS-4 usa vth_s
                smix_t = kp_ * sd_t + (1 - kp_) * ss_t                             # TS-5
                sd_list.append(sd_t)
                ss_list.append(ss_t)
                smix_list.append(smix_t)
                vd, vs, sd, ss = vd_t, vs_t, sd_t, ss_t

            return (
                torch.stack(sd_list,   dim=-1),   # [B, H, T, dk, Ts]
                torch.stack(ss_list,   dim=-1),
                torch.stack(smix_list, dim=-1),
            )

        q_sd, q_ss, q_smix = _tslif_h(c_q, *_stack_tslif_params([h.ts_q for h in self.heads]))
        k_sd, k_ss, _      = _tslif_h(c_k, *_stack_tslif_params([h.ts_k for h in self.heads]))
        v_sd, v_ss, _      = _tslif_h(c_v, *_stack_tslif_params([h.ts_v for h in self.heads]))

        # ══════════════════════════════════════════════════════════════════════
        # PASO 3: Similitud TS-33/34/35/36 — todos los heads en un einsum
        # ══════════════════════════════════════════════════════════════════════
        sim_d = torch.einsum("bhikt,bhjkt->bhij", q_sd, k_sd)              # [B, H, T, T]
        sim_s = torch.einsum("bhikt,bhjkt->bhij", q_ss, k_ss)
        omega = torch.stack([torch.sigmoid(h.p_omega) for h in self.heads]) # [H]
        omega = omega[None, :, None, None]                                  # [1, H, 1, 1]
        sim      = omega * sim_d + (1 - omega) * sim_s                     # TS-35
        sim_norm = sim / (dk * Ts)                                          # TS-36  [B,H,T,T]

        # ══════════════════════════════════════════════════════════════════════
        # PASO 4: RPB por head — [1, H, T, T]
        # ══════════════════════════════════════════════════════════════════════
        rpb_range = self.heads[0].rpb_range
        idx  = torch.arange(T, device=s_seq.device)
        rel  = (idx[:, None] - idx[None, :]).clamp(-rpb_range, rpb_range) + rpb_range
        rpb_all = torch.stack([h.rpb for h in self.heads])                 # [H, 2*rpb_range+1]
        bias = rpb_all[:, rel].unsqueeze(0)                                # [1, H, T, T]

        # ══════════════════════════════════════════════════════════════════════
        # PASO 5: Mascara causal + score [B, H, T, T]
        # ══════════════════════════════════════════════════════════════════════
        neg_inf = torch.full_like(sim_norm, -1e9)
        mask    = torch.where(causal_valid > 0, torch.zeros_like(sim_norm), neg_inf)
        score   = sim_norm + bias + mask                                    # [B, H, T, T]

        # ══════════════════════════════════════════════════════════════════════
        # PASO 6: WTA dual-compartment TS-38..TS-49
        # Loop solo sobre att_steps (inevitable — recurrencia de estado).
        # Tensores [B, H, T, T]: todas las H atenciones en paralelo.
        # Cada head usa sus propios params via broadcast [1, H, 1, 1].
        # ══════════════════════════════════════════════════════════════════════
        att_steps = self.heads[0].att_steps
        ud_max    = self.heads[0].ud_max
        t_temp    = self.heads[0].t_temp
        c_max_val = self.heads[0].c_max

        a1a = torch.stack([torch.sigmoid(h.p_alpha1_att) for h in self.heads])
        a2a = torch.stack([torch.sigmoid(h.p_alpha2_att) for h in self.heads])
        b1a = torch.stack([h.beta1_att  for h in self.heads])
        b2a = torch.stack([h.beta2_att  for h in self.heads])
        g1a = torch.stack([F.softplus(h.p_gamma1_att) for h in self.heads])
        g2a = torch.stack([F.softplus(h.p_gamma2_att) for h in self.heads])
        vta = torch.stack([F.softplus(h.p_vth_att) + 1e-3 for h in self.heads])
        ka  = torch.stack([torch.sigmoid(h.p_kappa_att) for h in self.heads])
        dd  = torch.stack([h.delta_d for h in self.heads]).clamp(min=1e-4, max=0.010)  # Run26: max=0.010
        ds  = torch.stack([h.delta_s for h in self.heads]).clamp(min=1e-4, max=0.010)  # Run26: max=0.010

        # [H] → [1, H, 1, 1] para broadcast sobre [B, H, T, T]
        def _bc4(v: torch.Tensor) -> torch.Tensor:
            return v[None, :, None, None]

        a1a, a2a = _bc4(a1a), _bc4(a2a)
        b1a, b2a = _bc4(b1a), _bc4(b2a)
        g1a, g2a = _bc4(g1a), _bc4(g2a)
        vta, ka  = _bc4(vta),  _bc4(ka)
        dd,  ds  = _bc4(dd),   _bc4(ds)

        ud_p = torch.zeros_like(score)
        us_p = torch.zeros_like(score)
        sd_p = torch.zeros_like(score)
        ss_p = torch.zeros_like(score)
        a_accum = torch.zeros_like(score)
        tau_d_list, tau_s_list, a_step_list = [], [], []

        for _ in range(att_steps):
            # TS-38
            ud    = a1a * ud_p + b1a * us_p + (1 - a1a) * score - g1a * vta * sd_p
            tau_d = max_with_lse_grad(ud, temp=t_temp) - dd       # TS-42 + TS-44
            tau_d = tau_d.clamp(max=ud_max)
            sd    = spike_fn(ud - tau_d) * causal_valid            # TS-39
            # TS-40
            us    = a2a * us_p + b2a * ud + (1 - a2a) * score - g2a * vta * ss_p
            tau_s = max_with_lse_grad(us, temp=t_temp) - ds       # TS-43 + TS-44
            tau_s = tau_s.clamp(max=ud_max)
            ss    = spike_fn(us - tau_s) * causal_valid            # TS-41
            a_t   = ka * sd + (1 - ka) * ss                       # TS-46
            ud    = ud - g1a * vta * sd                            # TS-47
            us    = us - g2a * vta * ss                            # TS-48
            a_accum = a_accum + a_t                                # TS-49
            tau_d_list.append(tau_d)
            tau_s_list.append(tau_s)
            a_step_list.append(a_t)
            ud_p, us_p, sd_p, ss_p = ud, us, sd, ss

        a_accum    = a_accum * causal_valid
        denom      = a_accum.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        a_norm_raw = a_accum / denom                               # TS-50
        clip_frac  = (a_norm_raw > c_max_val).float().mean()
        a_norm     = a_norm_raw.clamp(0.0, c_max_val)             # TS-51

        future_mask         = 1.0 - causal_valid
        future_nonzero_rate = (a_norm * future_mask > 0).float().mean()
        active_rows         = (a_accum.sum(dim=-1) > 0).float()
        row_sum             = a_norm.sum(dim=-1)
        row_dev             = (row_sum - 1.0).abs() * active_rows
        active_count        = active_rows.sum().clamp(min=1.0)
        ts50_row_dev_max    = row_dev.max()

        # ══════════════════════════════════════════════════════════════════════
        # PASO 7: Salida de atencion TS-54..TS-56
        # ══════════════════════════════════════════════════════════════════════
        od = torch.einsum("bhij,bhjkt->bhikt", a_norm, v_sd)      # [B, H, T, dk, Ts]
        os = torch.einsum("bhij,bhjkt->bhikt", a_norm, v_ss)
        kappa_out = torch.stack(
            [torch.sigmoid(h.p_kappa_out) for h in self.heads]
        )[None, :, None, None, None]                               # [1, H, 1, 1, 1]
        c_out_h = kappa_out * od + (1 - kappa_out) * os           # [B, H, T, dk, Ts]

        # ══════════════════════════════════════════════════════════════════════
        # PASO 8: ts_out por head (TS-57..TS-61) — batched
        # ══════════════════════════════════════════════════════════════════════
        _, _, out_smix = _tslif_h(
            c_out_h, *_stack_tslif_params([h.ts_out for h in self.heads])
        )                                                          # [B, H, T, dk, Ts]

        # ══════════════════════════════════════════════════════════════════════
        # PASO 9: Concat + W_O + ts_o (TS-66/67)
        # [B, H, T, dk, Ts] → [B, T, H*dk=D, Ts]
        # ══════════════════════════════════════════════════════════════════════
        multi = (out_smix.permute(0, 2, 1, 3, 4)                  # TS-66
                         .reshape(B, T, H * dk, Ts)
                         .contiguous())
        c_o   = linear_over_time(self.w_o, multi)
        o     = self.ts_o(c_o)                                     # TS-67

        currents = [c_q.abs(), c_k.abs(), c_v.abs(), c_out_h.abs(), c_o.abs()]

        # ══════════════════════════════════════════════════════════════════════
        # Trace: mismas keys que la version secuencial (promediadas sobre H)
        # ══════════════════════════════════════════════════════════════════════
        trace = {
            # TS-LIF Q (necesario para evaluate_math_checks)
            "q_ts_sd_rate":          q_sd.mean(),
            "q_ts_sd_min":           q_sd.min(),
            "q_ts_sd_max":           q_sd.max(),
            "q_ts_ss_rate":          q_ss.mean(),
            "q_ts_ss_min":           q_ss.min(),
            "q_ts_ss_max":           q_ss.max(),
            "q_ts_smix_min":         q_smix.min(),
            "q_ts_smix_max":         q_smix.max(),
            "q_ts_smix_mean":        q_smix.mean(),
            "q_ts_current_abs_mean": c_q.abs().mean(),
            # Similitud TS-33..36
            "ts33_sim_d_mean":    sim_d.mean(),
            "ts34_sim_s_mean":    sim_s.mean(),
            "ts35_sim_mix_mean":  sim.mean(),
            "ts36_sim_norm_mean": sim_norm.mean(),
            "score_mean":         score.mean(),
            "bias_mean":          bias.mean(),
            # WTA TS-38..49
            "ts42_tau_d_mean":   torch.stack(tau_d_list).mean(),
            "ts43_tau_s_mean":   torch.stack(tau_s_list).mean(),
            "ts46_a_step_mean":  torch.stack(a_step_list).mean(),
            "ts49_a_accum_mean": a_accum.mean(),
            # Normalizacion TS-50/51
            "ts50_a_norm_mean":     a_norm.mean(),
            # Run27: metrica real de selectividad WTA (max por fila, promediado).
            "ts50_a_norm_max_mean": a_norm.max(dim=-1).values.mean(),
            "ts50_row_dev_mean": row_dev.sum() / active_count,
            "ts50_row_dev_max":  ts50_row_dev_max,
            "ts51_clip_frac":    clip_frac,
            # Causal TS-70
            "future_nonzero_rate": future_nonzero_rate,
            "score_finite_rate":   torch.isfinite(score).float().mean(),
            "a_norm_finite_rate":  torch.isfinite(a_norm).float().mean(),
        }
        trace.update(prefix_metrics("wo_", o["trace"]))

        return {
            "seq":      o["smix"],
            "currents": currents,
            "schur":    schur,
            "trace":    trace,
        }


class TIALIFFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, ts_steps: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)
        # alpha1_init=0.5  -> (1-alpha1)=0.5: integra 50% por paso -> 98% en 6 pasos.
        # alpha2_init=0.5  -> reduce saturacion de soma (~25% vs 49% con alpha2=0.05).
        # vth_init=-2.0   -> vth = softplus(-2.0) + 1e-3 ≈ 0.128 (igual que ts_q/k/v).
        #   Con vth≈0.128 y alpha1=0.5: c_ff1 ≥ 0.13 activa la dendrita.
        #   Con vth=0.694 (anterior default): c_ff1 necesitaba >0.71 → imposible
        #   con inputs ~0.2 -> FFN muerta. Las ecuaciones TS-1..TS-5 no cambian.
        self.ts_ff1 = TSLIF(ts_steps=ts_steps, alpha1_init=0.5, alpha2_init=0.5, vth_init=-2.0)
        self.ts_ff2 = TSLIF(ts_steps=ts_steps, alpha1_init=0.5, alpha2_init=0.5, vth_init=-2.0)
        self.ts_res = TSLIF(ts_steps=ts_steps, alpha1_init=0.5, alpha2_init=0.5, vth_init=-2.0)

    def forward(self, z_seq: torch.Tensor, schur_margin: float = 0.1) -> Dict[str, torch.Tensor]:
        c_ff1 = linear_over_time(self.w1, z_seq)  # TS-71
        r_ff1 = self.ts_ff1(c_ff1)
        ff1 = r_ff1["smix"]  # TS-72

        c_ff2 = linear_over_time(self.w2, ff1)  # TS-73
        r_ff2 = self.ts_ff2(c_ff2)
        ff2 = r_ff2["smix"]  # TS-74

        out = self.ts_res(ff2 + z_seq)  # TS-75
        trace = {}
        trace.update(prefix_metrics("ff1_", r_ff1["trace"]))
        trace.update(prefix_metrics("ff2_", r_ff2["trace"]))
        trace.update(prefix_metrics("res_", out["trace"]))
        trace.update(
            {
                "ts71_cff1_abs_mean": c_ff1.abs().mean(),
                "ts73_cff2_abs_mean": c_ff2.abs().mean(),
            }
        )

        return {
            "seq": out["smix"],
            "currents": [c_ff1.abs(), c_ff2.abs(), (ff2 + z_seq).abs()],
            "schur": [
                self.ts_ff1.schur_violation(margin=schur_margin),
                self.ts_ff2.schur_violation(margin=schur_margin),
                self.ts_res.schur_violation(margin=schur_margin),
            ],
            "trace": trace,
        }


class TIALIFRegressor(nn.Module):
    def __init__(
        self,
        input_channels: int = 1,
        out_channels: int = 1,
        d_model: int = 32,
        d_ff: int = 64,
        n_heads: int = 4,
        ts_steps: int = 6,
        att_steps: int = 6,
        c_max: float = 10.0,
        g_encoder: float = 1.0,
        seq_len: int = 64,
        encoder_type: str = 'continuous',  # Run32: 'continuous' | 'delta_sigma'
    ):
        super().__init__()
        # Run32 [H3-Fix]: encoder_type='continuous' usa ContinuousEncoder (sin delta, sin spikes).
        # encoder_type='delta_sigma' mantiene el encoder original (backward compat).
        if encoder_type == 'continuous':
            self.encoder = ContinuousEncoder(ts_steps=ts_steps)
        else:
            self.encoder = DeltaSigmaEncoder(ts_steps=ts_steps, g=g_encoder, theta=1.0)
        self.in_proj = nn.Linear(2 * input_channels, d_model)
        nn.init.zeros_(self.in_proj.bias)  # Run19: bias=0 → smix content-driven y position-specific
        # Problema raiz Run17/18: bias ~ Uniform(±0.316) con vth_embed=0.313 ≈ bias_max
        # → canales con bias > vth siempre disparan independiente de posicion
        # → smix position-invariante → Q/K spikes identicos → sim_s uniforme (machine precision)
        # → WTA stuck a 1/T permanente. Con bias=0: smix = f(W_in × s_in[t]) CONTENT-DRIVEN.
        # TS-LIF de embedding: convierte la corriente c_embed = W·s_in + b
        # en spikes s0 = smix ∈ [0,1] antes de la atencion y el residual.
        # Base matematica: "Input: S ∈ {0,1}^(Ts×T×d_model)" (Seccion 7.1)
        # y TS-70: "Z = Attn + S — Attn y S son AMBOS valores en [0,1]".
        # Run23-Palanca3: vth_init=-2.0 (era -2.5 en Run20-22).
        # Run22: embed_spike_rate=40.5% SUPERA el target [10-35%]. Con vth≈0.083 (softplus(-2.5)):
        # embed_ss_rate=52.7% (soma casi siempre activa) → embedding saturado.
        # Con vth_init=-2.0 → vth=softplus(-2.0)+1e-3≈0.128 (1.54x mas alto que 0.083):
        # menos spikes de embedding → embed_rate target: 25-35%.
        # Con embed_rate menor y menos saturado → Q/K reciben senales mas selectivas.
        # Recorrido: -2.5(Run20-22)→40.5% | -2.0(Run23)→~30% estimado.
        self.ts_embed = TSLIF(ts_steps=ts_steps, vth_init=-2.0)

        # ── Positional Encoding sinusoidal (Vaswani et al., 2017) ────────────
        # Fundamento: c[t] en TS-1 es cualquier corriente de entrada;
        # PE solo enriquece c[t] con informacion posicional — no modifica
        # ninguna ecuacion TS-1..TS-91.
        # PE[t, 2i]   = sin(t / 10000^(2i/d_model))
        # PE[t, 2i+1] = cos(t / 10000^(2i/d_model))
        # Cada posicion t recibe una huella unica en R^d_model =>
        # ts_embed produce spikes distintos por posicion =>
        # Simd varia entre pares (t1,t2) => WTA aprende seleccion temporal.
        pe = torch.zeros(seq_len, d_model)
        pos = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pos_enc", pe)           # [seq_len, d_model], fijo
        # Run17: pe_scale=0.3 (Run16 usaba 0.5 con vth=0.694; Run17 vth=0.313 → pe_scale < vth).
        # Condicion clave: pe_scale < vth_embed → el PE NO puede disparar spikes por si solo.
        # Solo los canales donde (in_proj_output + pe_contribution) > vth disparan.
        # pe=0.5, vth=0.313 (Run16): PE SOLO ya superaba vth → 1.77% pero podria subir.
        # pe=0.3, vth=0.313 (Run17): PE < vth → posicion-especifico sin dominar la corriente.
        # Balance: cada posicion t tiene PE unico en R^d_model → dispara canales distintos.
        self.pe_scale = nn.Parameter(torch.tensor(0.3))  # escala aprendible (run17: pe < vth)
        # ─────────────────────────────────────────────────────────────────────

        self.attn = MultiHeadTIAAttention(d_model=d_model, n_heads=n_heads, ts_steps=ts_steps, att_steps=att_steps, c_max=c_max, seq_len=seq_len)
        self.ffn = TIALIFFeedForward(d_model=d_model, d_ff=d_ff, ts_steps=ts_steps)
        # Decoder TS-76: proyeccion de spikes -> retorno (cabeza principal — lee s0 via FFN).
        # out_channels separa el numero de canales de salida (prediccion)
        # del numero de canales de entrada (features), permitiendo
        # input_channels=5 con out_channels=1 (solo ret_1d como target).
        self.readout = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, out_channels),
        )
        # Run30 [CP-R6]: Dual-Head Readout — cabeza dedicada a attn_out.
        # Diagnostico Runs 27-29 [VC-08 confirmado]: readout compartido Z=s0+gamma*attn_out
        # permite al optimizador suprimir attn_out (gamma: 1.0->0.937 en 75 eps con Focal).
        # Root cause: dL/d(gamma) = dL/dZ * attn_out ≈ 0 porque s0 domina dL/dZ.
        # Fix (Codex gpt-5.3, 2026-03-03): readout independiente para attn_out.
        #   logit_s   = readout(ffn(s0))       <- cabeza fuerte, gradiente s0
        #   logit_att = readout_att(attn_avg)  <- cabeza directa, gradiente attn_out puro
        #   logits    = logit_s + logit_att    <- log-product-of-experts
        # readout_att: Linear simple (no MLP) para evitar overfitting de señal debil.
        # init zero: contribucion inicial = 0 -> identico a Run27 en ep1 (sin discontinuidad).
        # Compatible con todos los hard constraints (TS-70 mantiene Z = s0 + attn_out).
        self.readout_att = nn.Linear(d_model, out_channels)
        nn.init.zeros_(self.readout_att.weight)
        nn.init.zeros_(self.readout_att.bias)

        # Run31 [H3-Skip]: skip connection desde features continuos x_last.
        # Diagnostico (Claude+Codex 2026-03-05):
        #   DeltaSigmaEncoder computa delta[t]=x[t]-x[t-1] + binarizacion -> pierde niveles absolutos.
        #   El baseline Linear(x_last) supera a TIA-LIF (val_ce 0.6659 vs 0.6699) usando solo
        #   valores continuos del ultimo dia, sin encoder de spikes.
        #   Hipotesis H3: el encoder destruye la senal lineal que el Linear captura.
        #   Test: si logit_skip domina en el entrenamiento -> H3 confirmada.
        #         si logit_s/logit_att contribuyen positivamente -> SNN aporta algo sobre el linear.
        #   readout_skip: Linear(input_channels -> out_channels), zero init.
        #   Bypassea TODO el pipeline de spikes: encoder, in_proj, ts_embed, attn, ffn.
        #   Compatible con todos los hard constraints (no modifica ninguna ecuacion TS-LIF/WTA).
        self.readout_skip = nn.Linear(input_channels, out_channels)
        nn.init.zeros_(self.readout_skip.weight)
        nn.init.zeros_(self.readout_skip.bias)
        self._input_channels = input_channels

        # Run33 [MA-SNN g_t]: Temporal gate — aprende qué posiciones de la secuencia son PREDICTIVAS.
        # Fuente: MA-SNN (Multi-dimensional Attention SNN), ecuaciones 8-9.
        # Diferencia clave vs WTA: WTA selecciona por SIMILITUD (q·k en spike-space),
        #   g_t selecciona por IMPORTANCIA PREDICTIVA (gradiente del CE). Complementarios.
        # Aplicación: z = s0 + attn_out * g_t (gated TS-70) en lugar de z = s0 + attn_out.
        # g_t ∈ [0,1]^(B,T): escalar por posición temporal, reduce las posiciones no informativas.
        # Gradient path: CE → logit_s → readout (Kaiming) → FFN → z → attn_gated → g_t → W_ta0
        #   desde ep1 (no requiere readout_att no-nulo). ✓
        # W_ta0: Kaiming init — g_t != uniforme desde ep0 (rompe simetría temporal).
        # W_ta1: zero weights + bias=2.0 → sigmoid(2.0) ≈ 0.88 → near-identity gate en ep0.
        #   Así z ≈ s0 + 0.88*attn_out en ep0 (continuidad con Run32).
        self.W_ta0 = nn.Linear(seq_len, seq_len // 4)     # T=64 → 16, Kaiming init (default)
        self.W_ta1 = nn.Linear(seq_len // 4, seq_len)      # 16 → T=64
        nn.init.zeros_(self.W_ta1.weight)
        nn.init.constant_(self.W_ta1.bias, 2.0)            # sigmoid(2) ≈ 0.88 ≈ neutral gate

    def forward(self, x: torch.Tensor, schur_margin: float = 0.1) -> Dict[str, torch.Tensor]:
        # Encoder oficial -> [B, Ts, T, 2C]
        s_official = self.encoder(x)
        # Interno -> [B, T, 2C, Ts]
        s_in = s_official.permute(0, 2, 3, 1).contiguous()

        # Paso 1: proyeccion lineal 2C -> d_model (genera corriente c_embed)
        c_embed = linear_over_time(self.in_proj, s_in)

        # Paso 1b: Positional Encoding — sesgo unico por posicion temporal t.
        # c_embed: [B, T, d_model, Ts]
        # pos_enc: [T, d_model] -> unsqueeze -> [1, T, d_model, 1] (broadcast B y Ts)
        # pe_scale: escalar aprendible (init=0.1) que controla la influencia del PE.
        # Compatible con TS-1: vd[t] = a1*vd[t-1] + b1*vs[t-1] + (1-a1)*c[t]
        # donde c[t] = c_embed + pe_scale * pos_enc[t]. Ninguna ecuacion cambia.
        c_embed = c_embed + self.pe_scale * self.pos_enc.unsqueeze(0).unsqueeze(-1)

        # Paso 2: TS-LIF de embedding (Seccion 7.1 base matematica)
        # c_embed ∈ R  -->  ts_embed  -->  s0 = smix ∈ [0,1]^(B,T,d_model,Ts)
        embed_out = self.ts_embed(c_embed)
        s0 = embed_out["smix"]  # S ∈ [0,1] — input de atencion y residual TS-70

        attn_out = self.attn(apply_temporal_shift_snn(s0, alpha=0.3, Ck=8) if SHIFT_FUTURE else s0,
                             schur_margin=schur_margin)
        # Run33 [MA-SNN g_t]: Gated residual — g_t aprende qué posiciones temporales aportan
        # señal de atención PREDICTIVA para CE (no solo estructuralmente similares como WTA).
        # s0_pool ∈ R^(B,T): pool sobre d_model y Ts (análogo a AvgPool espacial en MA-SNN).
        # g_t ∈ [0,1]^(B,T): gate por posición. Init: sigmoid(2.0) ≈ 0.88 (near-identity).
        # z = s0 + attn_out * g_t   (gated TS-70 — mantiene residual s0, solo gate attn)
        s0_pool = s0.mean(-1).mean(-1)                                     # [B, T]
        # Run35 [H-OSC]: g_t floor ε=0.02 — evita supresión total de contexto.
        # g_t = 0.02 + 0.98*sigmoid(x). Gradiente: 0.98*σ'(x) (punto de saturación idéntico).
        # Codex Q3 (2026-03-06): matemáticamente correcto. Elimina oscilación agresiva de ep7-ep13.
        _Tg = s0_pool.shape[1]
        _mask = torch.tril(torch.ones(_Tg, _Tg, device=s0_pool.device, dtype=s0_pool.dtype))   # [t, j] = j<=t
        _pool_c = s0_pool.unsqueeze(1) * _mask.unsqueeze(0)                                  # [B, T, T]
        _g_all = torch.sigmoid(self.W_ta1(F.relu(self.W_ta0(_pool_c))))                     # [B, T(t), T]
        g_t = 0.02 + 0.98 * torch.diagonal(_g_all, dim1=1, dim2=2)                          # SIN-FUGA [B, T]
        attn_gated = attn_out["seq"] * g_t.unsqueeze(-1).unsqueeze(-1)     # [B, T, d_model, Ts]
        z = s0 + attn_gated                                                # gated TS-70 residual

        ffn_out = self.ffn(z, schur_margin=schur_margin)
        out_seq = ffn_out["seq"]

        # Cabeza s0: readout principal (Linear+LN+GELU+Linear) lee la salida del FFN
        o_avg = torch.mean(out_seq, dim=-1)        # TS-76 => [B, T, d_model]
        # Run35 [H-K]: Readout parcial K=10 — solo los últimos 10 días contribuyen al logit_s.
        # Hipótesis: días 0-54 son ruido para predecir t+1; solo los últimos K son señal real.
        # Compatible con TS-LIF: los 64 días influyen via recurrencia forward en out_seq[:,-10:,:].
        # Solo el path de readout cambia (Codex Q4, 2026-03-06). Gradient fluye por K=10 posiciones.
        # o_last_k [B,1,d]: promedio últimos K días. Broadcast a [B,T,d] para compatibilidad con loss.
        K_readout = 10
        _cs = torch.cumsum(o_avg, dim=1)
        _cs_shift = torch.cat([torch.zeros_like(_cs[:, :K_readout]), _cs[:, :-K_readout]], dim=1)
        _cnt = torch.clamp(torch.arange(1, o_avg.shape[1] + 1, device=o_avg.device), max=K_readout)
        o_last_k = (_cs - _cs_shift) / _cnt.view(1, -1, 1).to(o_avg.dtype)   # SIN-FUGA media causal [B,T,d]
        logit_s = self.readout(o_last_k)                                   # [B, T, out_channels]

        # Cabeza attn: readout directo sobre la salida de atencion (Linear simple, zero init)
        # Gradiente: dL/d(readout_att) = dL/d(logits) * attn_avg  (sin competencia con s0)
        attn_avg = torch.mean(attn_out["seq"], dim=-1)  # [B, T, d_model]
        logit_att = self.readout_att(attn_avg)          # [B, T, out_channels]

        # Log-product-of-experts: suma de logits = P(y|s0) * P(y|attn) sin normalizacion
        y_hat = logit_s + logit_att                # [B, T, out_channels]

        # Run31 [H3-Skip]: skip connection desde features continuos x_last.
        # x[:, -1, :] = ultimo dia de la secuencia [B, input_channels] — valores continuos normalizados.
        # logit_skip: [B, out_channels] — broadcast a [B, 1, out_channels] -> [B, T, out_channels]
        # El skip aporta la misma prediccion en todos los pasos T (es constante sobre T).
        # El optimizador puede aprender a ignorarlo (si SNN es suficiente) o usarlo (si SNN falla).
        logit_skip = self.readout_skip(x)                          # SIN-FUGA [B, T, out_channels]
        y_hat = y_hat + logit_skip

        currents = [c_embed.abs(), s0] + attn_out["currents"] + ffn_out["currents"]
        schur = [self.ts_embed.schur_violation(margin=schur_margin)] + attn_out["schur"] + ffn_out["schur"]
        trace = {
            "encoder_spike_rate": s_official.mean(),
            "embed_current_abs_mean": c_embed.abs().mean(),
            "embed_spike_rate": s0.mean(),
            "embed_smix_min": s0.min(),
            "embed_smix_max": s0.max(),
            # Run30: norma logit_att (cabeza atencion)
            "logit_att_norm": logit_att.detach().abs().mean(),
            # Run31: norma logit_skip (skip lineal). Si crece >> logit_att_norm -> H3 confirmada.
            "logit_skip_norm": logit_skip.detach().abs().mean(),
            # Run33: metricas g_t (gate temporal MA-SNN). Si g_t se diferencia de 0.88 → aprendiendo.
            # g_t_std > 0.05 indica que el gate distingue posiciones (no uniforme).
            # g_t_min → 0: posiciones suprimidas. g_t_max → 1: posiciones amplificadas.
            "gt_mean": g_t.detach().mean(),
            "gt_max": g_t.detach().max(),
            "gt_min": g_t.detach().min(),
            "gt_std": g_t.detach().cpu().std(),  # .cpu() evita UserWarning de DirectML (std.correction)
        }
        trace.update(prefix_metrics("embed_", embed_out["trace"]))
        trace.update(prefix_metrics("attn_", attn_out["trace"]))
        trace.update(prefix_metrics("ffn_", ffn_out["trace"]))

        return {
            "y_hat": y_hat,
            "y_hat_next": y_hat[:, -1, :],
            "y_hat_att": logit_att,   # Run30: logits solo de cabeza attn (para aux loss)
            "currents": currents,
            "schur": schur,
            "trace": trace,
        }

def ensure_data(csv_path: Path, refresh: bool, end_date: str):
    downloader = csv_path.parent / "btc_daily_history.py"
    if refresh or (not csv_path.exists()):
        cmd = [
            sys.executable,
            str(downloader),
            "--from-date",
            "2009-01-01",
            "--to-date",
            end_date,
            "--output",
            str(csv_path.name),
        ]
        subprocess.run(cmd, cwd=str(csv_path.parent), check=True)


def _build_features(df: pd.DataFrame, fit_rows=None, roll_win: int = 0, tf_csv=None) -> np.ndarray:
    """
    Construye la matriz de features multivariada [T, 5] para X.
    Cada columna se normaliza por z-score propio (media 0, std 1).
    Fundamento: X ∈ R^(T×C) con C libre (base matematica TS-LIF seccion 1).
    No toca ninguna ecuacion TS-1..TS-91.

    Columnas:
      0: ret_1d  — retorno diario (tambien target y)
      1: ret_5d  — retorno 5 dias (tendencia semanal)
      2: ret_20d — retorno 20 dias (tendencia mensual)
      3: vol_5d  — volatilidad rolling 5d (regimen de mercado)
      4: log_vol — log-volumen normalizado (participacion del mercado)
    """
    close = df["close"].astype(float)
    ret_1d  = close.pct_change().fillna(0.0)
    ret_5d  = close.pct_change(5).fillna(0.0)
    ret_20d = close.pct_change(20).fillna(0.0)
    vol_5d  = ret_1d.rolling(5, min_periods=1).std().fillna(0.0)

    if "volumefrom" in df.columns:
        lv = np.log1p(df["volumefrom"].astype(float).clip(lower=0).to_numpy(dtype=np.float64))
        _lv_fit = lv[:fit_rows] if fit_rows else lv       # SIN-FUGA: stats solo de entrenamiento
        lv_norm = (lv - _lv_fit.mean()) / (_lv_fit.std() + 1e-8)
    else:
        lv_norm = np.zeros(len(close), dtype=np.float64)

    raw = np.stack([
        ret_1d.to_numpy(dtype=np.float64),
        ret_5d.to_numpy(dtype=np.float64),
        ret_20d.to_numpy(dtype=np.float64),
        vol_5d.to_numpy(dtype=np.float64),
        lv_norm,
    ], axis=1)  # [T, 5]
    if tf_csv:
        # TL-4: 1W/4H cerrados (anti-fuga en build_tf_features.py), unidos por 'time' del CSV diario
        _tf = pd.read_csv(tf_csv)
        _m = df[["time"]].merge(_tf, on="time", how="left").fillna(0.0)
        assert len(_m) == len(df)
        raw = np.concatenate([raw, _m[["r1w", "r4h_last", "rv4h", "tf_ok"]].to_numpy(dtype=np.float64)], axis=1)

    if roll_win and roll_win > 0:
        # TL-2 (drift, idea RevIN/PatchTST en version CAUSAL): stats moviles que solo miran dias <= t
        _df = pd.DataFrame(raw)
        _mu = _df.rolling(roll_win, min_periods=20).mean().to_numpy()
        _sd = _df.rolling(roll_win, min_periods=20).std(ddof=0).to_numpy()
        _mu_e = _df.expanding(min_periods=1).mean().to_numpy()
        _sd_e = _df.expanding(min_periods=1).std(ddof=0).fillna(1.0).to_numpy()
        _mu = np.where(np.isnan(_mu), _mu_e, _mu); _sd = np.where(np.isnan(_sd), _sd_e, _sd)
        return ((raw - _mu) / (_sd + 1e-8)).astype(np.float32)

    # Z-score por columna: cada feature queda con media~0 y std~1
    _fit = raw[:fit_rows] if fit_rows else raw           # SIN-FUGA: stats solo de entrenamiento
    col_mean = _fit.mean(axis=0, keepdims=True)
    col_std  = _fit.std(axis=0, keepdims=True) + 1e-8
    return ((raw - col_mean) / col_std).astype(np.float32)


def build_dataset(df: pd.DataFrame, seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
    features = _build_features(df)
    return _build_windows_multichan(features, seq_len)


def _build_windows_numpy(values: np.ndarray, seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
    n = values.shape[0] - seq_len
    if n <= 0:
        raise ValueError("seq_len es demasiado grande para la cantidad de datos.")
    x = np.zeros((n, seq_len, 1), dtype=np.float32)
    y = np.zeros((n, seq_len, 1), dtype=np.float32)
    for i in range(seq_len, values.shape[0]):
        idx = i - seq_len
        x[idx, :, 0] = values[i - seq_len : i]
        y[idx, :, 0] = values[i - seq_len + 1 : i + 1]
    return x, y


def _build_windows_multichan(features: np.ndarray, seq_len: int, task: str = "regression", label_thr_z: float = 0.0, labels=None, horizon: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construye ventanas deslizantes para datos multivariados.
    features : [T, C]  — C features pre-normalizadas por columna
    Devuelve  x [n, seq_len, C]  e  y [n, seq_len, 1]
    task='regression':      y = ret_1d z-scored t+1 (retorno continuo).
    task='classification':  y = 1 si ret_1d > 0, 0 si <= 0 (direccion binaria UP/DOWN).
      El signo de ret_1d z-scored es identico al signo del retorno crudo (z-score monotono).
    No modifica ninguna ecuacion TS-1..TS-91: solo prepara el input X e y.
    """
    T, C = features.shape
    n = T - seq_len - (horizon - 1)
    if n <= 0:
        raise ValueError("seq_len es demasiado grande para la cantidad de datos.")
    x = np.zeros((n, seq_len, C), dtype=np.float32)
    y = np.zeros((n, seq_len, 1), dtype=np.float32)
    for idx in range(n):
        i = idx + seq_len
        x[idx] = features[i - seq_len : i]               # [seq_len, C]
        raw_col = features[i - seq_len + 1 : i + 1, 0]   # ret_1d t+1 (z-scored)
        if task == "classification":
            if labels is not None:
                y[idx, :, 0] = labels[i - seq_len + horizon : i + horizon]   # etiqueta desde retornos crudos
            else:
                y[idx, :, 0] = (raw_col > label_thr_z).astype(np.float32)  # 1=UP, 0=DOWN (umbral en z)
        else:
            y[idx, :, 0] = raw_col
    return x, y


if NUMBA_AVAILABLE:
    @jit(nopython=True, parallel=True, cache=True)
    def _build_windows_numba(values: np.ndarray, seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
        n = values.shape[0] - seq_len
        if n <= 0:
            raise ValueError("seq_len es demasiado grande para la cantidad de datos.")
        x = np.zeros((n, seq_len, 1), dtype=np.float32)
        y = np.zeros((n, seq_len, 1), dtype=np.float32)
        for idx in prange(n):
            i = idx + seq_len
            for t in range(seq_len):
                x[idx, t, 0] = values[i - seq_len + t]
                y[idx, t, 0] = values[i - seq_len + 1 + t]
        return x, y

    @jit(nopython=True, parallel=True, cache=True)
    def _zscore_inplace_numba(arr: np.ndarray, mean: np.float32, inv_std: np.float32) -> None:
        n0, n1, n2 = arr.shape
        for i in prange(n0):
            for j in range(n1):
                for k in range(n2):
                    arr[i, j, k] = (arr[i, j, k] - mean) * inv_std

    @jit(nopython=True, parallel=True, cache=True)
    def _merge_trace_keys_numba(vals_out: np.ndarray, vals_in: np.ndarray) -> None:
        """
        Acumula en paralelo los valores de metricas del batch (vals_in) sobre el acumulador
        por epoca (vals_out). Ambos arrays tienen forma [N_keys] con float64.
        Sustituye el loop Python dict que llama merge_metric_sums() batch a batch.
        """
        n = vals_out.shape[0]
        for i in prange(n):
            vals_out[i] += vals_in[i]

    @jit(nopython=True, parallel=True, cache=True)
    def _divide_trace_numba(vals: np.ndarray, n: np.float64) -> np.ndarray:
        """Divide en paralelo cada elemento del array por n (promedio por epoca)."""
        out = np.empty_like(vals)
        for i in prange(vals.shape[0]):
            out[i] = vals[i] / n
        return out


def _normalize_splits(
    x_train: np.ndarray,
    x_val: np.ndarray,
    y_train: np.ndarray,
    y_val: np.ndarray,
    use_numba: bool,
    task: str = "regression",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float, float]:
    x_mean = float(x_train.mean())
    x_std = float(x_train.std() + 1e-8)

    x_train_n = x_train.copy()
    x_val_n = x_val.copy()
    y_train_n = y_train.copy()
    y_val_n = y_val.copy()

    if use_numba and NUMBA_AVAILABLE:
        x_inv_std = np.float32(1.0 / x_std)
        _zscore_inplace_numba(x_train_n, np.float32(x_mean), x_inv_std)
        _zscore_inplace_numba(x_val_n, np.float32(x_mean), x_inv_std)
    else:
        x_train_n = (x_train_n - x_mean) / x_std
        x_val_n = (x_val_n - x_mean) / x_std

    if task == "regression":
        y_mean = float(y_train.mean())
        y_std = float(y_train.std() + 1e-8)
        if use_numba and NUMBA_AVAILABLE:
            y_inv_std = np.float32(1.0 / y_std)
            _zscore_inplace_numba(y_train_n, np.float32(y_mean), y_inv_std)
            _zscore_inplace_numba(y_val_n, np.float32(y_mean), y_inv_std)
        else:
            y_train_n = (y_train_n - y_mean) / y_std
            y_val_n = (y_val_n - y_mean) / y_std
    else:
        # Clasificacion: y es binario {0.0, 1.0} — no se normaliza
        y_mean = 0.0
        y_std = 1.0

    return x_train_n, x_val_n, y_train_n, y_val_n, x_mean, x_std, y_mean, y_std


def warmup_numba_kernels(seq_len: int) -> None:
    if not NUMBA_AVAILABLE:
        return
    dummy_values = np.zeros((max(seq_len + 4, 16),), dtype=np.float32)
    _ = _build_windows_numba(dummy_values, seq_len=min(seq_len, dummy_values.shape[0] - 1))
    dummy_arr = np.zeros((8, max(2, seq_len), 1), dtype=np.float32)
    _zscore_inplace_numba(dummy_arr, np.float32(0.0), np.float32(1.0))
    # Warmup kernels de acumulacion de metricas
    dummy_trace = np.zeros(16, dtype=np.float64)
    dummy_batch  = np.ones(16,  dtype=np.float64)
    _merge_trace_keys_numba(dummy_trace, dummy_batch)
    _divide_trace_numba(dummy_trace, np.float64(1.0))


def configure_cpu_runtime(args, device: torch.device) -> None:
    if device.type != "cpu":
        return

    cpu_count = os.cpu_count() or 1
    torch_threads = args.torch_threads if args.torch_threads > 0 else cpu_count
    torch_threads = max(1, torch_threads)
    torch.set_num_threads(torch_threads)

    interop_threads = args.torch_interop_threads if args.torch_interop_threads > 0 else max(1, min(8, torch_threads // 2))
    try:
        torch.set_num_interop_threads(interop_threads)
    except RuntimeError:
        pass

    if args.use_numba and NUMBA_AVAILABLE and numba_set_num_threads is not None:
        numba_threads = args.numba_threads if args.numba_threads > 0 else cpu_count
        numba_threads = max(1, numba_threads)
        numba_set_num_threads(numba_threads)
        print(f"CPU runtime: torch_threads={torch_threads}, torch_interop={interop_threads}, numba_threads={numba_threads}")
    else:
        print(f"CPU runtime: torch_threads={torch_threads}, torch_interop={interop_threads}")


def build_dataset_fast(df: pd.DataFrame, seq_len: int, use_numba: bool, task: str = "regression", train_ratio=None, label="mean", roll_win: int = 0, tf_csv=None, horizon: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    # Multi-canal: usa _build_features (5 columnas) + _build_windows_multichan.
    # La ruta Numba (1 canal) queda para uso interno; la ruta multi-canal usa NumPy.
    # El flag use_numba solo afecta zscore y acumulacion de metricas (sin cambio).
    # SIN-FUGA: filas que ven las ventanas de entrenamiento (entradas + etiquetas) = [0, n_train + seq_len]
    fit_rows = None
    if train_ratio is not None:
        n_total = len(df) - seq_len
        fit_rows = int(n_total * train_ratio) + seq_len
    features = _build_features(df, fit_rows=fit_rows, roll_win=roll_win, tf_csv=tf_csv)
    # label='mean': UP = ret > media de train (original TIA-LIF, +0.41%/dia)
    # label='zero': UP = ret > 0 (objetivo del proyecto: direccion de mañana).
    _r = df["close"].astype(float).pct_change().fillna(0.0).to_numpy()
    _rf = _r[:fit_rows] if fit_rows else _r
    thr_raw = 0.0 if label == "zero" else float(_rf.mean())
    labels = (_r > thr_raw).astype(np.float32)
    print(f"  [LABEL] modo={label} umbral_ret={thr_raw:+.5f} | [NORM] roll_win={roll_win}")
    return _build_windows_multichan(features, seq_len, task=task, labels=labels, horizon=horizon)


def compute_regularizers(outputs: Dict[str, torch.Tensor], c_max: float) -> Tuple[torch.Tensor, torch.Tensor]:
    schur_terms = outputs["schur"]
    if schur_terms:
        l_stab = torch.stack([v.pow(2) for v in schur_terms]).sum()  # TS-79
    else:
        l_stab = torch.tensor(0.0, device=outputs["y_hat"].device)

    current_terms = outputs["currents"]
    if current_terms:
        penalties = []
        for c in current_terms:
            penalties.append(torch.relu(c - c_max).pow(2).sum())
        l_current = torch.stack(penalties).sum()  # TS-80
    else:
        l_current = torch.tensor(0.0, device=outputs["y_hat"].device)

    return l_stab, l_current


def to_float_metrics(metrics: Dict[str, torch.Tensor]) -> Dict[str, float]:
    return {k: float(v.detach().cpu().item()) for k, v in metrics.items()}


def merge_metric_sums(acc: Dict[str, float], sample: Dict[str, float]) -> None:
    for k, v in sample.items():
        acc[k] = acc.get(k, 0.0) + v


def average_metric_sums(acc: Dict[str, float], n: int) -> Dict[str, float]:
    if n <= 0:
        return {}
    return {k: v / n for k, v in acc.items()}


def evaluate_math_checks(trace_avg: Dict[str, float], attn_content_min: float) -> Dict[str, object]:
    tslif_checks = {
        # Verificacion TS-2/TS-4: sd, ss ∈ {0,1}
        "tslif_sd_binary_q": trace_avg.get("attn_q_ts_sd_min", -1.0) >= 0.0 and trace_avg.get("attn_q_ts_sd_max", 2.0) <= 1.0,
        "tslif_ss_binary_q": trace_avg.get("attn_q_ts_ss_min", -1.0) >= 0.0 and trace_avg.get("attn_q_ts_ss_max", 2.0) <= 1.0,
        "tslif_smix_range_q": trace_avg.get("attn_q_ts_smix_min", -1.0) >= 0.0 and trace_avg.get("attn_q_ts_smix_max", 2.0) <= 1.0,
        "tslif_sd_binary_ffn": trace_avg.get("ffn_ff1_ts_sd_min", -1.0) >= 0.0 and trace_avg.get("ffn_ff1_ts_sd_max", 2.0) <= 1.0,
        "tslif_ss_binary_ffn": trace_avg.get("ffn_ff1_ts_ss_min", -1.0) >= 0.0 and trace_avg.get("ffn_ff1_ts_ss_max", 2.0) <= 1.0,
        # Verificacion TS-70: s0 = smix ∈ [0,1] (base: S ∈ {0,1}^(Ts×T×d_model))
        "embed_smix_in_01": trace_avg.get("embed_smix_min", -1.0) >= 0.0 and trace_avg.get("embed_smix_max", 2.0) <= 1.0,
        # Verificacion Schur (TS-8a)
        "schur_stable": trace_avg.get("schur_max_violation", 1.0) <= 1e-6,
    }
    attn_checks = {
        "attn_causal_future_zero": trace_avg.get("attn_future_nonzero_rate", 1.0) == 0.0,
        "attn_ts50_row_norm": trace_avg.get("attn_ts50_row_dev_max", 1.0) <= 1e-4,  # float32: N*eps_mach ~3e-5 para seq=256
        "attn_clip_ok": trace_avg.get("attn_ts51_clip_frac", 1.0) <= 1e-6,
        "attn_score_finite": trace_avg.get("attn_score_finite_rate", 0.0) == 1.0,
        "attn_anorm_finite": trace_avg.get("attn_a_norm_finite_rate", 0.0) == 1.0,
        "attn_content_active": trace_avg.get("attn_ts35_sim_mix_mean", 0.0) >= attn_content_min,
    }

    def pct(d: Dict[str, bool]) -> float:
        if not d:
            return 0.0
        return 100.0 * sum(1 for v in d.values() if v) / len(d)

    overall = {**tslif_checks, **attn_checks}
    return {
        "tslif_checks": tslif_checks,
        "attn_checks": attn_checks,
        "overall_checks": overall,
        "tslif_pct": pct(tslif_checks),
        "attn_pct": pct(attn_checks),
        "overall_pct": pct(overall),
        "attn_content_min": attn_content_min,
    }


_PASS = "[OK]"
_FAIL = "[!!]"
_SEP  = "=" * 72


def print_math_console(
    epoch: int,
    epochs: int,
    train_total: float,
    train_mse: float,
    val_mse: float,
    trace_avg: Dict[str, float],
    checks: Dict[str, object],
    val_acc: float = -1.0,
) -> None:
    """
    Imprime en consola el estado matematico completo del epoch.
    Siempre activo — no requiere --trace.
    Cubre: TS-LIF (TS-1..9), Atencion (TS-33..51), Estabilidad Schur, Embedding.
    """
    tc = checks["tslif_checks"]
    ac = checks["attn_checks"]
    tp = checks["tslif_pct"]
    ap = checks["attn_pct"]
    op = checks["overall_pct"]

    def sym(v: bool) -> str:
        return _PASS if v else _FAIL

    print(_SEP)
    if val_acc >= 0:
        print(f"  TIA-LIF  Epoch {epoch:03d}/{epochs}  "
              f"train={train_total:.5f}  ce_train={train_mse:.5f}  ce_val={val_mse:.5f}  "
              f"acc_val={val_acc:.4f} ({val_acc*100:.2f}%)")
    else:
        print(f"  TIA-LIF  Epoch {epoch:03d}/{epochs}  "
              f"train={train_total:.5f}  mse_train={train_mse:.5f}  mse_val={val_mse:.5f}")
    print(f"  Checks: TS-LIF={tp:.0f}%  Attn={ap:.0f}%  Overall={op:.0f}%")
    print()

    # --- Embedding TS-LIF (TS-70 fix) ---
    emb_min = trace_avg.get("embed_smix_min", -1.0)
    emb_max = trace_avg.get("embed_smix_max", 2.0)
    emb_ok   = emb_min >= 0.0 and emb_max <= 1.0
    print(f"  [Embed TS-LIF / TS-70]  s0=smix  "
          f"min={emb_min:.4f}  max={emb_max:.4f}  rate={trace_avg.get('embed_spike_rate',0):.4f}  "
          f"{sym(emb_ok)} s0 in [0,1]")

    # --- TS-LIF neuronas (TS-2/TS-4/TS-5) ---
    print(f"  [TS-LIF Q]  "
          f"sd_rate={trace_avg.get('attn_q_ts_sd_rate',0):.4f}  "
          f"ss_rate={trace_avg.get('attn_q_ts_ss_rate',0):.4f}  "
          f"smix=[{trace_avg.get('attn_q_ts_smix_min',0):.3f},{trace_avg.get('attn_q_ts_smix_max',0):.3f}]  "
          f"{sym(tc.get('tslif_sd_binary_q',False))} sd  "
          f"{sym(tc.get('tslif_ss_binary_q',False))} ss  "
          f"{sym(tc.get('tslif_smix_range_q',False))} smix")
    print(f"  [TS-LIF FFN]  "
          f"sd_rate={trace_avg.get('ffn_ff1_ts_sd_rate',0):.4f}  "
          f"ss_rate={trace_avg.get('ffn_ff1_ts_ss_rate',0):.4f}  "
          f"{sym(tc.get('tslif_sd_binary_ffn',False))} sd  "
          f"{sym(tc.get('tslif_ss_binary_ffn',False))} ss")

    # --- Estabilidad Schur (TS-8a) ---
    schur_viol = trace_avg.get("schur_max_violation", 1.0)
    schur_ok   = tc.get("schur_stable", False)
    print(f"  [Schur TS-8a]  "
          f"max_violation={schur_viol:.2e}  {sym(schur_ok)} alpha1+alpha2+b1b2 < 1+alpha1*alpha2")

    # --- Atencion (TS-33..51) ---
    sim  = trace_avg.get("attn_ts35_sim_mix_mean", 0.0)
    snorm= trace_avg.get("attn_ts36_sim_norm_mean", 0.0)
    tau_d= trace_avg.get("attn_ts42_tau_d_mean", 0.0)
    tau_s= trace_avg.get("attn_ts43_tau_s_mean", 0.0)
    anorm= trace_avg.get("attn_ts50_a_norm_mean", 0.0)
    rdev = trace_avg.get("attn_ts50_row_dev_max", 1.0)
    clip = trace_avg.get("attn_ts51_clip_frac", 1.0)
    fut  = trace_avg.get("attn_future_nonzero_rate", 1.0)
    sfinite = trace_avg.get("attn_score_finite_rate", 0.0)
    afinite = trace_avg.get("attn_a_norm_finite_rate", 0.0)
    print(f"  [Attn TS-33/35/36]  "
          f"sim_d={trace_avg.get('attn_ts33_sim_d_mean',0):.4f}  "
          f"sim_s={trace_avg.get('attn_ts34_sim_s_mean',0):.4f}  "
          f"sim_mix={sim:.4f}  sim_norm={snorm:.4f}")
    print(f"  [Attn WTA TS-42/43]  tau_d={tau_d:.4f}  tau_s={tau_s:.4f}  "
          f"a_step={trace_avg.get('attn_ts46_a_step_mean',0):.4f}  "
          f"a_accum={trace_avg.get('attn_ts49_a_accum_mean',0):.4f}")
    print(f"  [Attn TS-50/51]  a_norm={anorm:.4f}  "
          f"row_dev_max={rdev:.2e}  clip_frac={clip:.2e}  "
          f"{sym(ac.get('attn_ts50_row_norm',False))} row_sum=1  "
          f"{sym(ac.get('attn_clip_ok',False))} no_clip")
    print(f"  [Attn causal TS-70]  "
          f"future_nonzero={fut:.2e}  "
          f"{sym(ac.get('attn_causal_future_zero',False))} causal_ok  "
          f"score_finite={sfinite:.4f}  anorm_finite={afinite:.4f}  "
          f"{sym(ac.get('attn_score_finite',False))} finite")
    print(f"  [Attn content]  "
          f"sim_mix={sim:.4f}  "
          f"{sym(ac.get('attn_content_active',False))} active")

    # --- Resumen de fallos ---
    failed_keys = [k for k, v in checks["overall_checks"].items() if not v]
    if failed_keys:
        print(f"  {_FAIL} FALLOS: {', '.join(failed_keys)}")
    else:
        print(f"  {_PASS} Todos los checks matematicos OK")
    print(_SEP)


def append_math_report(
    path: Path,
    epoch: int,
    train_total: float,
    train_mse: float,
    val_mse: float,
    trace_avg: Dict[str, float],
    checks: Dict[str, object],
) -> None:
    tslif_checks = checks["tslif_checks"]
    attn_checks = checks["attn_checks"]
    lines = [
        f"Epoch {epoch:03d}",
        f"loss train_total={train_total:.6f} train_mse={train_mse:.6f} val_mse={val_mse:.6f}",
        f"pct tslif={checks['tslif_pct']:.1f}% attn={checks['attn_pct']:.1f}% overall={checks['overall_pct']:.1f}%",
        # Embedding TS-LIF (TS-70 fix): s0=smix ∈ [0,1]
        "embed_metrics "
        f"spike_rate={trace_avg.get('embed_spike_rate', 0.0):.6f} "
        f"smix_min={trace_avg.get('embed_smix_min', 0.0):.6f} "
        f"smix_max={trace_avg.get('embed_smix_max', 0.0):.6f} "
        f"sd_rate={trace_avg.get('embed_ts_sd_rate', 0.0):.6f} "
        f"ss_rate={trace_avg.get('embed_ts_ss_rate', 0.0):.6f}",
        "tslif_metrics "
        f"q_sd_rate={trace_avg.get('attn_q_ts_sd_rate', 0.0):.6f} "
        f"q_ss_rate={trace_avg.get('attn_q_ts_ss_rate', 0.0):.6f} "
        f"ff1_sd_rate={trace_avg.get('ffn_ff1_ts_sd_rate', 0.0):.6f} "
        f"ff1_ss_rate={trace_avg.get('ffn_ff1_ts_ss_rate', 0.0):.6f}",
        "attn_metrics "
        f"sim={trace_avg.get('attn_ts35_sim_mix_mean', 0.0):.6f} "
        f"tau_d={trace_avg.get('attn_ts42_tau_d_mean', 0.0):.6f} "
        f"tau_s={trace_avg.get('attn_ts43_tau_s_mean', 0.0):.6f} "
        f"a_norm={trace_avg.get('attn_ts50_a_norm_mean', 0.0):.6f}",
        "attn_constraints "
        f"future_nonzero={trace_avg.get('attn_future_nonzero_rate', 0.0):.6e} "
        f"row_dev_max={trace_avg.get('attn_ts50_row_dev_max', 0.0):.6e} "
        f"clip_frac={trace_avg.get('attn_ts51_clip_frac', 0.0):.6e}",
        "checks_tslif " + " ".join([f"{k}={v}" for k, v in tslif_checks.items()]),
        "checks_attn " + " ".join([f"{k}={v}" for k, v in attn_checks.items()]),
        "-" * 72,
    ]
    with path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _project_beta_product(beta1: torch.Tensor, beta2: torch.Tensor, max_prod: torch.Tensor) -> None:
    """
    Enforce beta1*beta2 <= max_prod via in-place projection.
    """
    cur = beta1 * beta2
    if (cur <= max_prod).item():
        return

    # If beta1 is too small, set a minimal magnitude to avoid unstable division.
    if torch.abs(beta1).item() < 1e-6:
        beta1.copy_(torch.tensor(0.1, device=beta1.device, dtype=beta1.dtype))

    projected_beta2 = max_prod / beta1
    beta2.copy_(projected_beta2)


def enforce_schur_projection(model: nn.Module, margin: float) -> None:
    """
    Hard projection to satisfy TS-78 margin condition:
    s = alpha1 + alpha2 + beta1*beta2
    p = alpha1*alpha2
    enforce s <= 1 + p - margin

    NOTA: si beta1.requires_grad=False (β₁=0 fijo, solucion analitica), la proyeccion
    se omite. Con β₁=0 la condicion Schur es α₁+α₂ < 1+α₁α₂ — siempre satisfecha
    para α₁,α₂ ∈ (0,1) via sigmoid. No es necesario proyectar β₂.
    """
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, TSLIF):
                # Con β₁=0 fijo (requires_grad=False): Schur satisfecha por diseno.
                # Proyectar solo si beta1 es aprendible.
                if not module.beta1.requires_grad:
                    continue
                alpha1, alpha2, _, _, _, _, _, _, _ = module.params()  # Run23: 9 valores (vth_s, vth_d)
                max_prod = 1.0 + alpha1 * alpha2 - margin - alpha1 - alpha2
                _project_beta_product(module.beta1, module.beta2, max_prod)
            elif isinstance(module, TIAAttentionHead):
                alpha1, alpha2, _, _, _, _, _, _ = module.att_params()
                max_prod = 1.0 + alpha1 * alpha2 - margin - alpha1 - alpha2
                _project_beta_product(module.beta1_att, module.beta2_att, max_prod)


def current_schur_max_violation(model: nn.Module, margin: float) -> float:
    vals: List[float] = []
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, TSLIF):
                vals.append(float(module.schur_violation(margin=margin).detach().cpu().item()))
            elif isinstance(module, TIAAttentionHead):
                vals.append(float(module.schur_violation(margin=margin).detach().cpu().item()))
    return max(vals) if vals else 0.0


def compute_binary_class_weights(y_train, mode="balanced", beta=0.9999):
    """Compute per-class weights for binary CE loss.
    Returns (w_neg, w_pos, stats_dict).
    mode="none": uniform. mode="balanced": inversely proportional to freq. mode="effective_num": Cui et al. 2019.
    """
    import numpy as _np
    y = _np.asarray(y_train).ravel()
    n_total = len(y)
    n_pos = int(y.sum())
    n_neg = n_total - n_pos
    stats = {"mode": mode, "n_pos": n_pos, "n_neg": n_neg}
    if mode == "none" or n_pos == 0 or n_neg == 0:
        return 1.0, 1.0, stats
    if mode == "effective_num":
        eff_neg = (1.0 - beta ** n_neg) / max(1.0 - beta, 1e-12)
        eff_pos = (1.0 - beta ** n_pos) / max(1.0 - beta, 1e-12)
        w_neg = 1.0 / max(eff_neg, 1e-12)
        w_pos = 1.0 / max(eff_pos, 1e-12)
        w_mean = (w_neg * n_neg + w_pos * n_pos) / n_total
        w_neg /= max(w_mean, 1e-12)
        w_pos /= max(w_mean, 1e-12)
    else:  # "balanced" (default)
        w_neg = n_total / (2.0 * n_neg)
        w_pos = n_total / (2.0 * n_pos)
    stats.update({"w_neg": w_neg, "w_pos": w_pos})
    return float(w_neg), float(w_pos), stats


EVAL_POS = -1


def fit_state_manana(m_tr, m_va):
    """Estado de ajuste sobre la prediccion de MAÑANA (ultima posicion), contra la constante.
    skill = 1 - CE/CE_constante (>0 = mejor que decir siempre la tasa de UP de train).
    Umbrales pre-registrados 2026-09-24:
      SUBAJUSTE      skill_train < 0.005          (no aprende ni en train)
      SOBREAJUSTE    skill_train >= 0.005 y skill_val < 0   (aprende train, pierde en dias nuevos)
      SOBREAJUSTE_LEVE skill_val >= 0 y (skill_train - skill_val) > 0.02
      BUEN_AJUSTE    skill_val > 0 y brecha <= 0.02
    """
    st, sv = m_tr["skill_ce"], m_va["skill_ce"]
    if st < 0.005:
        estado = "SUBAJUSTE"
    elif sv < 0:
        estado = "SOBREAJUSTE"
    elif st - sv > 0.02:
        estado = "SOBREAJUSTE_LEVE"
    else:
        estado = "BUEN_AJUSTE"
    return (f"estado={estado} skill_train={st:.4f} skill_val={sv:.4f} brecha={st - sv:.4f} "
            f"ce_train={m_tr['ce_ultima']:.4f} ce_val={m_va['ce_ultima']:.4f} "
            f"acc_train={m_tr['acc_ultima']:.4f} acc_val={m_va['acc_ultima']:.4f}")


def eval_last_position(model, loader, device, schur_margin, p_const, dump_tag=None):
    """Metricas SOLO de la ultima posicion (= prediccion real de mañana)."""
    from scipy.stats import binomtest
    model.eval()
    ps, ys = [], []
    with torch.no_grad():
        for xb, yb in loader:
            out = model(xb.to(device), schur_margin=schur_margin)
            ps.append(torch.softmax(out["y_hat"][:, EVAL_POS, :].float().cpu(), dim=-1)[:, 1].numpy())
            ys.append(yb[:, EVAL_POS, 0].numpy())
    p = np.concatenate(ps).astype(np.float64); yv = np.concatenate(ys).astype(np.float64)
    n = len(yv); pred = (p > 0.5)
    eps = 1e-7
    ce = float(-np.mean(yv * np.log(p + eps) + (1 - yv) * np.log(1 - p + eps)))
    ce_c = float(-np.mean(yv * np.log(p_const) + (1 - yv) * np.log(1 - p_const)))
    maj_cls = 1.0 if p_const >= 0.5 else 0.0
    maj = float(np.mean(yv == maj_cls))
    k = int(np.sum(pred == yv))
    conf = np.abs(p - 0.5); top = conf >= np.quantile(conf, 0.8)
    maj_v = float(max(np.mean(yv), 1 - np.mean(yv)))       # mejor constante mirando val (cota estricta)
    pv = binomtest(k, n, maj_v, alternative="greater").pvalue
    if dump_tag and os.environ.get("TIALIF_DUMP"):
        with open(os.environ["TIALIF_DUMP"], "a", encoding="utf-8") as fh:
            for i in range(n):
                fh.write(f"{dump_tag},{i},{p[i]:.6f},{int(yv[i])}\n")
    return {"n": n, "acc_ultima": k / n, "mayoria_const": maj, "mayoria_val": maj_v, "p_binom": float(pv),
            "ce_ultima": ce, "ce_const": ce_c, "skill_ce": 1 - ce / ce_c,
            "rec_up": float(np.mean(pred[yv == 1])) if np.any(yv == 1) else float("nan"),
            "rec_dn": float(np.mean(~pred[yv == 0])) if np.any(yv == 0) else float("nan"),
            "acc_top20": float(np.mean(pred[top] == yv[top])), "frac_pred_up": float(np.mean(pred))}


def train(args):
    if torch.cuda.is_available() and not args.cpu and not getattr(args, 'dml', False):
        device = torch.device("cuda")
    elif DML_AVAILABLE and not args.cpu and getattr(args, 'dml', True):
        device = torch_directml.device()
        print(f"DirectML: usando {torch_directml.device_name(0)}")
    else:
        device = torch.device("cpu")
    configure_cpu_runtime(args, device)
    if args.use_numba and NUMBA_AVAILABLE:
        warmup_numba_kernels(args.seq_len)
        print("Numba warmup: kernels compilados.")

    base_dir = Path(__file__).resolve().parent
    csv_path = base_dir / args.csv
    ensure_data(csv_path=csv_path, refresh=args.refresh_data, end_date=args.end_date)

    df = pd.read_csv(csv_path)
    if "close" not in df.columns:
        raise ValueError("CSV must contain 'close' column")

    if args.seed is not None:
        import random as _random
        _random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
        print(f"  [SEED] {args.seed}")
    x, y = build_dataset_fast(df, seq_len=args.seq_len, use_numba=args.use_numba, task=args.task,
                              train_ratio=args.train_ratio, label=args.label, roll_win=args.roll_norm,
                              tf_csv=(str(base_dir / args.tf_features) if args.tf_features else None),
                              horizon=args.horizon)
    global SHIFT_FUTURE
    SHIFT_FUTURE = bool(args.shift_future)
    global EVAL_POS
    EVAL_POS = int(args.eval_pos)
    print(f"  [HORIZON] etiqueta = retorno de p+{args.horizon} | shift_future={SHIFT_FUTURE} | eval_pos={args.eval_pos}")
    if args.use_numba and not NUMBA_AVAILABLE:
        print("Numba no esta instalado; se usa ruta NumPy estandar.")

    n_features = x.shape[2]  # 5 (multi-canal) o 1 (modo legacy)
    n_total = len(x)
    n_train = int(n_total * args.train_ratio)
    n_trval = int(n_total * (1.0 - args.test_ratio)) if args.test_ratio > 0 else n_total
    x_train, x_val = x[:n_train], x[n_train:n_trval]
    y_train, y_val = y[:n_train], y[n_train:n_trval]
    x_test, y_test = x[n_trval:], y[n_trval:]
    print(f"  [SPLIT] train={n_train} val={n_trval - n_train} test={n_total - n_trval} (test solo con --eval-test)")
    x_train_n, x_val_n, y_train_n, y_val_n, x_mean, x_std, y_mean, y_std = _normalize_splits(
        x_train=x_train,
        x_val=x_val,
        y_train=y_train,
        y_val=y_val,
        use_numba=args.use_numba,
        task=args.task,
    )

    train_ds = TensorDataset(torch.from_numpy(x_train_n), torch.from_numpy(y_train_n))
    val_ds = TensorDataset(torch.from_numpy(x_val_n), torch.from_numpy(y_val_n))
    _p_const = float(y_train[:, EVAL_POS, 0].mean())    # tasa de UP de train (ultima posicion) = predictor constante

    cpu_count = os.cpu_count() or 1
    is_cpu_device = (device.type == "cpu")
    if args.num_workers >= 0:
        num_workers = args.num_workers
    else:
        num_workers = max(1, cpu_count - 1) if is_cpu_device else 0
    pin_memory = device.type == "cuda"  # DirectML no soporta pin_memory
    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    train_eval_loader = DataLoader(train_ds, shuffle=False, **loader_kwargs)
    test_loader = None
    if args.test_ratio > 0 and len(x_test) > 0:
        x_test_n = ((x_test - x_mean) / x_std).astype(np.float32)
        test_loader = DataLoader(TensorDataset(torch.from_numpy(x_test_n), torch.from_numpy(y_test.astype(np.float32))),
                                 shuffle=False, **loader_kwargs)

    n_out = 2 if args.task == "classification" else 1
    cls_w_neg = 1.0
    cls_w_pos = 1.0
    cls_stats = {}
    if args.task == "classification":
        up_days = int(y_train.sum())
        total_days = y_train.size
        print(f"  [Clasificacion] UP={up_days}/{total_days} ({up_days/total_days*100:.1f}%)  DOWN={total_days-up_days}/{total_days} ({(total_days-up_days)/total_days*100:.1f}%)")
        cls_w_neg, cls_w_pos, cls_stats = compute_binary_class_weights(
            y_train=y_train,
            mode=args.class_weight_mode,
            beta=args.class_beta,
        )
        print(
            "  [ClassWeights] "
            f"mode={args.class_weight_mode} beta={args.class_beta:.6f} "
            f"w_down={cls_w_neg:.4f} w_up={cls_w_pos:.4f}"
        )
    model = TIALIFRegressor(
        input_channels=n_features,
        out_channels=n_out,
        d_model=args.d_model,
        d_ff=args.d_ff,
        n_heads=args.n_heads,
        ts_steps=args.ts_steps,
        att_steps=args.att_steps,
        c_max=args.c_max,
        g_encoder=args.g_encoder,
        seq_len=args.seq_len,
    ).to(device)
    if args.use_compile:
        dummy_x = torch.zeros((1, args.seq_len, n_features), device=device, dtype=torch.float32)
        # Orden de preferencia: inductor (necesita C++) > aot_eager (sin C++) > sin compile
        compile_backends = [
            ("inductor", dict(mode=args.compile_mode, fullgraph=False)),
            ("aot_eager", dict(backend="aot_eager", fullgraph=False)),
        ]
        compiled = False
        for backend_name, compile_kwargs in compile_backends:
            try:
                base_model = model
                model = torch.compile(model, **compile_kwargs)
                with torch.no_grad():
                    _ = model(dummy_x, schur_margin=args.schur_margin)
                print(f"torch.compile activado: backend={backend_name}")
                compiled = True
                break
            except Exception as exc:
                model = base_model
                short = str(exc).split('\n')[0][:120]
                print(f"  [{backend_name}] no disponible: {short}")
        if not compiled:
            print("torch.compile: ningún backend disponible, se continua sin compile.")

    # Sin weight_decay: permite que Q, K representen patrones fuertes
    # (sim_norm robusto). El tau_d se controla directamente con ud_max=1.5
    # en TIAAttentionHead (no necesitamos regularizacion de pesos para esto).
    if args.weight_decay > 0:
        # TL-5 (Henkes 2022: AdamW wd 0.01). Regla TIA-LIF 1: w_q/w_k SIN weight decay (WD>0 mata Q).
        _no_wd = [p_ for n_, p_ in model.named_parameters() if ('w_q' in n_ or 'w_k' in n_)]
        _wd = [p_ for n_, p_ in model.named_parameters() if not ('w_q' in n_ or 'w_k' in n_)]
        optimizer = torch.optim.AdamW([{'params': _wd, 'weight_decay': args.weight_decay},
                                       {'params': _no_wd, 'weight_decay': 0.0}], lr=args.lr)
        print(f"  [WD] AdamW wd={args.weight_decay} en {len(_wd)} tensores; w_q/w_k sin wd ({len(_no_wd)} tensores)")
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    # Scheduler: reduce LR cuando val_mse no mejora en `patience` epochs
    # Factor 0.5 = divide LR a la mitad. min_lr = evita que LR llegue a 0.
    # NO toca ninguna ecuacion TIA-LIF — es mecanica pura del optimizador.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=25, min_lr=1e-6
    )

    cls_w_neg_t = torch.tensor(cls_w_neg, device=device, dtype=torch.float32)
    cls_w_pos_t = torch.tensor(cls_w_pos, device=device, dtype=torch.float32)

    best_val = float("-inf") if args.task == "classification" else float("inf")
    best_state = None
    best_threshold = 0.5
    collect_checks = True
    trace_path = base_dir / args.trace_file
    math_report_path = base_dir / args.math_report_file

    # ── SQLite training logger (3FN) ─────────────────────────────────────────
    _db_path = base_dir / args.db
    class _NoLog:   # AUDITORIA: no escribir en la DB historica de TIA-LIF
        def __getattr__(self, _n):
            return lambda *a, **k: -1
    _logger  = _NoLog()
    _run_id  = -1
    print(f"  [DB] Training log: {_db_path}  run_id={_run_id}")
    # ─────────────────────────────────────────────────────────────────────────

    if args.trace:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        if trace_path.exists():
            trace_path.unlink()
    if args.trace:
        math_report_path.parent.mkdir(parents=True, exist_ok=True)
        if math_report_path.exists():
            math_report_path.unlink()

    for epoch in range(1, args.epochs + 1):
        _epoch_start = time.perf_counter()  # cronometro de pared del epoch completo
        model.train()
        train_total = 0.0
        train_mse = 0.0
        trace_sum: Dict[str, float] = {}
        trace_batches = 0

        for xb, yb in train_loader:
            # non_blocking solo en CUDA (DirectML no lo soporta correctamente)
            nb = (device.type == "cuda")
            xb = xb.to(device, non_blocking=nb)
            yb = yb.to(device, non_blocking=nb)

            # set_to_none=False: necesario para DirectML (evita inference tensor en re-alloc)
            optimizer.zero_grad(set_to_none=device.type == "cuda")
            out = model(xb, schur_margin=args.schur_margin)

            if args.task == "classification":
                # Run30 [CP-R6]: CE principal + aux CE en cabeza attn (sin detach, λ=0.1).
                # Diagnostico Run29: Focal Loss empeoro val_mse (0.690 vs 0.678). REVERTIDO A CE.
                # La Focal Loss no resolvio el bottleneck porque el modelo sigue prediciendo DOWN.
                # Fix dual-head (Codex gpt-5.3): dos cabezas independientes con gradiente directo.
                #   l_mse = CE(logit_s + logit_att, y)      <- loss principal sobre logits combinados
                #   l_att = CE(logit_att, y)                <- aux loss directo sobre cabeza attn
                #   loss = l_mse + 0.1*l_att + regularizers
                # Sin detach en l_att: el gradiente fluye hacia attn_out directamente.
                # Implementacion sin gather/scatter (DirectML OK): solo mul/add/log.
                yb_f      = yb[:, :, 0]  # [B,T] {0,1}
                log_p     = F.log_softmax(out["y_hat"], dim=-1)  # [B,T,2]
                # CE balanceada por clase para mitigar colapso a clase mayoritaria.
                ce_e = -(
                    cls_w_pos_t * log_p[:, :, 1] * yb_f
                    + cls_w_neg_t * log_p[:, :, 0] * (1.0 - yb_f)
                )  # [B,T]
                w = torch.ones(ce_e.shape[1], device=ce_e.device, dtype=ce_e.dtype)
                w[-1] = args.last_step_weight
                w = w / w.mean()
                l_mse = (ce_e * w).mean()
                # Aux loss: CE directo sobre logit_att (cabeza atencion) — sin detach
                log_p_att = F.log_softmax(out["y_hat_att"], dim=-1)  # [B,T,2]
                ce_att_e = -(
                    cls_w_pos_t * log_p_att[:, :, 1] * yb_f
                    + cls_w_neg_t * log_p_att[:, :, 0] * (1.0 - yb_f)
                )
                l_att = (ce_att_e * w).mean()  # mismos pesos temporales

                # Regularizador de dispersion de probabilidad:
                # evita p(UP) comprimida alrededor del prior (std muy baja).
                p_up_train = torch.softmax(out["y_hat"], dim=-1)[:, :, 1]
                p_mu = p_up_train.mean()
                p_std = torch.sqrt(torch.clamp((p_up_train - p_mu).pow(2).mean(), min=1e-12))
                target_std = torch.tensor(args.min_prob_std, device=p_std.device, dtype=p_std.dtype)
                l_prob_std = torch.relu(target_std - p_std).pow(2)
            else:
                # TS-77 + Huber: loss con peso mayor en el ultimo paso temporal.
                # Huber loss (Smooth L1): robusto a fat-tails extremas de BTC (kurtosis=1019).
                # delta=1.0 → gradiente maximo = 2.0 (vs 97.5 con MSE puro).
                # F.huber_loss no corre en DirectML → implementacion manual.
                # Huber(e, delta=1.0): 0.5*e^2 si |e|<=1, 1*(|e|-0.5) si |e|>1
                _abs_e = (out["y_hat"] - yb).abs()                          # [B, T, C]
                err = torch.where(_abs_e <= 1.0,
                                  0.5 * _abs_e.pow(2),
                                  _abs_e - 0.5)                             # [B, T, C]
                w = torch.ones(err.shape[1], device=err.device, dtype=err.dtype)
                w[-1] = args.last_step_weight
                w = w / w.mean()                          # re-normaliza para mantener escala del loss
                l_mse = (err * w.unsqueeze(0).unsqueeze(-1)).mean()
            l_stab, l_current = compute_regularizers(out, c_max=args.c_max)

            # Loss total Run30: CE + aux_att + regularizadores
            # TS-81 (version BTC): L = L_CE + 0.1*L_att + lambda2*L_stab + lambda3*L_current
            l_att_term = l_att if args.task == "classification" else torch.tensor(0.0, device=l_stab.device)
            l_prob_std_term = l_prob_std if args.task == "classification" else torch.tensor(0.0, device=l_stab.device)
            loss = (
                l_mse
                + 0.1 * l_att_term
                + args.lambda2 * l_stab
                + args.lambda3 * l_current
                + args.lambda_prob_std * l_prob_std_term
            )

            loss.backward()
            # max_norm=0.5: mas conservador que 1.0 para proteger la dendrita del FFN
            # cuando el decoder profundo + last_step_weight amplifican gradientes.
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()
            enforce_schur_projection(model, margin=args.schur_margin)

            train_total += loss.item() * xb.size(0)
            train_mse += l_mse.item() * xb.size(0)
            if collect_checks:
                batch_trace = to_float_metrics(out["trace"])
                schur_max = current_schur_max_violation(model, margin=args.schur_margin)
                batch_trace.update(
                    {
                        "loss_total": float(loss.detach().cpu().item()),
                        "loss_mse": float(l_mse.detach().cpu().item()),
                        "loss_stab": float(l_stab.detach().cpu().item()),
                        "loss_current": float(l_current.detach().cpu().item()),
                        "loss_prob_std": float(l_prob_std_term.detach().cpu().item()),
                        "schur_max_violation": schur_max,
                    }
                )
                merge_metric_sums(trace_sum, batch_trace)
                trace_batches += 1

        train_total /= len(train_ds)
        train_mse /= len(train_ds)

        model.eval()
        val_mse = 0.0
        val_acc_sum = 0.0
        val_acc_total = 0
        _aud_last_ok = 0.0; _aud_last_n = 0; _aud_rest_ok = 0.0; _aud_rest_n = 0; _aud_last_up = 0
        # Run29: metricas per-clase para diagnosticar UP recall (clase minoritaria)
        val_up_correct = 0; val_up_total = 0
        val_dn_correct = 0; val_dn_total = 0
        # inference_mode causa problemas en DirectML; usar no_grad (compatible con todos los backends)
        with torch.no_grad():
            for xb, yb in val_loader:
                nb = (device.type == "cuda")
                xb = xb.to(device, non_blocking=nb)
                yb = yb.to(device, non_blocking=nb)
                out = model(xb, schur_margin=args.schur_margin)
                if args.task == "classification":
                    # Val usa CE pura (no focal) para comparabilidad historica con runs 1-28
                    yb_f = yb[:, :, 0]                         # [B, T] float {0,1}
                    log_p = F.log_softmax(out["y_hat"], dim=-1) # [B, T, 2]
                    ce_e = -(log_p[:, :, 1] * yb_f + log_p[:, :, 0] * (1.0 - yb_f))
                    val_mse += ce_e.mean().item() * xb.size(0)
                    preds   = out["y_hat"].argmax(dim=-1)       # [B, T]
                    yb_long = yb_f.long()                       # [B, T]
                    val_acc_sum   += (preds == yb_long).float().sum().item()
                    val_acc_total += yb_long.numel()
                    _aud_last_ok += (preds[:, -1] == yb_long[:, -1]).float().sum().item()
                    _aud_last_n  += yb_long.shape[0]
                    _aud_last_up += int(yb_long[:, -1].sum().item())
                    _aud_rest_ok += (preds[:, :-1] == yb_long[:, :-1]).float().sum().item()
                    _aud_rest_n  += yb_long[:, :-1].numel()
                    # Per-clase: UP=1, DOWN=0
                    up_mask = (yb_long == 1)
                    dn_mask = (yb_long == 0)
                    val_up_correct += (preds[up_mask] == 1).float().sum().item()
                    val_up_total   += up_mask.float().sum().item()
                    val_dn_correct += (preds[dn_mask] == 0).float().sum().item()
                    val_dn_total   += dn_mask.float().sum().item()
                else:
                    mse = F.mse_loss(out["y_hat"], yb)
                    val_mse += mse.item() * xb.size(0)

        val_mse /= max(1, len(val_ds))
        val_acc = val_acc_sum / max(1, val_acc_total) if args.task == "classification" else -1.0
        if args.task == "classification":
            _maj = max(_aud_last_up, _aud_last_n - _aud_last_up) / max(1, _aud_last_n)
            _m = eval_last_position(model, val_loader, device, args.schur_margin, _p_const,
                                    dump_tag=f"val_ep{epoch}")
            _mtr = eval_last_position(model, train_eval_loader, device, args.schur_margin, _p_const)
            print(f"[FIT] ep={epoch} " + fit_state_manana(_mtr, _m), flush=True)
            print(f"[EVAL] ep={epoch} split=val " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                                        for k, v in _m.items()), flush=True)
            print(f"[AUDIT] ep={epoch} version=2026-04-06-SIN-FUGA acc_todas={val_acc:.4f} "
                  f"acc_ultima={_aud_last_ok / max(1, _aud_last_n):.4f} "
                  f"acc_resto={_aud_rest_ok / max(1, _aud_rest_n):.4f} n_ultima={_aud_last_n} "
                  f"mayoria_ultima={_maj:.4f}", flush=True)
        # Run29: UP recall y DOWN recall para diagnostico de Focal Loss
        val_up_recall = val_up_correct / max(1.0, val_up_total)
        val_dn_recall = val_dn_correct / max(1.0, val_dn_total)

        # Scheduler paso: ajusta LR segun val_loss (CE para clasificacion, MSE para regresion)
        lr_before = optimizer.param_groups[0]["lr"]
        scheduler.step(val_mse)
        lr_after = optimizer.param_groups[0]["lr"]
        if lr_after < lr_before:
            metric_name = "ce_val" if args.task == "classification" else "val_mse"
            print(f"  [Scheduler] LR reducido: {lr_before:.2e} -> {lr_after:.2e}  ({metric_name} no mejoro en {scheduler.patience} epochs)")

        # Mejor modelo: maximiza accuracy (clasificacion) o minimiza MSE (regresion)
        improved = (val_acc > best_val) if args.task == "classification" else (val_mse < best_val)
        if improved:
            best_val = val_acc if args.task == "classification" else val_mse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if collect_checks:
            trace_avg = average_metric_sums(trace_sum, trace_batches)
            trace_avg["schur_max_violation"] = current_schur_max_violation(model, margin=args.schur_margin)
            check_pack = evaluate_math_checks(trace_avg, attn_content_min=args.attn_content_min)
            checks = check_pack["overall_checks"]
            checks_passed = sum(1 for v in checks.values() if v)
            checks_total = len(checks)

            # CONSOLA: siempre activo — muestra estado matematico completo por epoch
            print_math_console(
                epoch=epoch,
                epochs=args.epochs,
                train_total=train_total,
                train_mse=train_mse,
                val_mse=val_mse,
                trace_avg=trace_avg,
                checks=check_pack,
                val_acc=val_acc,
            )
            # Run35 [H-K + H-OSC]: imprimir normas de cabezas + estado del gate temporal
            if args.task == "classification":
                att_norm  = trace_avg.get("logit_att_norm",  float("nan"))
                skip_norm = trace_avg.get("logit_skip_norm", float("nan"))
                gt_mean   = trace_avg.get("gt_mean", float("nan"))
                gt_std    = trace_avg.get("gt_std",  float("nan"))
                gt_min    = trace_avg.get("gt_min",  float("nan"))
                gt_max    = trace_avg.get("gt_max",  float("nan"))
                dominant  = 'skip' if skip_norm > att_norm else 'att'
                print(f"  [R35 K10]  UP={val_up_recall*100:.1f}%  DN={val_dn_recall*100:.1f}%  "
                      f"att={att_norm:.4f}  skip={skip_norm:.4f}  dom={dominant}  "
                      f"gt=[{gt_min:.3f},{gt_max:.3f}] mu={gt_mean:.3f} s={gt_std:.3f}")

            # ── Persistir epoch en SQLite (3FN) ──────────────────────────────
            _logger.log_epoch(
                run_id=_run_id,
                epoch=epoch,
                train_total=train_total,
                train_mse=train_mse,
                val_mse=val_mse,
                learning_rate=optimizer.param_groups[0]["lr"],
                trace_avg=trace_avg,
                check_pack=check_pack,
                epoch_duration_sec=time.perf_counter() - _epoch_start,
            )
            # ─────────────────────────────────────────────────────────────────

            if args.trace:
                row = {"epoch": epoch, "train_total": train_total, "train_mse": train_mse, "val_mse": val_mse}
                row.update(trace_avg)
                row.update(checks)
                row["checks_passed"] = checks_passed
                row["checks_total"] = checks_total
                row["checks_tslif_pct"] = check_pack["tslif_pct"]
                row["checks_attn_pct"] = check_pack["attn_pct"]
                row["checks_overall_pct"] = check_pack["overall_pct"]
                with trace_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                append_math_report(
                    path=math_report_path,
                    epoch=epoch,
                    train_total=train_total,
                    train_mse=train_mse,
                    val_mse=val_mse,
                    trace_avg=trace_avg,
                    checks=check_pack,
                )

            if args.strict_math_stop:
                critical_keys = [
                    "attn_causal_future_zero",
                    "attn_ts50_row_norm",
                    "attn_score_finite",
                    "attn_anorm_finite",
                    "attn_content_active",
                    "schur_stable",
                ]
                failed = [k for k in critical_keys if not checks.get(k, False)]
                if failed:
                    raise RuntimeError(
                        f"Strict math stop triggered at epoch {epoch:03d}. Failed checks: {', '.join(failed)}"
                    )

    if best_state is not None:
        model.load_state_dict(best_state)

    model_path = base_dir / args.model_out
    torch.save(
        {
            "state_dict": model.state_dict(),
            "x_mean": float(x_mean),
            "x_std": float(x_std),
            "y_mean": float(y_mean),
            "y_std": float(y_std),
            "seq_len": args.seq_len,
            "d_model": args.d_model,
            "d_ff": args.d_ff,
            "n_heads": args.n_heads,
            "ts_steps": args.ts_steps,
            "att_steps": args.att_steps,
            "lambda2": args.lambda2,
            "lambda3": args.lambda3,
            "schur_margin": args.schur_margin,
            "c_max": args.c_max,
            "g_encoder": args.g_encoder,
            "max_surrogate": "lse_temp_0.1",
            "task": args.task,
            "out_channels": n_out,
        },
        model_path,
    )

    model.eval()
    last_x = ((x[-1:] - x_mean) / x_std).astype(np.float32)
    last_close = float(df["close"].iloc[-1])
    with torch.no_grad():
        out = model(torch.from_numpy(last_x).to(device), schur_margin=args.schur_margin)
        if args.task == "classification":
            logits = out["y_hat_next"].cpu()        # [1, 2]
            probs = torch.softmax(logits, dim=-1)[0]
            pred_dir = int(probs.argmax().item())   # 0=DOWN, 1=UP
            pred_prob = float(probs.max().item())
        else:
            pred_next_n = out["y_hat_next"].cpu().numpy()[0, 0]

    if getattr(args, "eval_test", False) and test_loader is not None:
        _mt = eval_last_position(model, test_loader, device, args.schur_margin, _p_const, dump_tag="test_final")
        print("[EVAL] split=TEST " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                              for k, v in _mt.items()), flush=True)
    # ── Cerrar sesión en SQLite ──────────────────────────────────────────────
    _logger.end_run(_run_id)
    _logger.close()
    # ─────────────────────────────────────────────────────────────────────────

    print(f"Model saved: {model_path}")
    if args.task == "classification":
        print(f"Best val accuracy: {best_val:.4f} ({best_val*100:.2f}%)")
    else:
        print(f"Best val MSE: {best_val:.6f}")
    print(f"Training DB:  {_db_path}  (run_id={_run_id})")
    print(f"Last close: {last_close:.2f}")
    if args.task == "classification":
        direction_str = "SUBE (UP)" if pred_dir == 1 else "BAJA (DOWN)"
        print(f"Predicted next-day direction: {direction_str}  ({pred_prob*100:.1f}% confianza)")
    else:
        pred_return = pred_next_n * y_std + y_mean
        next_close = last_close * (1.0 + pred_return)
        print(f"Predicted next-day return: {pred_return:.6f}")
        print(f"Predicted next-day close: {next_close:.2f}")
    if args.trace:
        print(f"Trace log saved: {trace_path}")
        print(f"Math report saved: {math_report_path}")


# ══════════════════════════════════════════════════════════════════════════════
# WALK-FORWARD CROSS-VALIDATION
# Capa de evaluacion EXTERNA al modelo — no toca ningun parametro ni ecuacion
# TS-LIF (TS-1..TS-91). Solo cambia que fechas van a train y que fechas a val.
# ══════════════════════════════════════════════════════════════════════════════

def walk_forward_splits(n_total: int, n_folds: int = 5, init_ratio: float = 0.6) -> List[Tuple[int, int]]:
    """
    Genera pares (train_end, val_end) para walk-forward CV.
      train: [0 : train_end]        — todo el pasado disponible
      val:   [train_end : val_end]  — bloque siguiente sin solapamiento
    El entrenamiento crece en cada fold; la ventana de val no se solapa.
    No modifica ningun parametro ni ecuacion del modelo TIA-LIF.
    """
    init_n = int(n_total * init_ratio)
    remaining = n_total - init_n
    step = max(1, remaining // n_folds)
    splits = []
    for i in range(n_folds):
        train_end = init_n + i * step
        val_end   = min(train_end + step, n_total)
        if train_end >= n_total - 1:
            break
        splits.append((train_end, val_end))
    return splits


def cross_validate(args) -> List[dict]:
    """
    Walk-forward cross-validation para TIA-LIF BTC.

    Por cada fold:
      1. Particiona x, y en train/val con indices temporales (sin solapamiento).
      2. Normaliza con stats SOLO del train de ese fold (sin fuga).
      3. Crea un modelo TIA-LIF FRESCO (pesos aleatorios independientes).
      4. Entrena cv_epochs epocas con el mismo loop de train().
      5. Reporta best_val_mse del fold.

    Al final imprime media +- std de val_mse sobre todos los folds.
    Ningun fundamento matematico TS-LIF se modifica — el modelo es identico
    al de train() en cada fold.
    """
    # ── Device (una sola vez) ─────────────────────────────────────────────
    if torch.cuda.is_available() and not args.cpu and not getattr(args, 'dml', False):
        device = torch.device("cuda")
    elif DML_AVAILABLE and not args.cpu and getattr(args, 'dml', True):
        device = torch_directml.device()
    else:
        device = torch.device("cpu")
    configure_cpu_runtime(args, device)

    # ── Datos (una sola vez) ──────────────────────────────────────────────
    base_dir = Path(__file__).resolve().parent
    csv_path  = base_dir / args.csv
    ensure_data(csv_path=csv_path, refresh=args.refresh_data, end_date=args.end_date)
    df = pd.read_csv(csv_path)
    if "close" not in df.columns:
        raise ValueError("CSV must contain 'close' column")
    x, y = build_dataset_fast(df, seq_len=args.seq_len, use_numba=args.use_numba)
    n_total = len(x)

    splits = walk_forward_splits(n_total, n_folds=args.cv_folds, init_ratio=args.cv_init_ratio)
    if not splits:
        print("[CV] No hay suficientes datos para generar folds con los parametros dados.")
        return []

    # Mostrar plan de CV antes de empezar
    print(f"\n{'='*72}")
    print(f"  WALK-FORWARD CV — TIA-LIF BTC")
    print(f"  Total muestras: {n_total}  |  Folds: {len(splits)}  |  Epocas/fold: {args.cv_epochs}")
    print(f"  Init ratio: {args.cv_init_ratio:.0%}  |  Step por fold: ~{splits[0][1]-splits[0][0]} muestras")
    print(f"{'='*72}")
    for i, (te, ve) in enumerate(splits):
        print(f"  Fold {i+1}: train=[0:{te}] ({te} dias)  val=[{te}:{ve}] ({ve-te} dias)")
    print(f"{'='*72}\n")

    fold_results = []

    for fold_idx, (train_end, val_end) in enumerate(splits):
        n_train_fold = train_end
        n_val_fold   = val_end - train_end

        print(f"\n{'='*72}")
        print(f"  FOLD {fold_idx + 1}/{len(splits)}")
        print(f"  Train: [0:{train_end}] ({n_train_fold} muestras)")
        print(f"  Val:   [{train_end}:{val_end}] ({n_val_fold} muestras)")
        print(f"{'='*72}")

        x_train, x_val = x[:train_end], x[train_end:val_end]
        y_train, y_val = y[:train_end], y[train_end:val_end]

        if len(x_train) < 2 or len(x_val) < 2:
            print(f"  [CV] Fold {fold_idx + 1}: datos insuficientes, saltando.")
            continue

        # Normalizar con stats SOLO del train de este fold (sin fuga temporal)
        x_train_n, x_val_n, y_train_n, y_val_n, x_mean, x_std, y_mean, y_std = _normalize_splits(
            x_train=x_train, x_val=x_val,
            y_train=y_train, y_val=y_val,
            use_numba=args.use_numba,
        )

        # DataLoaders
        cpu_count  = os.cpu_count() or 1
        num_workers = max(1, cpu_count - 1) if device.type == "cpu" else 0
        pin_memory  = (device.type == "cuda")
        loader_kw   = {"batch_size": args.batch_size, "num_workers": num_workers, "pin_memory": pin_memory}
        if num_workers > 0:
            loader_kw["persistent_workers"] = True
            loader_kw["prefetch_factor"]    = 2
        train_ds     = TensorDataset(torch.from_numpy(x_train_n), torch.from_numpy(y_train_n))
        val_ds       = TensorDataset(torch.from_numpy(x_val_n),   torch.from_numpy(y_val_n))
        train_loader = DataLoader(train_ds, shuffle=True,  **loader_kw)
        val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kw)

        # Modelo FRESCO por fold — pesos independientes, misma arquitectura TIA-LIF
        n_features_cv = x.shape[2]
        model = TIALIFRegressor(
            input_channels=n_features_cv,
            out_channels=1,
            d_model=args.d_model, d_ff=args.d_ff,
            n_heads=args.n_heads, ts_steps=args.ts_steps,
            att_steps=args.att_steps, c_max=args.c_max,
            g_encoder=args.g_encoder,
            seq_len=args.seq_len,
        ).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=25, min_lr=1e-6
        )

        best_val   = float("inf")
        n_epochs   = args.cv_epochs

        for epoch in range(1, n_epochs + 1):
            # ── Train ────────────────────────────────────────────────────
            model.train()
            for xb, yb in train_loader:
                nb = (device.type == "cuda")
                xb = xb.to(device, non_blocking=nb)
                yb = yb.to(device, non_blocking=nb)
                optimizer.zero_grad(set_to_none=device.type == "cuda")
                out = model(xb, schur_margin=args.schur_margin)
                _abs_e = (out["y_hat"] - yb).abs()
                err = torch.where(_abs_e <= 1.0, 0.5 * _abs_e.pow(2), _abs_e - 0.5)
                w   = torch.ones(err.shape[1], device=err.device, dtype=err.dtype)
                w[-1] = args.last_step_weight
                w = w / w.mean()
                l_mse = (err * w.unsqueeze(0).unsqueeze(-1)).mean()
                l_stab, l_current = compute_regularizers(out, c_max=args.c_max)
                loss = l_mse + args.lambda2 * l_stab + args.lambda3 * l_current  # TS-81
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
                optimizer.step()
                enforce_schur_projection(model, margin=args.schur_margin)

            # ── Val ──────────────────────────────────────────────────────
            model.eval()
            val_mse_e = 0.0
            with torch.no_grad():
                for xb, yb in val_loader:
                    nb = (device.type == "cuda")
                    xb = xb.to(device, non_blocking=nb)
                    yb = yb.to(device, non_blocking=nb)
                    out = model(xb, schur_margin=args.schur_margin)
                    val_mse_e += F.mse_loss(out["y_hat"], yb).item() * xb.size(0)
            val_mse_e /= max(1, len(val_ds))
            scheduler.step(val_mse_e)
            if val_mse_e < best_val:
                best_val = val_mse_e

            # Progreso cada 10 epocas y al final
            if epoch % 10 == 0 or epoch == n_epochs:
                print(f"  Fold {fold_idx+1}  Epoch {epoch:03d}/{n_epochs}"
                      f"  val_mse={val_mse_e:.5f}  best={best_val:.5f}")

        fold_results.append({
            "fold":          fold_idx + 1,
            "train_samples": n_train_fold,
            "val_samples":   n_val_fold,
            "best_val_mse":  best_val,
        })
        print(f"  >> Fold {fold_idx + 1} completado — best val_mse: {best_val:.6f}")

    # ── Reporte final ─────────────────────────────────────────────────────
    if fold_results:
        mse_vals = [r["best_val_mse"] for r in fold_results]
        print(f"\n{'='*72}")
        print(f"  WALK-FORWARD CV — RESULTADOS FINALES")
        print(f"  {'Fold':>5}  {'Train':>8}  {'Val':>6}  {'best_val_mse':>14}")
        print(f"  {'-'*42}")
        for r in fold_results:
            print(f"  {r['fold']:>5}  {r['train_samples']:>8}  {r['val_samples']:>6}  {r['best_val_mse']:>14.6f}")
        print(f"  {'-'*42}")
        print(f"  {'Media':>5}  {'':>8}  {'':>6}  {np.mean(mse_vals):>14.6f}")
        print(f"  {'Std':>5}  {'':>8}  {'':>6}  {np.std(mse_vals):>14.6f}")
        print(f"  {'Min':>5}  {'':>8}  {'':>6}  {np.min(mse_vals):>14.6f}")
        print(f"  {'Max':>5}  {'':>8}  {'':>6}  {np.max(mse_vals):>14.6f}")
        print(f"{'='*72}")

    return fold_results


def eval_from_db(args) -> None:
    """
    Modo --eval: lee la DB SQLite y muestra todas las metricas del run seleccionado.
    No requiere GPU. No entrena. Solo consultas SQL.
    Uso:
      python tia_lif_btc_model.py --eval              # run mas reciente
      python tia_lif_btc_model.py --eval --run-id 8   # run especifico
      python tia_lif_btc_model.py --eval --eval-all   # resumen de todos los runs
    """
    import sqlite3 as _sql
    base_dir = Path(__file__).resolve().parent
    db_path = base_dir / args.db
    if not db_path.exists():
        print(f"[ERROR] DB no encontrada: {db_path}")
        return

    con = _sql.connect(db_path)
    con.row_factory = _sql.Row
    SEP = "=" * 72
    sep = "-" * 72

    def q(sql, p=()):
        return [dict(r) for r in con.execute(sql, p).fetchall()]

    # ── Modo --eval-all: resumen de todos los runs ────────────────────────────
    if args.eval_all:
        runs = q("SELECT r.run_id, r.started_at, r.ended_at, "
                 "  h.seq_len, h.d_model, h.lr, h.epochs, h.batch_size, "
                 "  COALESCE(h.task,'regression') as task "
                 "FROM training_run r "
                 "LEFT JOIN run_hyperparams h ON r.run_id=h.run_id "
                 "ORDER BY r.run_id")
        print(SEP)
        print("  TODOS LOS RUNS EN LA DB")
        print(SEP)
        print(f"  {'run':>4}  {'task':>14}  {'seq':>5}  {'d':>5}  {'lr':>7}  "
              f"{'epochs':>6}  {'bs':>4}  {'best_val':>10}  estado")
        print(f"  {sep}")
        for r in runs:
            epocas = q("SELECT COUNT(*) as n FROM epoch_summary WHERE run_id=?", (r["run_id"],))
            n_ep = epocas[0]["n"] if epocas else 0
            vals = q("SELECT MIN(val_mse) as bv FROM epoch_summary WHERE run_id=?", (r["run_id"],))
            bv = vals[0]["bv"] if vals and vals[0]["bv"] is not None else float("nan")
            ended = "OK" if r["ended_at"] else "INCOMPLETO"
            print(f"  {r['run_id']:>4}  {r['task']:>14}  {r['seq_len'] or '?':>5}  "
                  f"{r['d_model'] or '?':>5}  {r['lr'] or '?':>7}  "
                  f"{n_ep:>6}ep  {r['batch_size'] or '?':>4}  "
                  f"{bv:>10.5f}  {ended}")
        print(SEP)
        con.close()
        return

    # ── Run especifico o el mas reciente ─────────────────────────────────────
    if args.run_id < 0:
        row = con.execute("SELECT MAX(run_id) as rid FROM training_run").fetchone()
        run_id = row["rid"]
    else:
        run_id = args.run_id

    hp_rows = q("SELECT * FROM run_hyperparams WHERE run_id=?", (run_id,))
    if not hp_rows:
        print(f"[ERROR] run_id={run_id} no encontrado en la DB")
        con.close()
        return
    hp = hp_rows[0]

    summ  = q("SELECT * FROM epoch_summary     WHERE run_id=? ORDER BY epoch", (run_id,))
    checks= q("SELECT * FROM epoch_math_checks WHERE run_id=? ORDER BY epoch", (run_id,))
    tslif = q("SELECT * FROM epoch_tslif_metrics WHERE run_id=? ORDER BY epoch", (run_id,))
    attn  = q("SELECT * FROM epoch_attn_metrics  WHERE run_id=? ORDER BY epoch", (run_id,))
    stab  = q("SELECT * FROM epoch_stability     WHERE run_id=? ORDER BY epoch", (run_id,))
    run_row = q("SELECT * FROM training_run WHERE run_id=?", (run_id,))[0]

    task = hp.get("task", "regression") or "regression"
    is_cls = (task == "classification")
    n_ep = len(summ)
    vals = [r["val_mse"] for r in summ]
    trains = [r["train_mse"] for r in summ]

    print(SEP)
    print(f"  EVALUACION TIA-LIF  run_id={run_id}  task={task}  epochs={n_ep}")
    print(f"  seq_len={hp.get('seq_len','?')}  d_model={hp.get('d_model','?')}  "
          f"lr={hp.get('lr','?')}  batch={hp.get('batch_size','?')}")
    print(f"  Inicio: {run_row['started_at']}  Fin: {run_row['ended_at'] or 'EN CURSO'}")
    print(SEP)

    # [1] Perdida y accuracy por epoca
    metric_label = "ce_train / ce_val" if is_cls else "mse_train / mse_val"
    print(f"\n[1] PERDIDA POR EPOCA ({metric_label})")
    print(sep)
    print(f"  {'ep':>4}  {'train':>9}  {'val':>9}  {'delta':>10}  {'lr':>8}  estado")
    for i, r in enumerate(summ):
        delta = r["train_mse"] - summ[i-1]["train_mse"] if i > 0 else 0.0
        if is_cls:
            baseline = 0.693
            if r["train_mse"] > baseline * 0.99:
                estado = "BASELINE (random)"
            elif delta < -0.005:
                estado = "BAJANDO (CE)"
            elif delta > 0.005:
                estado = "SUBIENDO"
            else:
                estado = "estable"
        else:
            if r["train_mse"] > 0.99:
                estado = "PLANO (trivial)"
            elif delta < -0.005:
                estado = "BAJANDO"
            elif delta > 0.005:
                estado = "SUBIENDO"
            else:
                estado = "sin cambio"
        print(f"  {r['epoch']:>4}  {r['train_mse']:>9.5f}  {r['val_mse']:>9.5f}  "
              f"{delta:>+10.5f}  {r['learning_rate']:>8.2e}  {estado}")

    if vals:
        best_val = min(vals)
        best_ep  = vals.index(best_val) + 1
        t_drop = trains[0] - trains[-1] if trains else 0
        v_drop = vals[0] - vals[-1]
        print()
        print(f"  train: inicio={trains[0]:.5f}  fin={trains[-1]:.5f}  mejora={t_drop:+.5f}")
        print(f"  val:   inicio={vals[0]:.5f}  fin={vals[-1]:.5f}  mejora={v_drop:+.5f}")
        print(f"  Mejor val: {best_val:.5f}  (epoch {best_ep})")
        if is_cls:
            # CE de 0.693 = random. Accuracy aproximada: acc ~ 1 - val_ce/ln(2) no exacta,
            # pero mejor val_ce < 0.693 indica aprendizaje.
            if best_val < 0.680:
                print(f"  DIAGNOSTICO: val_ce < 0.680 -> RED APRENDE (mejor que random)")
            elif best_val < 0.693:
                print(f"  DIAGNOSTICO: val_ce marginalmente mejor que random (0.693)")
            else:
                print(f"  DIAGNOSTICO: val_ce >= baseline random -> NO aprende aun")

    # [2] TS-LIF Neuronas
    if tslif:
        print(f"\n[2] NEURONAS TS-LIF")
        print(sep)
        print(f"  {'ep':>4}  {'embed':>8}  {'q_sd':>6}  {'q_ss':>6}  {'ff1_sd':>7}  {'ff1_ss':>7}  diagnostico")
        for r in tslif:
            diag = []
            if r["ff1_sd_rate"] == 0.0:  diag.append("FFN-dendrita MUERTA")
            if r["ff1_ss_rate"] > 0.4:   diag.append("FFN-soma SATURADA")
            if r["q_sd_rate"] < 0.01:    diag.append("Q-dendrita baja")
            print(f"  {r['epoch']:>4}  {r['embed_spike_rate']:>8.4f}  "
                  f"{r['q_sd_rate']:>6.4f}  {r['q_ss_rate']:>6.4f}  "
                  f"{r['ff1_sd_rate']:>7.4f}  {r['ff1_ss_rate']:>7.4f}  "
                  f"{'  '.join(diag) if diag else 'OK'}")

    # [3] Atencion WTA
    if attn:
        print(f"\n[3] ATENCION WTA (TS-33..51)")
        print(sep)
        print(f"  {'ep':>4}  {'sim_d':>7}  {'sim_s':>7}  {'sim_mix':>8}  "
              f"{'tau_d':>7}  {'tau_s':>7}  {'a_norm':>8}  {'clip':>8}  {'fut_nz':>8}")
        for r in attn:
            print(f"  {r['epoch']:>4}  {r['sim_d_mean']:>7.4f}  {r['sim_s_mean']:>7.4f}  "
                  f"{r['sim_mix_mean']:>8.4f}  {r['tau_d_mean']:>7.4f}  "
                  f"{r['tau_s_mean']:>7.4f}  {r['a_norm_mean']:>8.6f}  "
                  f"{r['clip_frac']:>8.2e}  {r['future_nonzero_rate']:>8.2e}")
        anorms = [r["a_norm_mean"] for r in attn]
        tau_ds = [r["tau_d_mean"] for r in attn]
        uniform_1_T = 1.0 / (hp.get("seq_len") or 64)
        wta_uniform = all(abs(a - uniform_1_T) < 1e-5 for a in anorms)
        print()
        print(f"  a_norm  rango [{min(anorms):.6f}, {max(anorms):.6f}]")
        print(f"  tau_d   rango [{min(tau_ds):.4f}, {max(tau_ds):.4f}]")
        if wta_uniform:
            print(f"  WTA: UNIFORME (a_norm=1/seq_len) — atencion no selectiva aun")
        else:
            print(f"  WTA: SELECTIVA (a_norm != 1/seq_len) — atencion aprendiendo")

    # [4] Estabilidad Schur
    if stab:
        print(f"\n[4] ESTABILIDAD SCHUR (TS-8a)")
        print(sep)
        all_ok = all(r["schur_max_violation"] == 0.0 for r in stab)
        all_lc = all(r["loss_current"] == 0.0 for r in stab)
        for r in stab:
            print(f"  ep={r['epoch']:>3}  schur_viol={r['schur_max_violation']:.2e}  "
                  f"L_stab={r['loss_stab']:.2e}  L_current={r['loss_current']:.2e}")
        print()
        print(f"  Schur TS-8a: {'SATISFECHA en todos los epochs' if all_ok else 'VIOLADA'}")
        print(f"  L_current:   {'= 0 siempre (corrientes bajo c_max)' if all_lc else 'activa'}")

    # [5] Checks matematicos
    if checks:
        print(f"\n[5] CHECKS MATEMATICOS TS-1..91")
        print(sep)
        all_100 = True
        for r in checks:
            ok = r["checks_passed"] == r["checks_total"]
            if not ok: all_100 = False
            print(f"  ep={r['epoch']:>3}  {r['checks_passed']:>2}/{r['checks_total']:<2}  "
                  f"tslif={r['tslif_pct']:.0f}%  attn={r['attn_pct']:.0f}%  "
                  f"overall={r['overall_pct']:.0f}%  "
                  f"{'OK' if ok else 'FALLO'}")
        print()
        if all_100:
            print("  Implementacion TIA-LIF 100% correcta en cada epoch.")

    # [6] Veredicto
    print(f"\n[6] VEREDICTO")
    print(SEP)
    indicadores = {}
    if trains:
        if is_cls:
            indicadores["train_ce por debajo de random (0.693)"] = trains[-1] < 0.690
            indicadores["val_ce mejoro mas de 0.01 desde epoch 1"] = (vals[0] - vals[-1]) > 0.01
        else:
            indicadores["train_mse < 0.99 (no trivial)"] = trains[-1] < 0.99
            indicadores["val_mse bajo mas de 0.005 en total"] = (vals[0] - vals[-1]) > 0.005
    if attn:
        indicadores["WTA selectiva (a_norm != 1/seq_len)"] = not wta_uniform
        indicadores["tau_d subio por encima de -0.20"] = max(tau_ds) > -0.20
        indicadores["future_nonzero=0 (causalidad OK)"] = all(r["future_nonzero_rate"] == 0.0 for r in attn)
    if stab:
        indicadores["Schur estable todos los epochs"] = all_ok
    if checks:
        indicadores["Checks matematicos 100%"] = all_100

    for desc, val in indicadores.items():
        print(f"  {'[SI]' if val else '[NO]'}  {desc}")

    aprendiendo = sum(1 for v in indicadores.values() if v)
    print()
    print(f"  Indicadores positivos: {aprendiendo}/{len(indicadores)}")
    print(SEP)
    con.close()


if __name__ == "__main__":
    _lock = None if os.environ.get("TIALIF_NO_LOCK") == "1" else SingleInstanceLock()   # smoke paralelo: TIALIF_NO_LOCK=1

    parser = argparse.ArgumentParser(description="TIA-LIF BTC strict implementation from full mathematical base")
    parser.add_argument("--csv", default="btc_usd_daily_history.csv")
    parser.add_argument("--refresh-data", action="store_true")
    parser.add_argument("--end-date", default="2026-02-24")

    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--train-ratio", type=float, default=0.85)
    parser.add_argument("--test-ratio", type=float, default=0.0,
                        help="PLAN_TIALIF_SINFUGA: fraccion final reservada como TEST (intocable). 0 = original")
    parser.add_argument("--eval-test", action="store_true", help="Evaluar el TEST al final (una sola vez)")
    parser.add_argument("--seed", type=int, default=None, help="Semilla torch/numpy/random (reproducibilidad)")
    parser.add_argument("--tf-features", default=None,
                        help="TL-4: CSV con 1W/4H cerrados (tf_features.csv de build_tf_features.py). None = sin")
    parser.add_argument("--weight-decay", type=float, default=0.0,
                        help="TL-5: AdamW weight decay (w_q/w_k excluidos). 0 = Adam original")
    parser.add_argument("--shift-future", action="store_true",
                        help="Prueba t+2: reactiva el TS-SNN shift de Run64 (canal t+1). SOLO con --horizon 2")
    parser.add_argument("--horizon", type=int, default=1, help="Etiqueta de la posicion p = retorno del dia p+horizon")
    parser.add_argument("--eval-pos", type=int, default=-1,
                        help="Posicion evaluada en [EVAL]. Con --shift-future --horizon 2 usar -2 (horizonte real 1 dia)")
    parser.add_argument("--roll-norm", type=int, default=0,
                        help="TL-2: z-score movil CAUSAL con ventana de N dias (0 = z-score global de train)")
    parser.add_argument("--label", default="mean", choices=["mean", "zero"],
                        help="mean: UP = ret > media de train (original); zero: UP = ret > 0 (objetivo)")

    parser.add_argument("--d-model", type=int, default=32)
    parser.add_argument("--d-ff", type=int, default=64)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--ts-steps", type=int, default=6)
    parser.add_argument("--att-steps", type=int, default=6)

    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--last-step-weight", type=float, default=2.0,
                        help="Peso extra del ultimo paso temporal en el loss (prediccion real del BTC futuro)")

    # Constantes oficiales BTC-regresion del documento
    parser.add_argument("--lambda2", type=float, default=0.01)
    parser.add_argument("--lambda3", type=float, default=0.001)
    parser.add_argument("--lambda-prob-std", type=float, default=0.001,
                        help="Peso del regularizador de dispersión de p(UP): penaliza std(p_UP) < min_prob_std")
    parser.add_argument("--min-prob-std", type=float, default=0.02,
                        help="Std mínima objetivo de p(UP) en train (regularizador anti-colapso al prior)")
    parser.add_argument("--schur-margin", type=float, default=0.1)
    parser.add_argument("--c-max", type=float, default=10.0)
    parser.add_argument("--g-encoder", type=float, default=1.0)
    parser.add_argument("--trace", action="store_true", help="Enable detailed per-epoch internal trace logging")
    parser.add_argument("--trace-file", default="logs/tia_lif_trace.jsonl", help="Trace output JSONL path")
    parser.add_argument("--math-report-file", default="logs/tia_lif_math_report.txt", help="Human-readable per-epoch math report")
    parser.add_argument("--db", default="logs/tia_lif_training.db",
                        help="Ruta al archivo SQLite de logs de entrenamiento normalizado (3FN)")
    parser.add_argument("--strict-math-stop", action="store_true", help="Stop training if critical math checks fail")
    parser.add_argument("--attn-content-min", type=float, default=1e-6, help="Minimum sim_mix mean to consider attention content active")
    parser.add_argument("--use-numba", action="store_true", help="Use numba to accelerate dataset window building")
    parser.add_argument("--numba-threads", type=int, default=0, help="Numba worker threads (0=all CPU cores)")
    parser.add_argument("--torch-threads", type=int, default=0, help="Torch intra-op threads on CPU (0=all cores)")
    parser.add_argument("--torch-interop-threads", type=int, default=0, help="Torch inter-op threads on CPU (0=auto)")
    parser.add_argument("--num-workers", type=int, default=-1, help="DataLoader workers (-1=auto on CPU, 0=main process)")
    parser.add_argument("--use-compile", action="store_true", help="Use torch.compile for faster training/inference")
    parser.add_argument("--compile-mode", default="reduce-overhead", choices=["default", "reduce-overhead", "max-autotune"])

    parser.add_argument("--task", default="regression", choices=["regression", "classification"],
                        help="Tipo de tarea: 'regression' (retorno continuo, Huber loss) o "
                             "'classification' (direccion UP/DOWN, CrossEntropy loss). "
                             "Con classification: out_channels=2, y binario {0,1}, sin z-score del target. "
                             "No modifica ninguna ecuacion TS-1..TS-91.")
    parser.add_argument("--class-weight-mode", default="balanced",
                        choices=["none", "balanced", "effective_num"],
                        help="Modo de pesos por clase: none=uniforme, balanced=inversamente proporcional, effective_num=Cui2019")
    parser.add_argument("--class-beta", type=float, default=0.9999,
                        help="Beta para class_weight_mode=effective_num (Cui et al. 2019)")
    parser.add_argument("--model-out", default="tia_lif_btc_model.pt")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--no-dml", dest="dml", action="store_false",
                        help="Deshabilitar DirectML y usar CPU aunque este disponible")
    parser.set_defaults(dml=True)

    # ── Walk-forward cross-validation ─────────────────────────────────────
    parser.add_argument("--cv", action="store_true",
                        help="Walk-forward cross-validation en lugar de un solo entrenamiento")
    parser.add_argument("--cv-folds", type=int, default=5,
                        help="Numero de folds para walk-forward CV (default: 5)")
    parser.add_argument("--cv-epochs", type=int, default=50,
                        help="Epocas por fold en CV, suele ser menor que --epochs (default: 50)")
    parser.add_argument("--cv-init-ratio", type=float, default=0.6,
                        help="Fraccion minima inicial de datos de train en el primer fold (default: 0.6)")

    parser.add_argument("--eval", action="store_true",
                        help="Modo evaluacion: lee la DB SQLite y muestra metricas del ultimo run. "
                             "No entrena. Usa --run-id para un run especifico.")
    parser.add_argument("--run-id", type=int, default=-1,
                        help="run_id a evaluar con --eval (-1 = el mas reciente)")
    parser.add_argument("--eval-all", action="store_true",
                        help="Con --eval: muestra resumen de TODOS los runs en la DB")

    args = parser.parse_args()
    if args.eval:
        eval_from_db(args)
    elif args.cv:
        cross_validate(args)
    else:
        train(args)
