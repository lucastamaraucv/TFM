"""Teoria RSP (plans/TEORIA_CLOUD_RSP_REVERSION_SALTOS.md): reversion de liquidez con saltos persistentes.
x = l + j,  l ~ N(0, a^2),  j = B*J,  B ~ Bernoulli(lam),  J ~ N(0, b^2);  r_{t+1}/sigma_t = -phi*l + psi_s*j + eps.
Predictor optimo (Proposicion 1, con escala a libre):
  m(x) = -phi*[(1-pi)x + pi*x*a^2/(a^2+b^2)] + psi_{s(x)}*pi*x*b^2/(a^2+b^2),   pi(x) = P(B=1 | x).
Uso como modulo; `python rsp.py prueba` ejecuta la prueba unitaria por simulacion (seccion 4 de la teoria).
"""
import sys
import numpy as np
from scipy.stats import norm


def sigma_ex_ante(r, vida=24):
    """Escala ex ante: RMS exponencial de r hasta t-1 (sin r_t). Primer valor = |r_0| para evitar division por cero."""
    a = 1 - 0.5 ** (1 / vida); s2 = np.empty(len(r)); acc = r[0] ** 2
    for i in range(len(r)):
        s2[i] = acc; acc = (1 - a) * acc + a * r[i] ** 2
    return np.sqrt(np.maximum(s2, 1e-16))


def ajustar_mezcla(x, iters=500, tol=1e-10):
    """EM para x ~ (1-lam) N(0, a^2) + lam N(0, a^2 + b^2). Devuelve (lam, a, b)."""
    v = np.var(x); lam, va, vj = 0.1, 0.6 * v, 5 * v
    for _ in range(iters):
        p1 = lam * norm.pdf(x, 0, np.sqrt(vj)); p0 = (1 - lam) * norm.pdf(x, 0, np.sqrt(va)); g = p1 / (p0 + p1 + 1e-300)
        lam_n = g.mean(); va_n = np.sum((1 - g) * x ** 2) / np.sum(1 - g); vj_n = max(np.sum(g * x ** 2) / np.sum(g), va_n * 1.0001)
        if abs(lam_n - lam) + abs(va_n - va) + abs(vj_n - vj) < tol: lam, va, vj = lam_n, va_n, vj_n; break
        lam, va, vj = lam_n, va_n, vj_n
    return float(lam), float(np.sqrt(va)), float(np.sqrt(vj - va))


def prob_salto(x, lam, a, b):
    p1 = lam * norm.pdf(x, 0, np.sqrt(a * a + b * b)); p0 = (1 - lam) * norm.pdf(x, 0, a); return p1 / (p0 + p1 + 1e-300)


def regresores(x, lam, a, b):
    pi = prob_salto(x, lam, a, b); k = a * a / (a * a + b * b)
    liq = (1 - pi) * x + pi * x * k                     # E[l | x]
    jmp = pi * x * (1 - k)                               # E[j | x]
    return np.column_stack([-liq, jmp * (x > 0), jmp * (x < 0)])


def ajustar(x, y):
    """(lam, a, b) por EM sobre x; (phi, psi+, psi-) por MCO de y = r_{t+1}/sigma_t (sin constante)."""
    lam, a, b = ajustar_mezcla(x); X = regresores(x, lam, a, b)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return {'lam': lam, 'a': a, 'b': b, 'phi': float(coef[0]), 'psi_mas': float(coef[1]), 'psi_menos': float(coef[2])}


def m(x, P):
    return regresores(x, P['lam'], P['a'], P['b']) @ np.array([P['phi'], P['psi_mas'], P['psi_menos']])


def cruce_teorico(P, signo=1):
    """|x*| del Corolario 1: pi(x*) = phi (a^2+b^2) / (b^2 (phi + psi)), resuelto numericamente."""
    psi = P['psi_mas'] if signo > 0 else P['psi_menos']; a, b = P['a'], P['b']
    if P['phi'] >= psi * b * b / (a * a): return None    # sin continuacion (phi >= psi*tau^2)
    obj = P['phi'] * (a * a + b * b) / (b * b * (P['phi'] + psi)); xs = np.linspace(0.01, 20, 20000)
    pi = prob_salto(xs, P['lam'], a, b); k = np.argmax(pi >= obj); return float(xs[k]) if pi[k] >= obj else None


def simular(n, lam, a, b, phi, psi_mas, psi_menos, ruido=1.0, semilla=0):
    rg = np.random.default_rng(semilla); l = rg.normal(0, a, n); B = rg.random(n) < lam; j = np.where(B, rg.normal(0, b, n), 0.0)
    x = l + j; psi = np.where(j > 0, psi_mas, psi_menos); y = -phi * l + psi * j + rg.normal(0, ruido, n)
    return x, y


def prueba():
    ok = True
    casos = [dict(lam=0.08, a=0.85, b=2.5, phi=0.05, psi_mas=0.04, psi_menos=-0.01),   # asimetrico, con continuacion de subidas
             dict(lam=0.08, a=0.85, b=2.5, phi=0.05, psi_mas=0.0, psi_menos=0.0)]       # contraejemplo: sin continuacion
    for c in casos:
        x, y = simular(300_000, **c, ruido=0.2, semilla=7); P = ajustar(x, y)
        err = {k: abs(P[k] - c[k]) / max(abs(c[k]), 1e-9) for k in ('lam', 'a', 'b', 'phi')}
        print('verdad', c); print('estimado', {k: round(v, 4) for k, v in P.items()}); print('error relativo', {k: round(v, 3) for k, v in err.items()})
        ok &= all(v < 0.10 for v in err.values())
        for k in ('psi_mas', 'psi_menos'): ok &= abs(P[k] - c[k]) < 0.01
        xs = np.linspace(0.01, 8, 800); mv = m(xs, c); emp = xs[1:][np.diff(np.sign(mv)) != 0]
        xt = cruce_teorico(c); print('cruce empirico de m(x) (verdad):', emp[:1], '| Corolario 1:', xt)
        if c['psi_mas'] > 0: ok &= (xt is not None and len(emp) > 0 and abs(emp[0] - xt) < 0.2)
        else: ok &= (xt is None and len(emp) == 0)
    print('PRUEBA UNITARIA RSP:', 'PASA' if ok else 'FALLA'); return ok


if __name__ == '__main__':
    if sys.argv[1:] == ['prueba']: sys.exit(0 if prueba() else 1)
