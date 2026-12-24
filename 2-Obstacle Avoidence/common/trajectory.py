"""Perencana trajektori: profil kecepatan trapesium dan quintic.

Semua fungsi murni (tanpa simulator) sehingga bisa diuji offline.

Profil ternormalisasi s(tau), tau = t/T dalam [0, 1], s(0)=0, s(1)=1.
  - quintic   : s = 10 tau^3 - 15 tau^4 + 6 tau^5
                v_puncak = 1.875 D/T,  a_puncak = 5.7735 D/T^2
  - trapesium : fraksi akselerasi f (default 0.2)
                v_puncak = D / (T (1-f)),  a_puncak = D / (f (1-f) T^2)
Dari batas v_maks dan a_maks, durasi minimum gerak sinkron semua sendi:
  T = max_j max( kv D_j / vmax_j , sqrt( ka D_j / amax_j ) )
"""
from __future__ import annotations

import numpy as np

TRAP_F = 0.2


def profile(tau, kind: str = "trap", f: float = TRAP_F):
    tau = np.clip(np.asarray(tau, dtype=float), 0.0, 1.0)
    if kind == "quintic":
        return 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    if kind != "trap":
        raise ValueError(f"profil tidak dikenal: {kind}")
    vp = 1.0 / (1.0 - f)
    return np.where(
        tau < f,
        0.5 * vp / f * tau**2,
        np.where(tau < 1 - f, 0.5 * vp * f + vp * (tau - f), 1 - 0.5 * vp / f * (1 - tau) ** 2),
    )


def _coeffs(kind: str, f: float = TRAP_F):
    if kind == "quintic":
        return 1.875, 5.7735
    return 1.0 / (1.0 - f), 1.0 / (f * (1.0 - f))


def duration(dists, vmax, amax, kind: str = "trap", f: float = TRAP_F, t_min: float = 0.05) -> float:
    """Durasi minimum agar semua sendi (atau sumbu) tidak melampaui vmax dan amax."""
    d = np.abs(np.atleast_1d(np.asarray(dists, dtype=float)))
    vmax = np.broadcast_to(np.asarray(vmax, dtype=float), d.shape)
    amax = np.broadcast_to(np.asarray(amax, dtype=float), d.shape)
    kv, ka = _coeffs(kind, f)
    T = np.max(np.maximum(kv * d / vmax, np.sqrt(ka * d / amax)))
    return float(max(T, t_min))


def _grid(T: float, dt: float):
    n = max(int(np.ceil(T / dt - 1e-9)), 1)
    t = np.arange(n + 1) * dt
    return t, t / (n * dt)


def sample_joint(q0, q1, T: float, dt: float, kind: str = "trap"):
    """MoveJ: interpolasi ruang sendi. Mengembalikan (t, Q) dengan Q.shape = (N, dof)."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    t, tau = _grid(T, dt)
    s = profile(tau, kind)[:, None]
    return t, q0 + s * (q1 - q0)


def sample_linear(p0, p1, T: float, dt: float, kind: str = "trap"):
    """MoveL: garis lurus di ruang kartesian. Mengembalikan (t, P)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    t, tau = _grid(T, dt)
    s = profile(tau, kind)[:, None]
    return t, p0 + s * (p1 - p0)


def derivatives(t, X):
    """Kecepatan dan percepatan numerik (beda hingga) untuk grafik sendi."""
    V = np.gradient(X, t, axis=0)
    A = np.gradient(V, t, axis=0)
    return V, A
