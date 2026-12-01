"""
Modelo lineal solo para las 00 UTC (T20). Solo NumPy; PyTorch únicamente para guardar los pesos.

El WRF se reinicia cada día a las 00 UTC desde el GFS, así que a esa hora la salida es casi una función
lineal del GFS de la misma hora. El modelo es una regresión ridge del residuo WRF - GFS interpolado a
3 km sobre TODO el campo GFS de la hora (17 x 13 x 4 = 884 entradas):

  pred = bilineal(X) + media + F @ W,    F = (X - mu) / sd / sqrt(884),    HR recortada a 0-100

mu es la media por celda y variable, sd la desviación por variable y media el residuo medio, todo
calculado solo con las horas 00 UTC de entrenamiento. La lambda (una por variable) se elige por
dejar-uno-fuera, también solo con entrenamiento. predecir() mezcla esta salida 0.5/0.5 con el ensamble
a las 00 UTC (models/modelo.json, campo "lineal_00").

Desde la raíz del repo, con data/ descargado de Kaggle:
  python train/lineal_00utc.py              # cortes temporales A y B a las 00 UTC frente al GFS interpolado
  python train/lineal_00utc.py --pesos      # ajusta con todos los días y escribe models/lineal00.pt

mu, sd y media derivan de la data de la competencia y no van al repo: las genera
`python train/generar_estadisticas.py --ensamble`.
"""
import sys
from pathlib import Path

import numpy as np

import validacion as v

RAIZ = Path(__file__).resolve().parents[1]
RUTA_TRAIN = RAIZ / "data" / "train.npz"
RUTA_STATIC = RAIZ / "data" / "static.npz"
RUTA_PESOS = RAIZ / "models" / "lineal00.pt"
LAMBDAS = 10.0 ** np.arange(-4, 2.01, 0.5)
CORTES = {"A": ("2024061600", "2024063023"), "B": ("2024060100", "2024061523")}


def bilineal(X, st):
    """(N,17,13,4) GFS -> (N,70,35,4) WRF. GFS fila 0 = norte, WRF fila 0 = sur (como align_corners=True)."""
    glat, glon = st["gfs_lats"], st["gfs_lons"]
    fy = np.clip((st["wrf_lats"] - glat[0]) / (glat[-1] - glat[0]) * (len(glat) - 1), 0, len(glat) - 1)
    fx = np.clip((st["wrf_lons"] - glon[0]) / (glon[-1] - glon[0]) * (len(glon) - 1), 0, len(glon) - 1)
    y0, x0 = np.minimum(fy.astype(int), len(glat) - 2), np.minimum(fx.astype(int), len(glon) - 2)
    wy, wx = (fy - y0)[None, :, None, None], (fx - x0)[None, None, :, None]
    a = X[:, y0] * (1 - wy) + X[:, y0 + 1] * wy
    return a[:, :, x0] * (1 - wx) + a[:, :, x0 + 1] * wx


def estadisticas(X, Y, st):
    """mu (17,13,4), sd (4,) y residuo medio (70,35,4) de las horas que se le pasen (las 00 UTC de entrenamiento)."""
    X = np.asarray(X, np.float64)
    return {"mu": X.mean(0), "sd": X.std((0, 1, 2)), "media": (np.asarray(Y, np.float32) - bilineal(X, st)).mean(0)}


def entradas(X, mu, sd):
    X = np.asarray(X, np.float64)
    return ((X - mu) / sd).reshape(len(X), -1) / np.sqrt(mu.size)


def ajustar(X, Y, st):
    """
    Ajusta con las muestras dadas. Devuelve las estadísticas, W (884, 70*35, 4) y las lambdas.
    Una lambda por variable, por dejar-uno-fuera (forma dual: hay muchas más entradas que días).
    """
    X, Y = np.asarray(X, np.float64), np.asarray(Y, np.float32)
    s = estadisticas(X, Y, st)
    F = entradas(X, s["mu"], s["sd"])
    R = Y - bilineal(X, st) - s["media"]
    n = len(X)
    w, U = np.linalg.eigh(F @ F.T)
    W, lambdas = [], []
    for i in range(4):
        r = R[..., i].reshape(n, -1)
        Ur = U.T @ r
        errores = []
        for lam in LAMBDAS:
            d = w / (w + lam)
            ajuste = U @ (d[:, None] * Ur)
            h = (U ** 2) @ d + 1 / n                      # +1/n por el intercepto
            errores.append((((r - ajuste) / (1 - h)[:, None]) ** 2).mean())
        lam = float(LAMBDAS[int(np.argmin(errores))])
        lambdas.append(lam)
        W.append(F.T @ (U @ (Ur / (w + lam)[:, None])))
    return {**s, "W": np.stack(W, -1).astype(np.float32), "lambdas": lambdas}


def predecir_lineal(m, X, st):
    X = np.asarray(X, np.float64)
    F = entradas(X, m["mu"], m["sd"])
    P = bilineal(X, st) + m["media"] + np.einsum("nf,fpv->npv", F, m["W"], optimize=True).reshape(len(X), 70, 35, 4)
    P[..., 0] = np.clip(P[..., 0], 0, 100)
    return P


def cargar_00():
    for r in (RUTA_TRAIN, RUTA_STATIC):
        if not r.exists():
            raise FileNotFoundError(f"Falta {r}: descarga la data de la competencia (ver data/README.md).")
    tr, st = np.load(RUTA_TRAIN), np.load(RUTA_STATIC)
    t = tr["times"].astype(str)
    s = v.horas(t) == 0
    return tr["X"][s], tr["Y"][s], t[s], {k: st[k] for k in st.files}


def main():
    X, Y, t, st = cargar_00()
    if "--pesos" in sys.argv[1:]:
        import torch

        m = ajustar(X, Y, st)
        torch.save({"W": torch.from_numpy(m["W"])}, RUTA_PESOS)
        print(f"{len(X)} días · lambdas {m['lambdas']} · pesos en {RUTA_PESOS}")
        return
    for nombre, (ini, fin) in CORTES.items():
        trn, val = t < ini, (t >= ini) & (t <= fin)
        m = ajustar(X[trn], Y[trn], st)
        for etiqueta, P in (("GFS interpolado", bilineal(X[val], st)), ("lineal", predecir_lineal(m, X[val], st))):
            rmse = np.sqrt(((P - Y[val]) ** 2).mean((0, 1, 2)))
            print(f"corte {nombre} · {trn.sum()} días de ajuste, {val.sum()} de validación · {etiqueta}: "
                  f"RMSE 00 UTC RH, T, U, V {np.round(rmse, 3).tolist()}")


if __name__ == "__main__":
    main()
