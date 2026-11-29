"""
Evaluación de las pruebas Q5 (pesos por variable), Q3 (pesos de muestra), t09k y t09l (T20). Solo NumPy.

Reglas fijadas antes de ver resultados (28 nov):
- Q5: por variable, pesos no negativos que suman 1 sobre los 6 grupos. Se ajustan en A y se miden en B, y al revés.
  Se acepta solo si gana >= +0.001 sobre la mezcla de 30 en las dos direcciones; pesos finales = media de A y B.
- Q3: se comparan +q3h, +q3mj, +q3hm y +las tres (peso igual por grupo). Se elige la de mayor media entre A y B
  y se acepta solo si gana >= +0.001 en los dos cortes.
- t09k: base = mezcla de 30, más los grupos de Q3 solo si Q3 cumple. Se comparan +esp, +atn y +las dos con la
  misma regla que Q3.
- t09l: base = mezcla de 8 grupos (mezcla de 30, esp y atn). Se comparan +atnesp, +unetesp y +las dos con la misma regla.
- t09m: base = mezcla de 8 grupos. Se comparan +esp40, +atn40, +atn96 y +las tres con la misma regla que Q3.

Uso (desde la raíz del repo, con las predicciones en la carpeta de datos):
    python train/mezclas_q3_q5.py q5 data
    python train/mezclas_q3_q5.py q3 data
    python train/mezclas_q3_q5.py k data
    python train/mezclas_q3_q5.py l data
    python train/mezclas_q3_q5.py q5 data --csv salida.csv   # además escribe el envío (solo si pasa la regla)
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from validacion import ESCALAS_OFICIALES, HORAS_EVALUADAS, horas, score

VARS = ("RH", "T", "U", "V")
UMBRAL = 0.001
CORTES = ("A", "B")
# grupo -> (predicciones de validación, clave en el npz, envío de test)
BASE = {
    "r1": ("t09e_salidas/val_{k}.npz", "r1", "t09b_salidas/submission_r1.csv"),
    "r2": ("t09e_salidas/val_{k}.npz", "r2", "t09b_salidas/submission_r2.csv"),
    "lead": ("t09e_salidas/val_{k}.npz", "lead", "t09d_salidas/submission_lead_lineal.csv"),
    "ancho96": ("t09h_salidas/val_ancho96_{k}.npz", "ens", "t09h_salidas/submission_ancho96.csv"),
    "ep40": ("t09h_salidas/val_ep40_{k}.npz", "ens", "t09h_salidas/submission_ep40.csv"),
    "unet": ("t09h_salidas/val_unet_{k}.npz", "ens", "t09h_salidas/submission_unet.csv"),
}
NUEVOS = {g: (f"t09j_salidas/val_{g}_{{k}}.npz", "ens", f"t09j_salidas/submission_{g}.csv") for g in ("q3h", "q3mj", "q3hm")}

NUEVOS_K = {g: (f"t09k_salidas/val_{g}_{{k}}.npz", "ens", f"t09k_salidas/submission_{g}.csv") for g in ("esp", "atn")}

NUEVOS_L = {g: (f"t09l_salidas/val_{g}_{{k}}.npz", "ens", f"t09l_salidas/submission_{g}.csv") for g in ("atnesp", "unetesp")}

NUEVOS_M = {g: (f"t09m_salidas/val_{g}_{{k}}.npz", "ens", f"t09m_salidas/submission_{g}.csv") for g in ("esp40", "atn40", "atn96")}


def cargar(datos, grupos):
    """Por corte: predicciones (G,N,70,35,4) y verdad (N,70,35,4), solo en las horas evaluadas."""
    tr = np.load(datos / "train.npz")
    t, Y = tr["times"].astype(str), tr["Y"]
    pos = {k: i for i, k in enumerate(t)}
    salida = {}
    for k in CORTES:
        preds, tiempos = [], None
        for ruta, clave, _ in grupos.values():
            z = np.load(datos / ruta.format(k=k))
            tz = z["times"].astype(str)
            if tiempos is None:
                tiempos = tz
            assert np.array_equal(tz, tiempos), f"tiempos distintos en {ruta.format(k=k)}"
            preds.append(z[clave][np.isin(horas(tz), HORAS_EVALUADAS)])
        ev = tiempos[np.isin(horas(tiempos), HORAS_EVALUADAS)]
        ini, fin = ("2024061600", "2024063023") if k == "A" else ("2024060100", "2024061523")
        esperadas = t[(t >= ini) & (t <= fin)]
        assert np.array_equal(tiempos, esperadas), f"el corte {k} no tiene las horas esperadas"
        salida[k] = (np.stack(preds).astype(np.float32), Y[[pos[x] for x in ev]].astype(np.float32))
    return salida


def combinar(P, W):
    """W: (G,4), peso de cada grupo en cada variable."""
    out = np.einsum("gnhwv,gv->nhwv", P, W.astype(np.float32), optimize=True)
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    return out


def medir(P, y, W):
    """Score oficial. En float32, como validacion.py en las rondas anteriores (en float64 cambia en ~5e-5)."""
    rmse = np.sqrt(((combinar(P, W) - y) ** 2).mean(axis=(0, 1, 2)))
    return score(rmse, ESCALAS_OFICIALES), rmse


def pesos_simplex(E):
    """min |E w|^2 con w >= 0 y suma 1, exacto: resuelve las condiciones KKT en cada subconjunto de columnas."""
    G = E.T @ E / len(E)
    n = len(G)
    mejor, valor = None, np.inf
    for m in range(1, n + 1):
        for s in itertools.combinations(range(n), m):
            s = list(s)
            K = np.ones((m + 1, m + 1))
            K[:m, :m] = G[np.ix_(s, s)]
            K[m, m] = 0
            w = np.linalg.solve(K, np.eye(m + 1)[m])[:m]
            if w.min() < -1e-12:
                continue
            w = np.clip(w, 0, None) / np.clip(w, 0, None).sum()
            f = w @ G[np.ix_(s, s)] @ w
            if f < valor:
                mejor, valor = np.zeros(n), f
                mejor[s] = w
    return mejor


def ajustar(P, y):
    """Pesos (G,4) ajustados por variable. Con suma 1, el error es (P - y) w."""
    return np.stack([pesos_simplex((P[..., v].astype(np.float64) - y[..., v]).reshape(len(P), -1).T) for v in range(4)], axis=1)


def iguales(n):
    return np.full((n, 4), 1 / n)


def texto(rmse):
    return " ".join(f"{v} {x:.4f}" for v, x in zip(VARS, rmse))


def prueba_q5(datos):
    C = cargar(datos, BASE)
    base = {k: medir(*C[k], iguales(len(BASE))) for k in CORTES}
    W = {k: ajustar(*C[k]) for k in CORTES}
    res = {"grupos": list(BASE), "pesos": {k: W[k].round(4).tolist() for k in CORTES}}
    for k in CORTES:
        print(f"mezcla de 30 en {k}: {base[k][0]:.5f} · {texto(base[k][1])}")
    for ajuste, medida in (("A", "B"), ("B", "A")):
        s, rmse = medir(*C[medida], W[ajuste])
        res[f"ajuste_{ajuste}_mide_{medida}"] = dict(score=s, dif=s - base[medida][0], rmse=rmse.tolist())
        print(f"ajuste {ajuste} → mide {medida}: {s:.5f} · dif {s - base[medida][0]:+.5f} · {texto(rmse)}")
    res["cumple"] = all(res[f"ajuste_{a}_mide_{m}"]["dif"] >= UMBRAL for a, m in (("A", "B"), ("B", "A")))
    final = (W["A"] + W["B"]) / 2
    res["pesos_finales"] = final.tolist()
    for etiqueta, w in (("ajustados en A", W["A"]), ("ajustados en B", W["B"]), ("finales (media)", final)):
        print(f"pesos {etiqueta}:")
        for g, fila in zip(BASE, w):
            print(f"  {g:8s} " + " ".join(f"{v} {x:.3f}" for v, x in zip(VARS, fila)))
    print("CUMPLE la regla" if res["cumple"] else "NO cumple la regla")
    return res, BASE, final


def prueba_grupos(datos, previos, nuevos, candidatas):
    """Compara la base `previos` con cada candidata (base + grupos nuevos), con peso igual por grupo."""
    grupos = {**previos, **nuevos}
    C = cargar(datos, grupos)
    nombres = list(grupos)

    def pesos_de(extra):
        usa = np.array([g in previos or g in extra for g in nombres], float)
        return np.repeat((usa / usa.sum())[:, None], 4, axis=1)

    base = {k: medir(*C[k], pesos_de(())) for k in CORTES}
    res = {"grupos_base": list(previos), "base": {k: dict(score=base[k][0], rmse=base[k][1].tolist()) for k in CORTES},
           "solos": {}, "mezclas": {}}
    for k in CORTES:
        print(f"base de {len(previos)} grupos en {k}: {base[k][0]:.5f} · {texto(base[k][1])}")
    for g in ("lead", *nuevos):
        w = np.repeat(np.array([x == g for x in nombres], float)[:, None], 4, axis=1)
        res["solos"][g] = {}
        for k in CORTES:
            s, rmse = medir(*C[k], w)
            res["solos"][g][k] = dict(score=s, rmse=rmse.tolist())
            print(f"solo {g:5s} {k}: {s:.5f} · {texto(rmse)}")
    for nombre, extra in candidatas.items():
        r = {}
        for k in CORTES:
            s, rmse = medir(*C[k], pesos_de(extra))
            r[k] = dict(score=s, dif=s - base[k][0], rmse=rmse.tolist())
            print(f"{nombre:10s} {k}: {s:.5f} · dif {s - base[k][0]:+.5f} · {texto(rmse)}")
        res["mezclas"][nombre] = r
    mejor = max(candidatas, key=lambda n: sum(res["mezclas"][n][k]["score"] for k in CORTES))
    res["mejor"] = mejor
    res["cumple"] = all(res["mezclas"][mejor][k]["dif"] >= UMBRAL for k in CORTES)
    print(f"mayor media: {mejor} ·", "CUMPLE la regla" if res["cumple"] else "NO cumple la regla")
    usados = {g: v for g, v in grupos.items() if g in previos or g in candidatas[mejor]}
    return res, usados, iguales(len(usados))


def prueba_q3(datos):
    candidatas = {"+q3h": ("q3h",), "+q3mj": ("q3mj",), "+q3hm": ("q3hm",), "+las tres": tuple(NUEVOS)}
    return prueba_grupos(datos, BASE, NUEVOS, candidatas)


def prueba_k(datos):
    """La base es la mezcla de 30, más los grupos de Q3 solo si Q3 cumple su regla."""
    print("— Q3, para fijar la base —")
    q3, usados, _ = prueba_q3(datos)
    print("— t09k —")
    candidatas = {"+esp": ("esp",), "+atn": ("atn",), "+las dos": tuple(NUEVOS_K)}
    return prueba_grupos(datos, usados if q3["cumple"] else BASE, NUEVOS_K, candidatas)


def prueba_l(datos):
    """La base es la mezcla de 8 grupos del envío 59069276."""
    candidatas = {"+atnesp": ("atnesp",), "+unetesp": ("unetesp",), "+las dos": tuple(NUEVOS_L)}
    return prueba_grupos(datos, {**BASE, **NUEVOS_K}, NUEVOS_L, candidatas)


def prueba_m(datos):
    """La base es la mezcla de 8 grupos del envío 59069276."""
    candidatas = {**{f"+{g}": (g,) for g in NUEVOS_M}, "+las tres": tuple(NUEVOS_M)}
    return prueba_grupos(datos, {**BASE, **NUEVOS_K}, NUEVOS_M, candidatas)


def escribir_envio(datos, grupos, W, destino):
    """Combina los CSV de test por grupo con los pesos W (G,4)."""
    ids, total = None, 0
    for (_, _, ruta), w in zip(grupos.values(), W):
        with open(datos / ruta) as f:
            assert f.readline().strip() == "id,RH,T,U,V", ruta
            filas = [linea.rstrip("\n").split(",") for linea in f]
        este = [x[0] for x in filas]
        if ids is None:
            ids = este
        assert este == ids, f"ids distintos en {ruta}"
        total = total + np.array([x[1:] for x in filas], float) * w
    total[:, 0] = np.clip(total[:, 0], 0, 100)
    with open(datos / "sample_submission.csv") as f:
        f.readline()
        assert [linea.split(",")[0] for linea in f] == ids, "ids distintos de sample_submission.csv"
    assert len(ids) == 646800 and np.isfinite(total).all()
    with open(destino, "w") as f:
        f.write("id,RH,T,U,V\n")
        f.writelines(f"{i},{a:.3f},{b:.3f},{c:.3f},{d:.3f}\n" for i, (a, b, c, d) in zip(ids, total))
    print(f"{destino}: {len(ids)} filas")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prueba", choices=("q5", "q3", "k", "l", "m"))
    ap.add_argument("datos", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--csv", type=Path)
    a = ap.parse_args()
    res, grupos, W = {"q5": prueba_q5, "q3": prueba_q3, "k": prueba_k, "l": prueba_l, "m": prueba_m}[a.prueba](a.datos)
    if a.json:
        a.json.write_text(json.dumps(res, indent=1))
    if a.csv:
        if not res["cumple"]:
            raise SystemExit("No cumple la regla: no se escribe el envío")
        escribir_envio(a.datos, grupos, W, a.csv)


if __name__ == "__main__":
    main()
