# Ficha del modelo

Equipo Vicuña · Hackathon IA PUCP 2026. Reducción de escala espacial: del GFS (~27 km) a lo que daría WRF (3 km) en la Cordillera Blanca.

## Producto: mezcla de 11 grupos y modelo lineal de las 00 UTC (envío 0.50890)

`models/modelo.json` lista los **65 miembros** de la mezcla de 11 grupos (sección siguiente) y el campo `lineal_00`: a las **00 UTC** (19:00 de Lima) la salida es **0.5 × mezcla + 0.5 × modelo lineal** del GFS de esa misma hora; en las demás horas es la mezcla sin cambios.

| Archivo | Contenido | Origen |
|---|---|---|
| `lineal00.pt` | `W`, float32 (884 entradas, 2450 celdas, 4 variables); 34.7 MB | `train/lineal_00utc.py` (ridge sobre las 123 horas 00 UTC de `train.npz`, lambda 0.0316) |
| `estadisticas_ensamble.npz` (**no va al repo**) | además `lineal00_mu`, `lineal00_sd`, `lineal00_media` (horas 00 UTC) | `python train/generar_estadisticas.py --ensamble` (usa también `data/static.npz`) |

- **Envío del producto:** `submission_m_lineal00.csv`, 29 nov, público **0.50890**. Referencia de Kaggle: **59133404**. Anterior: 59117988 (0.50794), la mezcla sola.
- **Validación** (corte temporal): A **0.49749**, B **0.50429** (mezcla sola: 0.49670 y 0.49996). La ganancia en A (+0.0008) **no llega** a la regla del equipo (+0.001): es una excepción. El peso 0.5 se eligió mirando A y B. Los pesos publicados (también `lineal00.pt`) se ajustaron con todos los datos: no tienen validación propia. Detalle en `docs/modelo/experimentos.md`.
- **Reproducción:** `predecir()` en CPU (30 nov, Docker, torch 2.5.1+cpu, 2 CPU y 2 hilos) sobre las **646,800 filas** del envío 59133404: dif. máx en las 80,850 filas de las 00 UTC RH 0.00075, T 0.00077, U 0.00075, V 0.00075; en las otras 565,950, 0.0005 en las cuatro (límite de T50: 0.002). 264 horas de test en 242 s.

## Mezcla de 11 grupos (envío 0.50794; base del producto)

`models/modelo.json` lista **65 miembros** en 11 grupos de igual peso, 5 semillas cada uno: los 8 de la mezcla anterior (abajo), `esp40`, `atn40` y `atn96`, todos de la misma variante. Cada miembro recorta la HR a 0–100 % y la media es **por variable**: `esp40` está formado por las redes `rt40` (solo RH y T) y `uv40` (solo U y V), así que cada variable promedia 55 salidas.

| Archivos en `ensamble/` | Configuración | Origen |
|---|---|---|
| `rt40_s*`, `uv40_s*` | como `rt` y `uv`, con 40 épocas | `train/t09m_epocas_ancho.ipynb` |
| `atn40_s*` | como `atn`, con 40 épocas | `train/t09m_epocas_ancho.ipynb` |
| `atn96_s*` | como `atn`, con ancho 96 | `train/t09m_epocas_ancho.ipynb` |

- **Envío:** `submission_m_cpu.csv`, 29 nov, público **0.50794**. Referencia de Kaggle: **59117988**. Se calculó en CPU con `app/predict.predecir()` y los pesos de este manifiesto (los nuevos, de Kaggle `johancg04/vicuna-t09m-epocas-ancho` v1). El envío anterior, **59110967** (`submission_m.csv`, mismo público), usa los mismos pesos calculados en la GPU de Kaggle.
- **Validación de la mezcla** (corte temporal): A **0.49670**, B **0.49996** (mezcla de 8 grupos: 0.49366 y 0.49832). Los pesos publicados se reentrenaron con todos los datos: no tienen validación propia.
- **Normalización:** la misma de antes (todas las horas); `estadisticas_ensamble.npz` no cambia (diferencia 0.0 frente a las de los cuatro grupos nuevos).
- **Tamaño:** **144.5 MB** los 65 (144,531,935 bytes); cada archivo pesa menos de 100 MB.
- **Reproducción con `predecir()`** (29 nov, Docker, torch 2.5.1+cpu, 2 CPU): las **646,800 filas** del envío 59117988, diferencia máxima **0.0005** en RH, T, U y V (redondeo a 3 decimales). Frente al envío 59110967 (GPU) la diferencia máxima es RH 0.00292, T 0.00086, U 0.00102, V 0.00109, y RH superaba el límite de 0.002 de T50: en una muestra de 2,400 filas, los grupos sin atención difieren como máximo 0.0006 y los tres con atención hasta 0.0099 en RH (`atn40`) entre la GPU de Kaggle y la CPU; la causa en la GPU no se ha determinado. Paridad app/notebook con los 65 pesos en CPU: 0.0.
- **Tiempo y memoria** (29 nov, Intel i9-9880H, Docker, 2 CPU y 2 hilos, mediana de 5, alternando): 24 h en **26.6 y 30.1 s** con 65 miembros frente a 15.8 y 17.8 s con 45; pico 630–647 MB frente a 581–586 MB (sin Streamlit). App (`AppTest`, Open-Meteo en vivo, equipo frenado al 37–47 %): primera carga 33.3 s, 0 excepciones y 0 errores en las tres localidades, 0.06 s o menos con caché. Falta medirlo en el servidor final (T47).

## Mezcla de 8 grupos (envío 0.50506, producto anterior; historial)

`models/modelo.json` lista **45 miembros** en 8 grupos de igual peso, 5 semillas cada uno: los 6 de la mezcla de 30 (abajo), `esp` y `atn`, todos de la misma variante. Cada miembro recorta la HR a 0–100 % y la media es **por variable**: `esp` está formado por las redes `rt` (aportan solo RH y T) y `uv` (solo U y V), así que cada variable promedia 40 salidas.

| Archivos en `ensamble/` | Configuración | Origen |
|---|---|---|
| `rt_s*`, `uv_s*` | `lead` con la pérdida y el aporte solo en RH y T, o en U y V | `train/t09k_especialistas.ipynb` |
| `atn_s*` | `lead` con dos capas de atención sobre la grilla GFS (17×13) | `train/t09k_especialistas.ipynb` |

- **Envío:** `submission_k.csv`, 28 nov, público **0.50506**. Referencia de Kaggle: **59069276**. Kaggle `johancg04/vicuna-t09k-especialistas` v3.
- **Validación de la mezcla** (corte temporal): A **0.49366**, B **0.49832** (mezcla de 30: 0.49150 y 0.49631). Los pesos publicados se reentrenaron con todos los datos: no tienen validación propia.
- **Normalización:** la misma de antes (todas las horas); `estadisticas_ensamble.npz` no cambia.
- **Tamaño:** **97.6 MB** los 45 (97,619,645 bytes); la mezcla de 30 pesaba 71.7 MB.
- **Reproducción con `predecir()`** (28 nov, Docker, torch 2.5.1+cpu): las **646,800 filas** del CSV enviado, diferencia máxima RH 0.00136, T 0.00090, U 0.00094, V 0.00093 (media 0.00029 o menos); el límite de T50 es 0.002. El CSV tiene doble redondeo a 3 decimales. En la red con atención, la GPU de Kaggle difiere de la CPU hasta 0.007 en RH (grupo `atn` solo, muestra de 2,400 filas); la CPU coincide con un cálculo en doble precisión (máximo 0.00006). La causa en la GPU no se ha determinado. Paridad app/notebook con los 45 pesos en CPU: menor que 1e-5.
- **Tiempo de 24 h en CPU** (28 nov, Intel i9-9880H, Docker): limitado a 2 CPU y con el equipo frenado por temperatura (45–54 % de velocidad), 45 miembros tardan **25.0 y 21.2 s** frente a 18.6 y 14.8 s con 30, medidos en pares seguidos (mediana de 3): entre 1.34 y 1.43 veces más. No es comparable con las cifras en reposo de abajo. Pico de memoria: unos 550 MB. App (Streamlit, `AppTest`, Open-Meteo en vivo, 4 CPU, equipo frenado): primera carga 41.2 s, 0 excepciones y 0 errores en las tres localidades; con la caché llena, 0.11 s o menos. Falta medirlo en el servidor final (T47).

## Mezcla de 30 (envío 0.50332, producto del 28 nov; historial)

30 miembros, 5 semillas de cada configuración; siguen dentro de la mezcla actual. La salida es su media simple, cada uno con la HR recortada a 0–100 %.

| Archivos en `ensamble/` | Configuración | Origen |
|---|---|---|
| `r1_s*`, `r2_s*` | ronda 1, y la misma con dropout 0.1 | `train/t09b_capacidad.ipynb` |
| `lead_s*` | r2 más la hora desde el inicio del WRF (h/23) | `train/t09d_lead.ipynb` |
| `ancho96_s*` | `lead` con ancho 96 | `train/t09h_diversidad.ipynb` |
| `ep40_s*` | `lead` con 40 épocas | `train/t09h_diversidad.ipynb` |
| `unet_s*` | U-Net de ancho 48 a 3 km, con el GFS interpolado | `train/t09h_diversidad.ipynb` |

- **Envío:** `submission_mezcla30.csv`, 27 nov, público **0.50332**. Referencia de Kaggle: **59028408**.
- **Validación de la mezcla de 30** (corte temporal): A **0.49151**, B **0.49631** (mezcla de 15: 0.48808 y 0.48981). Los pesos publicados se reentrenaron con todos los datos: no tienen validación propia.
- **Normalización:** la misma de antes (todas las horas); `estadisticas_ensamble.npz` no cambia (diferencia 0.0 frente a las de `ancho96` y `ep40`).
- **Tamaño:** **71.7 MB** los 30 (71,665,680 bytes); la mezcla de 15 pesaba 24.3 MB.
- **Reproducción con `predecir()`** (28 nov, Docker, torch 2.5.1+cpu): las **646,800 filas** del CSV enviado, diferencia máxima RH 0.00095, T 0.00099, U 0.00094, V 0.00096 (el CSV es la media de seis CSV redondeados a 3 decimales). Paridad app/notebook con los 30 pesos: diferencia 0.0.
- **Tiempo de 24 h en CPU** (28 nov, Intel i9-9880H, Docker, equipo en reposo): limitado a 2 CPU, **9.8 s** con 30 miembros frente a 4.5 s con 15 (una medición cada uno); con 4 hilos, **9.5 s** (mediana de 3, entre 6.9 y 12.1) frente a 2.9 s. Pico de memoria del proceso: unos 530 MB. Con el equipo cargado o frenado por temperatura se midieron de 32 a 90 s. Falta medirlo en el servidor final (T47).
- **App** (Streamlit, `AppTest`, Open-Meteo en vivo): primera carga 11.6 s, 0 excepciones y 0 errores en las tres localidades; con la caché llena, menos de 0.1 s.

## Mezcla de 15 (envío 0.49888, producto del 26 al 28 nov; historial)

`models/modelo.json` lista **15 miembros**: los 10 del envío 58945688 (r1 y r2, abajo) y 5 de la configuración `lead` (`ensamble/lead_s0.pt` … `lead_s4.pt`): r2 más la hora desde el inicio del WRF como entrada (h/23), de `train/t09d_lead.ipynb`, Kaggle `johancg04/vicuna-t09d-lead` v1. El WRF de la competencia se reinicia cada día a las 00 UTC desde el GFS (ver `docs/modelo/experimentos.md`).

- **Envío:** `submission_mezcla15_lead.zip`, 26 nov, público **0.49888**. Referencia de Kaggle: **58975363**.
- **Validación de la mezcla de 15** (corte temporal, 5 semillas por configuración): A **0.48809**, B **0.48979** (mezcla de 10: 0.48627 y 0.48673). Los pesos publicados se reentrenaron con todos los datos: no tienen validación propia.
- **Normalización:** la misma de los 10 (todas las horas); `estadisticas_ensamble.npz` no cambia.
- **Tamaño:** 10 × 1,617,306 + 5 × 1,621,425 bytes = **24.3 MB** (los de `lead` tienen 1,621,425 bytes: un canal más de entrada).
- **Reproducción con `predecir()`** (Docker, torch 2.5.1+cpu): las **646,800 filas** del CSV enviado, diferencia máxima RH 0.00082, T 0.00086, U 0.00083, V 0.00083 (el CSV es la media de tres CSV redondeados a 3 decimales). Paridad app/notebook con los 15 pesos: diferencia 0.0.
- **Tiempo de 24 h en CPU** (Intel i9-9880H, Docker, mediana de 5): **3.9 s** con 4 hilos; **5.9 s** limitado a 2 CPU. Las 792 h de test: 131 s.

## Ensamble del envío 58945688 (mezcla de 10; historial)

**Envío:** ref. 58945688, público **0.49702** (26 nov). Es la media simple de 10 miembros, cada uno con la HR recortada a 0–100 %. Sus 10 miembros siguen dentro de la mezcla de 30.

| Archivo | Contenido |
|---|---|
| `modelo.json` | Manifiesto: envío, variante de red, configuraciones, normalización (12 números) y los 10 miembros con su SHA-256 |
| `ensamble/r1_s0.pt` … `r1_s4.pt` | Configuración r1 (ronda 1: residuo sobre el GFS crudo + decodificador profundo), semillas 0–4 |
| `ensamble/r2_s0.pt` … `r2_s4.pt` | Configuración r2: igual + dropout 0.1 (no actúa al predecir: misma red) |
| `estadisticas_ensamble.npz` (**no va al repo**) | `mu_x`, `sd_x`, `clim`, `anom_sd` con **todas** las horas de `train.npz`: `python train/generar_estadisticas.py --ensamble` |

- **Tamaño:** 1,617,306 bytes por miembro (402,452 parámetros, `state_dict` float32), **16.2 MB** los 10.
- **Origen:** `train/t09b_capacidad.ipynb`, Kaggle `johancg04/vicuna-t09b-capacidad` v2 (Tesla T4, Python 3.13.16, NumPy 2.1.3, torch 2.11.0). Los SHA-256 coinciden con la salida descargada de Kaggle (26 nov).
- **Sin validación propia:** los 10 se reentrenaron con todos los datos (18 feb – 30 jun). La validación de esa configuración, con corte temporal (A, 16–30 jun), es **0.48626** (RMSE RH 9.190, T 0.836, U 1.555, V 1.475); ver `docs/modelo/experimentos.md`.
- **Reproducción en CPU** (Docker `python:3.12-slim`, torch 2.5.1+cpu): la inferencia del propio notebook con los 10 pesos y las estadísticas generadas por el script reproduce `submission_mezcla.csv` en las **646,800 filas**, con una diferencia máxima de 0.00054 (RH), 0.00061 (T), 0.00051 (U) y 0.00051 (V). El CSV va redondeado a 3 decimales. `tests/test_ensamble.py` repite la comparación con una muestra fija de 2,400 filas (24 horas).
- **Reproducción con `predecir()`** (26 nov, `3ab30e2`, Docker, torch 2.5.1+cpu): sobre las 646,800 filas, diferencia máxima 0.00053 (RH), 0.00063 (T), 0.00051 (U) y 0.00050 (V), dentro del límite de 0.002. La paridad entre el notebook y la app con los 10 pesos da 0 en 5 muestras (`tests/test_paridad.py`).
- **Tiempo de 24 horas en CPU con el código del notebook** (Intel i9-9880H, Docker, torch 2.5.1+cpu, mediana de 7): 4 hilos: 1 modelo 0.20 s, 5 modelos 1.12 s, **10 modelos 2.60 s**. Limitado a 2 CPU y 2 hilos: 0.34 s, 1.86 s y **4.19 s**.
- **Tiempo de 24 horas en CPU con `predecir()`**, 10 modelos (26 nov, `3ab30e2`, mismo equipo y versiones, mediana de 7): **2.11 s** con 4 hilos y **4.21 s** limitado a 2 CPU y 2 hilos, con otros contenedores en marcha (carga media 6–8). En otras corridas con la máquina cargada se midieron entre 7.8 y 22 s (PR #28). Falta medirlo en el servidor final (T47).
- **Entrada y salida:** igual que la línea base, pero la red suma su corrección al GFS de la hora t interpolado a 3 km: `pred = clim[h] + (red(x, h) + (GFS_interp − clim[h]) / anom_sd) × anom_sd`.

---

# Línea base (T03)

**Estos pesos no se han enviado a Kaggle.** El score público 0.42782 es de otra corrida del mismo starter (CPU, 24 nov), cuyos pesos no son estos.

## Archivos

| Archivo | Contenido | Tamaño (bytes) | SHA-256 |
|---|---|---|---|
| `modelo.pt` | `state_dict` de `Net` (11 tensores float32), sin optimizador | 579,761 | `ae4b86b29909dd72abc29a52575487fdfd1de574b5fc1f7fdb1ae40b4801bc1c` |
| `normalizacion.json` | `mu_x` (4), `sd_x` (4), `anom_sd` (4): los 12 números de normalización | menos de 1 kB | — |
| `estadisticas.npz` (**no va al repo**; se genera) | `mu_x` (4), `sd_x` (4), `clim` (24, 70, 35, 4), `anom_sd` (4), float32 | ≈ 942,000 | — |

Los pesos pesan unos 0.6 MB, muy por debajo de los 100 MB: no hace falta un enlace externo.

Los tensores se guardaron desde GPU: para cargarlos en CPU se usa `map_location="cpu"` (lo hace `app/predict.py`).

Para cargar la línea base, `app/predict.py` necesita además un manifiesto con la variante `starter`, `estadisticas.npz` y `data/static.npz` (relieve y grillas). Los dos `.npz` no van al repo.

### Cómo obtener `estadisticas.npz`

Con `data/train.npz` descargado de Kaggle (ver `data/README.md`) y NumPy, desde la raíz del repo:

```bash
python train/generar_estadisticas.py
```

El script calcula las cuatro claves con las horas de entrenamiento y solo escribe el archivo si `mu_x`, `sd_x` y `anom_sd` coinciden con `normalizacion.json` (diferencia relativa de hasta 1e-5).

`clim` es el promedio del WRF de entrenamiento por hora UTC y celda: un **derivado de la data oficial, de licencia CC BY-NC-SA**. Por eso el archivo no se publica en el repo (los organizadores no han confirmado que se pueda). Hasta el 25 nov estuvo versionado en la rama de T03, así que sigue visible en los commits del PR #11.

## Entrada y salida

- Entrada: `(N, 3, 17, 13, 4)`, horas t-2, t-1 y t del GFS en unidades físicas, y la hora UTC de t. Fila 0 = norte. Si falta una hora previa por un hueco, se repite la hora t.
- Salida: `(N, 70, 35, 4)` en unidades físicas. Fila 0 = sur.
- Orden de las variables: RH (%), T (K), U (m/s), V (m/s).
- Punto de entrada: `predecir(Xw, horas_utc)` en `app/predict.py`.

## Arquitectura

`Net` del starter, 143,956 parámetros:

1. Dos convoluciones 3×3 (ancho 64, GELU) sobre 14 canales: 3 horas × 4 variables, más seno y coseno de la hora.
2. Interpolación a la grilla de 3 km con `grid_sample` y las coordenadas reales.
3. Se añaden el DEM normalizado (1 canal) y un mapa estático aprendido (8 canales).
4. Tres convoluciones (3×3, 3×3, 1×1) que predicen la **anomalía normalizada** respecto de la climatología de esa hora.

Predicción = `clim[hora] + anomalía × anom_sd`. Desde T10, `predecir()` recorta después la RH a 0–100 %.

## Entrenamiento

- Data: `train.npz` oficial. Entrenamiento 2599 h (18 feb – 15 jun 2024); validación 336 h (16 – 30 jun 2024). Corte temporal, sin split aleatorio.
- Normalización y climatología calculadas solo con las horas de entrenamiento.
- Pérdida MSE sobre la anomalía normalizada. AdamW (lr 2e-3, weight decay 1e-4), OneCycleLR, lote 32, 25 épocas, semilla 0 (PyTorch y NumPy).
- Se guarda la mejor época según la validación (época 21).
- Notebook: `train/t02_linea_base.ipynb`. Corrida de origen: notebook privado de Kaggle `johancg04/notebookb2a9db6afe`, versión 1, Tesla T4, Python 3.13.16, NumPy 2.1.3, PyTorch 2.11.0.
- Repetir el entrenamiento en GPU puede dar pesos ligeramente distintos.

## Validación (16 – 30 jun)

| Score | Horas | Resultado | RMSE RH (%) | RMSE T (K) | RMSE U (m/s) | RMSE V (m/s) |
|---|---|---|---|---|---|---|
| `score_local` (denominador: RMSE de la climatología) | 336 | 0.337680 | 9.921 | 0.973 | 1.719 | 1.609 |
| `score_oficial` (constantes del leaderboard; 00, 03, …, 21 UTC) | 112 | 0.440924 | 9.905 | 0.959 | 1.682 | 1.572 |

### Con el recorte de RH (T10)

25 nov, script privado de Kaggle `johancg04/vicuna-t10-verificacion`, versión 1, en CPU (Python 3.13.18, NumPy 2.1.3, PyTorch 2.11.0, pandas 2.3.3): commit `fcda094` más los cambios de T10 (aún sin commit al ejecutarse). Mismos pesos y mismas estadísticas; solo cambia el recorte.

| Score | Sin recorte | Con recorte | Diferencia | RMSE RH sin → con |
|---|---|---|---|---|
| `score_local` | 0.337680 | 0.337793 | +1.13e-4 | 9.921 → 9.914 |
| `score_oficial` | 0.440924 | 0.440981 | +5.6e-5 | 9.905 → 9.899 |

- El WRF de `train.npz` tiene la RH entre 0 y 100 %. Sin recorte, 8,038 de 823,200 valores predichos en validación pasaban de 100 (máximo 116.8) y ninguno bajaba de 0.
- T, U y V no cambian (diferencia máxima 0.0).
- La tabla de validación de arriba es la del entrenamiento, sin recorte.

## Cómo comprobar que los archivos reproducen el score

Con `modelo.pt` en `models/`, `train.npz` y `static.npz` en `data/`, y PyTorch y pandas instalados:

```bash
pytest -q -s tests/test_reproduce_score.py tests/test_paridad.py
```

El primero genera las estadísticas en una carpeta temporal, carga los pesos con `predecir()` en CPU y exige una diferencia menor que 1e-4 en ambos scores respecto de los valores con recorte de RH (tabla de T10). La paridad con pesos reales no necesita las estadísticas.

Las dos comprobaciones siguientes se hicieron con el `estadisticas.npz` que escribió el entrenamiento (SHA-256 `5ba6ef49730e7923313ab857c9cfedd263aff198de7c05cd7c58cf71e8dcb0dd`), antes de que existiera el script.

Última comprobación (25 nov, commit `abc555e`): script privado de Kaggle `johancg04/vicuna-t03-verificacion`, versión 1, en CPU (Python 3.13.18, NumPy 2.1.3, PyTorch 2.11.0, pandas 2.3.3), con `estadisticas.npz` tomado de la salida del entrenamiento. 9 pruebas pasaron.

| Score | En CPU, proceso nuevo | Entrenamiento | Diferencia |
|---|---|---|---|
| `score_local` | 0.33767968 | 0.33767968 | menor que 1e-8 |
| `score_oficial` | 0.44092408 | 0.44092415 | -6.5e-8 |

### Con las versiones del producto (`torch==2.5.1+cpu`)

25 nov, commit `7e704f1`: script privado de Kaggle `johancg04/vicuna-t03-torch251`, versión 1, en CPU. Entorno de Python 3.12.3 creado con `uv` (el Python de Kaggle es 3.13), con torch 2.5.1+cpu, NumPy 2.1.3 y pandas 2.2.3, las versiones de `requirements-app.txt`, y pytest 9.2.0.

- 9 pruebas pasaron, incluida la paridad con los pesos reales.
- `score_local` 0.33767968 (diferencia con el entrenamiento menor que 1e-8) y `score_oficial` 0.44092408 (-6.5e-8).
- En las 336 horas de validación, la diferencia máxima frente a las predicciones con torch 2.11.0 fue 0.0 en las cuatro variables.
- `predecir()` para 24 horas, con los pesos reales: 0.151 s en la CPU de Kaggle.

No se instaló Streamlit ni se probó el despliegue.

### Con las estadísticas generadas por el script

25 nov, script privado de Kaggle `johancg04/vicuna-t03-generacion`, versión 1, en CPU: commit `66c2b28` más los cambios que retiran `estadisticas.npz` del repo (aún sin commit al ejecutarse). Python 3.12.3, torch 2.5.1+cpu, NumPy 2.1.3, pandas 2.2.3.

- Suite completa: 77 pruebas pasaron, ninguna omitida.
- `train/generar_estadisticas.py` produjo las cuatro claves con diferencia máxima 0.0 frente al archivo del entrenamiento, y el mismo SHA-256.
- `score_local` 0.33767968 (diferencia 0) y `score_oficial` 0.44092408 (-6.5e-8).
- Sin el archivo generado, `predecir()` falla con un mensaje que indica cómo generarlo.

## Limitaciones

- La época se elige mirando la validación, así que los scores son algo optimistas.
- Solo se entrenó con febrero–junio; el test (julio–agosto) es plena estación seca.
- No predice lluvia, nubosidad, radiación ni ráfagas.
- En el producto la entrada es el GFS de Open-Meteo, que puede diferir del GFS del concurso; el desempeño con esa fuente no está medido aquí.
