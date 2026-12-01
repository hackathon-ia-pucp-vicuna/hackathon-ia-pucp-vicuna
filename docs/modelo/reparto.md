# Reparto de experimentos del modelo

Meta: entrar al top 5 del público, que pide unos +0.004 de validación sobre la referencia vigente. Congelamiento del modelo: 2 dic (T47).

**Referencia vigente:** mezcla de 11 grupos, 65 modelos (envíos 59110967 y 59117988, público 0.50794), validación A 0.49670 y B 0.49996. Se actualiza aquí cuando entre un envío que la mejore en validación. El envío 59133404 (más el modelo lineal de las 00 UTC, público 0.50890) no la reemplaza hasta que el equipo apruebe la excepción.

## Cómo se trabaja
- Cada integrante corre en **su** cuenta de Kaggle y con **su** cuota de GPU. Ningún experimento se repite entre cuentas.
- Johan (johancg04) revisa los PRs y es el único que hace envíos a Kaggle, con aprobación y un tope interno de 2 por día (Kaggle permite 10). Confirmado por Johan el 28 nov.
- Entrada solo con las horas t-2, t-1 y t del GFS (`futuro = 0`) y solo la data oficial.
- Un cambio a la vez sobre r2 (ronda 2, dropout 0.1). La regla de aceptación se escribe antes de correr.
- Cribado: corte A con 3 semillas, pareado con r2; si la media sube >= 0.002, se completa B con 5 semillas. Se acepta si la media sube >= 0.003 sobre r2 y mejora en A y en B. Un miembro de ensamble se acepta si la mezcla mejora >= 0.001 en A y en B.
- Toda corrida deja su fila en `experimentos.md`, también si no funciona.

## Etiquetas del plan
| Etiqueta | Qué prueba |
|---|---|
| Q1 regularización | dropout 0.2 y 0.3, dropout espacial, ruido gaussiano en la entrada |
| Q2 supervisión auxiliar | la red también predice el WRF de t-2 y t-1; en inferencia solo se usa t |
| Q3 pesos de muestra | más peso en la pérdida a las horas que evalúa Kaggle (00, 03, ..., 21 UTC) y a mayo y junio |
| Q4 diversidad | U-Net u otra familia de red (E3) |
| Q5 combinación | pesos por variable con validación cruzada entre los cortes A y B, y especialistas de viento |
| Q6 final | ensamble final y reentrenamiento con todo el train (T24) |

## Reparto (actualizado el 28 nov)
| Experimento | Responsable | Cuenta de Kaggle | Estado | Versión | Resultado |
|---|---|---|---|---|---|
| F1 horas futuras (t+1, t+2) | Edu | eduquispeperez | descartado por regla | exp-f1 v1 (QUICK en CPU); v2 y v3 cancelados sin correr | sin métrica; no se usa |
| V1 variables derivadas del viento | Edu | eduquispeperez | descartado | exp-v1 v2 | A −0.0021, B −0.0038 frente a r2 (#46) |
| Ronda 3: r3 = r2 + weight decay 0.05 como tercer grupo del ensamble (mezcla de 15) | Johan | johancg04 | descartado | vicuna-t21-ronda3 v1 (#30) | mezcla de 15 frente a la de 10: A −0.00038, B −0.00022; no pasa la regla |
| Q1 regularización: dropout espacial 0.2 y 0.3, ruido gaussiano sigma 0.05 y 0.1 | Edu | eduquispeperez | rechazado | exp-q1 v3 (scriptVersionId 374606881); v2 cancelada tras 5 h en cola | ninguno pasa el cribado (mejor: dropout 0.2, +0.00141 frente a +0.002); la base de la plantilla no reproduce a r2 (−0.0064, issue #44). PR #35 |
| Q2 supervisión auxiliar | Edu | eduquispeperez | rechazado | exp-q2 v3 (scriptVersionId 374607386); v2 cancelada tras 5 h en cola | cribado A −0.00158 (umbral +0.002); misma base que Q1 (issue #44). PR #45 |
| Q3 pesos de muestra | Johan | johancg04 | rechazado | vicuna-t09j-pesos v1 (#53) | mezcla de 30 más q3hm: A +0.00037, B −0.00005; no pasa la regla |
| Q4 diversidad (U-Net, E3) | Johan | johancg04 | aceptado | vicuna-t09h-diversidad v1 (#43) | mezcla de 30 frente a la de 15: A +0.00343, B +0.00650; público 0.50332 |
| Q5 combinación por variable | Johan | johancg04 | rechazado | sin GPU, `train/mezclas_q3_q5.py q5` (#53) | pesos fuera de su corte: A→B −0.00278, B→A −0.00188; no pasa la regla |
| Especialistas por variable (Q5) y atención (Q4) | Johan | johancg04 | aceptado | vicuna-t09k-especialistas v3 (#53) | mezcla de 8 grupos frente a la de 30: A +0.00215, B +0.00201; público 0.50506 |
| Especialistas con atención y U-Net (Q4) | Johan | johancg04 | rechazado | vicuna-t09l-atencion-especialistas v2 (#55) | +las dos: A +0.00096, B +0.00305; no llega a +0.001 en A |
| Más épocas y más ancho (Q4) | Johan | johancg04 | aceptado | vicuna-t09m-epocas-ancho v1 | mezcla de 11 grupos frente a la de 8: A +0.00304, B +0.00164; público 0.50794 |
| Modelo lineal solo para las 00 UTC | Johan | johancg04 | por decidir (excepción a la regla) | sin GPU, `train/lineal_00utc.py` | mezcla de 11 grupos más lineal (peso 0.5): A +0.0008, B +0.0043; público 0.50890 |
| Q6 ensamble final y FULL (T24) | Johan (T24) | la de cada dueño de los pesos | 1 dic | | |

**GPU de Kaggle (26 nov):** Q1 v2 y Q2 v2 pasaron 5 horas en cola sin que Kaggle diera un motivo, con el cupo casi sin usar (0:29 de 30 h). Se cancelaron y se relanzaron desde la web. Q2 v3 quedó en cola mientras Q1 v3 corre: es un indicio de que la cuenta tiene un límite de una sesión de GPU a la vez. Por eso conviene lanzar de a un experimento por cuenta. La cuenta solo ofrece GPU T4 x2 y TPU v5e-8; no hay P100.

Dropout más weight decay ya se probó como r3 (ronda 3): la mezcla de 15 bajó frente a la de 10 (A −0.00038, B −0.00022; fila de la ronda 3), así que en Q1 no se repite.
