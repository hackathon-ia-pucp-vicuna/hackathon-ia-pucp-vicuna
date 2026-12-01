# models/

Aquí van los **pesos de tu modelo final**: los mismos que generaron tu submission de Kaggle y que carga tu producto.

- Guarda solo los pesos, sin el estado del optimizador. Por ejemplo, en PyTorch: `torch.save(model.state_dict(), "models/modelo.pt")`.
- Si aun así pasan de **100 MB** (el límite de GitHub), súbelos a Google Drive o Hugging Face, con acceso para cualquiera con el link, y pon el link en el README principal y aquí.

Link a los pesos (solo si no están en esta carpeta): [pegar link]

En este repo: `modelo.pt` (línea base, T03) y `ensamble/` con `modelo.json` (los 65 miembros del producto, 144.5 MB, T50) y `lineal00.pt` (modelo lineal de las 00 UTC, 34.7 MB; envío 59133404). Detalle en `FICHA.md`.
