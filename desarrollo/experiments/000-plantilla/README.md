# NNN · Título

**Estado:** diseño

## Pregunta

Una sola pregunta.

## Diseño

Brazos que se comparan, modelo, datos y métrica principal.

## Predicciones y criterio

Escritas antes de ver resultados: qué se espera y qué resultado cuenta como éxito.

## Cómo reproducirlo

Desde la raíz del repo:

```bash
uv run python experiments/000-plantilla/scripts/prepare_data.py
scripts/lanzar.sh NNN uv run slm-train experiments/000-plantilla/configs/base.yaml --mode ternary
```

## Resultados

Pendiente.

## Limitaciones

Qué no permite concluir este experimento.

---

## Qué va en cada carpeta

Borrar esta sección al crear el experimento.

| Ruta | Contenido |
|---|---|
| `README.md` | Este documento, con las mismas secciones |
| `configs/` | Un YAML por configuración publicada |
| `scripts/` | Preparar datos y lanzar tandas |
| `piezas/` | Modelos, optimizadores u otras piezas propias, elegidas por nombre: `experiments/NNN-x/piezas/modelo.py:MiModelo` |
| `tests/` | `test_NNN_*.py` |
| `task.py` | Solo si no vale `pairs`. Va en la raíz: se detecta por su ruta y los checkpoints la guardan |
