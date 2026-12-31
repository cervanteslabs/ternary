"""Elegir piezas por nombre: una registrada en la librería o una de un experimento.

"looped"                                   -> la registrada con ese nombre
"experiments/002-x/piezas/modelo.py:MiModelo"     -> la clase de ese fichero

Así un experimento añade variantes sin editar la librería.
"""
import hashlib
import importlib.util
import sys
from pathlib import Path


def load_file(path):
    path = Path(path).resolve()
    name = f"cervanteslabs_ext_{path.stem}_{hashlib.sha1(str(path).encode()).hexdigest()[:8]}"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or not path.exists():
            raise FileNotFoundError(f"no existe {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # necesario para que funcionen los dataclasses
        spec.loader.exec_module(module)
    return sys.modules[name]


def resolve(spec: str, registry: dict, que: str):
    if spec in registry:
        return registry[spec]
    if ".py:" in spec:
        path, attr = spec.rsplit(":", 1)
        return getattr(load_file(path), attr)
    raise ValueError(f"{que} desconocido: '{spec}'. Registrados: {sorted(registry)} (o 'fichero.py:Nombre')")
