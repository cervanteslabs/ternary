"""Config tipada y estricta: YAML + sobrescrituras `seccion.clave=valor`.

Una clave desconocida o mal escrita es un error, nunca se ignora.

Regla para añadir un mando: ponle aquí un valor por defecto que reproduzca el comportamiento
que había antes de existir, y no cambies nunca un valor por defecto ya publicado.
Las claves sin valor por defecto hay que escribirlas en cada config.
"""
from dataclasses import MISSING, asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import get_type_hints

import yaml

MODOS = ("ternary", "fp", "transition")
PRECISIONES = ("bf16", "fp32")


class ConfigError(ValueError):
    pass


@dataclass(kw_only=True)
class QuantConfig:
    escala: str                  # media | mediana
    umbral: float
    bits_activacion: int
    transicion_inicio: float     # solo en modo transition
    transicion_fin: float
    kind: str = "ternary"        # cuantizador de pesos (ver cervanteslabs.quant.QUANTIZERS)


@dataclass(kw_only=True)
class TrainConfig:
    steps: int
    batch_size: int
    lr: float
    warmup: int
    weight_decay: float
    wd_off_at: float             # fracción a partir de la cual no hay weight decay
    seed: int
    log_every: int
    precision: str = "bf16"      # aritmética de forward/backward; los pesos maestros son FP32
    betas: list = field(default_factory=lambda: [0.9, 0.99])
    grad_clip: float = 1.0
    lr_floor: float = 0.05       # el coseno termina en lr * lr_floor
    save_every: int = 1000       # estado para reanudar (0 = nunca)
    checkpoint: bool = False     # gradient checkpointing: menos memoria, más tiempo
    compile: bool = False        # torch.compile: más rápido y menos memoria, no da los mismos bits
    optimizer: str = "adamw"     # adamw o "fichero.py:fabrica" (ver cervanteslabs.train.optimizers)
    optim_args: dict = field(default_factory=dict)  # mandos propios del optimizador


@dataclass(kw_only=True)
class EvalConfig:
    precision: str = "fp32"


@dataclass(kw_only=True)
class Config:
    name: str
    experiment: str
    data_dir: str
    tokenizer: str
    quant: QuantConfig
    train: TrainConfig
    model: dict = field(default_factory=dict)  # la valida la clase de modelo elegida
    eval: EvalConfig = field(default_factory=EvalConfig)
    mode: str = "ternary"
    task: str = "auto"           # auto = experiments/<experiment>/task.py si existe; si no, "pairs"


def _coerce(value, tipo, donde: str):
    if is_dataclass(tipo):
        return build(tipo, value, donde)
    ok = not isinstance(value, bool) or tipo is bool
    if tipo is float and ok:
        try:
            return float(value)  # YAML lee "2e-3" como texto
        except (TypeError, ValueError):
            pass
    elif ok and isinstance(value, tipo):
        return value
    raise ConfigError(f"{donde}: se esperaba {tipo.__name__} y llegó {value!r}")


def build(cls, data, donde: str = "config"):
    """Construye el dataclass `cls` desde un dict, rechazando claves desconocidas y tipos raros."""
    if not isinstance(data, dict):
        raise ConfigError(f"{donde}: se esperaba una sección, no {data!r}")
    hints = get_type_hints(cls)
    unknown = set(data) - {f.name for f in fields(cls)}
    if unknown:
        raise ConfigError(f"{donde}: claves desconocidas {sorted(unknown)}; válidas: {sorted(hints)}")
    values = {}
    for f in fields(cls):
        if f.name in data:
            values[f.name] = _coerce(data[f.name], hints[f.name], f"{donde}.{f.name}")
        elif f.default is MISSING and f.default_factory is MISSING:
            raise ConfigError(f"{donde}: falta la clave obligatoria '{f.name}'")
    return cls(**values)


def load_config(path, overrides: list[str] = (), mode: str | None = None) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for item in overrides:
        if "=" not in item:
            raise ConfigError(f"sobrescritura sin '=': {item}")
        key, value = item.split("=", 1)
        node = raw
        *parents, last = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[last] = yaml.safe_load(value)
    if mode:
        raw["mode"] = mode
    cfg = build(Config, raw)
    if cfg.mode not in MODOS:
        raise ConfigError(f"mode desconocido: {cfg.mode}; válidos: {MODOS}")
    for donde, p in (("train.precision", cfg.train.precision), ("eval.precision", cfg.eval.precision)):
        if p not in PRECISIONES:
            raise ConfigError(f"{donde} desconocida: {p}; válidas: {PRECISIONES}")
    return cfg


def to_dict(cfg: Config) -> dict:
    return asdict(cfg)
