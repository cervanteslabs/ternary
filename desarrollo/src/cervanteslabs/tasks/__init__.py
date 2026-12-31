"""Elegir la tarea de un experimento."""
from pathlib import Path

from ..registry import resolve
from .pairs import IGNORAR, PairsTask

TASKS = {"pairs": PairsTask}


def task_spec(task: str, experiment: str) -> str:
    """Resuelve "auto". El resultado se guarda en el checkpoint."""
    if task != "auto":
        return task
    own = Path("experiments") / experiment / "task.py"
    return f"{own.as_posix()}:Task" if own.exists() else "pairs"


def build_task(spec: str, data_dir, tok, max_len: int):
    return resolve(spec, TASKS, "tarea")(data_dir, tok, max_len)
