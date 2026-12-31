"""La carpeta de un run y el rastro de con qué se hizo."""
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import torch

CODE_ROOT = Path(__file__).resolve().parents[2]  # el repo (o la copia desde la que se ejecuta)


def create_run_dir(experiment: str, name: str, root: str = "runs") -> Path:
    """Nunca reutiliza una carpeta: si el nombre existe, añade -2, -3..."""
    base = Path(root) / experiment
    base.mkdir(parents=True, exist_ok=True)
    n = 1
    while True:
        run = base / (name if n == 1 else f"{name}-{n}")
        try:
            run.mkdir()
        except FileExistsError:
            n += 1
            continue
        if n > 1:
            print(f"ya existía {base / name}: este run va a {run}")
        return run


def _git(*args: str) -> str | None:
    try:
        r = subprocess.run(["git", *args], cwd=CODE_ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return r.stdout.strip()


def _commit() -> tuple[str | None, bool | None]:
    # scripts/lanzar.sh ejecuta desde una copia sin .git y pasa estos datos por entorno.
    if "CERVANTESLABS_COMMIT" in os.environ:
        return os.environ["CERVANTESLABS_COMMIT"], os.environ.get("CERVANTESLABS_DIRTY") == "1"
    commit = _git("rev-parse", "HEAD")
    return commit, None if commit is None else bool(_git("status", "--porcelain"))


def _sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _archive_code(run: Path, experiment: str) -> None:
    """Copia del código que se está ejecutando: vale aunque hubiera cambios sin commit."""
    out = run / "code.tar.gz"
    n = 1
    while out.exists():  # al reanudar se conserva la copia original
        n += 1
        out = run / f"code-{n}.tar.gz"
    files = [*CODE_ROOT.glob("src/cervanteslabs/**/*.py"), CODE_ROOT / "pyproject.toml", CODE_ROOT / "uv.lock"]
    files += [p for p in Path("experiments", experiment).glob("**/*") if p.suffix in (".py", ".yaml")]
    with tarfile.open(out, "w:gz") as tar:
        for p in files:
            if p.exists():
                p = p.resolve()
                tar.add(p, arcname=p.relative_to(CODE_ROOT) if p.is_relative_to(CODE_ROOT)
                        else Path("experiments", experiment, p.name))


def record_provenance(run: Path, cfg, resumed: bool = False) -> None:
    commit, dirty = _commit()
    entry = {
        "fecha": time.strftime("%Y-%m-%d %H:%M:%S"),
        "comando": sys.argv,
        "commit": commit,
        "cambios_sin_commit": dirty,
        "datos_sha256": {p.name: _sha256(p) for p in sorted(Path(cfg.data_dir).glob("*.jsonl"))},
        "tokenizer_sha256": _sha256(Path(cfg.tokenizer)),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    }
    meta_path = run / "meta.json"
    meta = json.loads(meta_path.read_text()) if resumed and meta_path.exists() else []
    if meta and (meta[-1]["datos_sha256"] != entry["datos_sha256"] or meta[-1]["commit"] != commit):
        print("AVISO: los datos o el código han cambiado desde que empezó este run (ver meta.json)")
    meta_path.write_text(json.dumps([*meta, entry], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _archive_code(run, cfg.experiment)
