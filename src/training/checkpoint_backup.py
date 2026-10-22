import logging
import re
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)


def experiment_checkpoint_name(run_name: str) -> str:
    safe = re.sub(r"[^\w\-]+", "_", run_name.strip())
    return f"best_model_{safe}.pt"


def backup_named_best_checkpoint(
    source: Path,
    models_dir: Path,
    run_name: str,
) -> Path:
    source = Path(source)
    if not source.exists():
        raise FileNotFoundError(f"Checkpoint not found for backup: {source}")
    dest = Path(models_dir) / experiment_checkpoint_name(run_name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, dest)
    logger.info("Named checkpoint backup: %s", dest)
    return dest
