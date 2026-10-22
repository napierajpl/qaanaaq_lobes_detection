import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

STOP_FILE_NAME = "STOP"


def consume_stop_request(models_dir: Optional[Path]) -> bool:
    if models_dir is None:
        return False
    stop_path = Path(models_dir) / STOP_FILE_NAME
    if not stop_path.is_file():
        return False
    stop_path.unlink()
    logger.info("STOP file found at %s. Halting after this epoch.", stop_path)
    return True
