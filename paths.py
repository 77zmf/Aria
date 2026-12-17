"""Read-only training inputs and independent run paths."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get('ARIA_DATA_ROOT', ROOT / 'corpus')).expanduser().resolve()
BANK = PROJECT / '实验/11 十万首曲库'
RUN = PROJECT / '实验/13 音符关系/运行'
INIT = Path(os.environ['ARIA_INIT']).expanduser().resolve() if os.environ.get('ARIA_INIT') else None
