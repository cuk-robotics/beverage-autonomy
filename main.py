"""Single project entry point; run python main.py --help."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for relative in ('plugins', 'apps/voice_control'):
    sys.path.insert(0, str(ROOT / relative))

from src.cli import main

if __name__ == '__main__':
    raise SystemExit(main())
