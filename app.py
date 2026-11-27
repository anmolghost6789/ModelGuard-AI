"""Root entrypoint delegating to 03_Source_Code/dashboard/dashboard_app.py."""

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent / "03_Source_Code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from dashboard.dashboard_app import main

if __name__ == "__main__":
    main()
