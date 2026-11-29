"""FreshCheck AI — Root Application Entrypoint.

Supports direct execution via:
    streamlit run app.py
as well as:
    streamlit run frontend/app.py
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path so 'frontend' package is resolvable
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.app import main

if __name__ == "__main__":
    main()
