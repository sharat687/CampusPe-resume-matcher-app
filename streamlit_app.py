"""
streamlit_app.py: entry point for Streamlit Cloud.

Streamlit Cloud looks for this file name by default, so it just runs app.py.
"""
import sys
import runpy
from pathlib import Path

# Put the repo root on sys.path so `import src...` works no matter where we're launched from.
PROJECT_ROOT = Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# run_name="__main__" makes app.py behave as if it were started directly.
runpy.run_path(str(PROJECT_ROOT / "app.py"), run_name="__main__")
