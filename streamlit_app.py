"""
streamlit_app.py - Entry point for Streamlit Cloud deployment.
Seamlessly routes execution to app.py.
"""
import sys
import runpy
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Run main app script
runpy.run_path(str(PROJECT_ROOT / "app.py"), run_name="__main__")
