"""Run stateweight from the plugin's own copy, so nothing is installed into the user's project."""
import sys
from pathlib import Path

source = Path(__file__).resolve().parents[3] / "src"
if source.is_dir():
    sys.path.insert(0, str(source))
try:
    from stateweight.__main__ import main
except ImportError as err:
    sys.exit(f"stateweight: {err}. Use the Python that runs the project, or: pip install git+https://github.com/Routask-Research/stateweight")
sys.exit(main())
