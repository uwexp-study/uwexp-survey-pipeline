import sys
from pathlib import Path

# Make `import release_split.<module>` work when pytest runs from analysis-scripts/
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
