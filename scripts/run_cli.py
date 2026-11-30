import sys
from pathlib import Path

# Add src to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from regrag.generation.pipeline import main

if __name__ == "__main__":
    main()
