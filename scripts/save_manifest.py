import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from regrag.config import get_config


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        git_commit = None

    config = get_config()
    base_url = (
        "https://generativelanguage.googleapis.com/v1beta/openai/"
        if config.generation.provider.lower() == "gemini"
        else None
    )

    returned_model_file = Path("results/gemini_model_returned.txt")
    gemini_model_returned = (
        returned_model_file.read_text(encoding="utf-8").strip()
        if returned_model_file.exists() and returned_model_file.read_text(encoding="utf-8").strip()
        else None
    )

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "gemini_model_requested": config.generation.model,
        "reasoning_effort": config.generation.reasoning_effort,
        "base_url": base_url,
        "gemini_model_returned": gemini_model_returned,
        "files": {
            "data/eval/questions.jsonl": sha256_file("data/eval/questions.jsonl"),
            "data/processed/chunks.jsonl": sha256_file("data/processed/chunks.jsonl"),
            "configs/default.yaml": sha256_file("configs/default.yaml"),
        },
    }

    Path("results").mkdir(parents=True, exist_ok=True)
    with open("results/run_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
