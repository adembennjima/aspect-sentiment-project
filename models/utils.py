"""Small path and prerequisite helpers for the project training entry point."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainingJob:
    """Script and processed inputs required by one existing training program."""

    script: str
    inputs: tuple[str, ...]


JOBS: dict[str, TrainingJob] = {
    "extraction": TrainingJob(
        "models/advanced.py",
        (
            "data/processed/extraction_2014_train.jsonl",
            "data/processed/extraction_2014_validation.jsonl",
        ),
    ),
    "sentiment": TrainingJob(
        "train_transformer.py",
        (
            "data/aspect_sentiment_train.csv",
            "data/splits.json",
        ),
    ),
    "implicit": TrainingJob(
        "models/implicit_advanced.py",
        (
            "data/processed/implicit_2016_train.jsonl",
            "data/processed/implicit_2016_validation.jsonl",
        ),
    ),
}


def project_root() -> Path:
    """Return the repository directory independently of the current directory."""
    return Path(__file__).resolve().parents[1]


def missing_inputs(job: TrainingJob, root: Path) -> list[str]:
    """List missing prerequisites without loading a model or selecting a GPU."""
    return [name for name in job.inputs if not (root / name).is_file()]
