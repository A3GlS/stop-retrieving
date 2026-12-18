import subprocess
import sys
from pathlib import Path


def test_tiny_corpus_reports_documented_stopping_hops():
    result = subprocess.run(
        [sys.executable, "-m", "examples.tiny_corpus"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )

    assert result.stdout.splitlines() == [
        "question\tfixed-2\tcoverage-0.7\toracle\tfirst-sufficient",
        "instrument\t2\t1\t1\t1",
        "emblem\t2\t1\t2\t2",
        "clock\t2\t3\t1\tnever",
    ]
