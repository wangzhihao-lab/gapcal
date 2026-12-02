"""E6: the E7 cheap methods on the three added sparse environmental networks, with the E7 code unchanged.

The datasets (plan/E6_data_candidates.md; approved by the authors on 2026-11-09; cleaned by code/prepare_e6.py) are
registered in the dataset tables of uk_gate1 (TRAIN_FRAC) and uk_e7 (PLAN_DEPLOYS) of this process only, and this
script's sha256 is added to the code hashes of config.json; then code/uk_e7.py runs with the given arguments. Every
method, deployment rule, seed and output is therefore exactly E7's (plan/E7_design.md). Gate check 1 has no rows for
these datasets, so the gate1_* columns of deploy.csv are empty.

Datasets: aurn_pm25 (UK AURN hourly PM2.5 2023), nrel_al (NREL Alabama PV 2006, 10-minute capacity factor, night
rows invalid), aqs_pm25 (US EPA AQS hourly PM2.5 2023, contiguous US). Train window: the first half of the steps, as
for the air-quality data of E7.

Run (from the project root; one worker, BLAS 1 thread; --deploy-end is exclusive):
    STAMP=$(date +%Y%m%d_%H%M%S) && \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
    nohup .venv/bin/python -I code/uk_e6.py --data-dir data --out-dir runs/e6_smoke_$STAMP \
    --log-file logs/e6_smoke_$STAMP.log --datasets aurn_pm25 nrel_al aqs_pm25 --deploy-start 0 --deploy-end 2 \
    --variants-upto 2 > logs/e6_smoke_$STAMP.out 2>&1 &
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import uk_e7
import uk_gate1

__all__ = ["E6_PLAN_DEPLOYS", "E6_TRAIN_FRAC", "main", "register"]

E6_TRAIN_FRAC = {"aurn_pm25": 0.5, "nrel_al": 0.5, "aqs_pm25": 0.5}
E6_PLAN_DEPLOYS = {"aurn_pm25": 150, "nrel_al": 150, "aqs_pm25": 50}  # per scheme; set from the smoke timing


def register() -> None:
    """Add the E6 datasets to the dataset tables of uk_gate1 and uk_e7, and this file to the hashed code files."""
    for name in E6_TRAIN_FRAC:
        if name in uk_gate1.TRAIN_FRAC or name in uk_e7.PLAN_DEPLOYS:
            raise ValueError(f"{name} is already registered")
    uk_gate1.TRAIN_FRAC.update(E6_TRAIN_FRAC)
    uk_e7.PLAN_DEPLOYS.update(E6_PLAN_DEPLOYS)
    uk_e7.CODE_FILES = (*uk_e7.CODE_FILES, Path(__file__).name)


def main(argv: list[str] | None = None) -> None:
    """Register the E6 datasets, then run the E7 cheap driver.

    Args:
        argv: Arguments of code/uk_e7.py (default sys.argv[1:]).
    """
    register()
    uk_e7.main(argv)


if __name__ == "__main__":
    main()
