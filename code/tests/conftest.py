"""Skip the tests that need files which are not part of this repository.

Some tests read the cleaned data (DATA.md), the IGNNK or KITS code (README.md, External code) or files named by the
frozen records (README.md, Frozen records). ``NEEDS`` lists each of them with the files it needs; ``pytest_collection_modifyitems``
marks such a test as skipped when one of these files is missing, with the reason that ``pytest -rs`` shows. Placing
the files at their paths lets the test run. One test compares the sha256 of the code files with the first frozen
record; the published code files no longer have the recorded bytes, so it is skipped whatever is present. Tests that
are not in ``NEEDS`` are left as they are.

Run: loaded by pytest for the tests of this directory: .venv/bin/python -m pytest -q -rs code/tests
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Need:
    """What one test needs besides the files of this repository.

    Attributes:
        reason: Why the test is skipped, as ``pytest -rs`` shows it.
        paths: Files relative to the repository root; the test is skipped when any of them is missing.
        always: The test cannot pass with the files of this repository; it is skipped whatever is present.
    """

    reason: str
    paths: tuple[str, ...] = ()
    always: bool = False


CLEANED_DATA = "needs the cleaned data (DATA.md)"
IGNNK_CODE = "needs the IGNNK code (README.md, External code)"
KITS_CODE = "needs the KITS code (README.md, External code)"
ADMIN_DATA = ("data/clean/aqi437.npz", "data/clean/aqs_pm25.npz", "data/clean/aurn_pm25.npz")
AURN_DATA = ("data/clean/aurn_pm25.npz",)
IGNNK_FILES = ("external/IGNNK/basic_structure.py",)
# the files of KITS that code/e5_kits.py loads (KITS_FILES there)
KITS_FILES = tuple(f"external/KITS/lib/{f}" for f in ("__init__.py", "nn/__init__.py", "nn/layers/__init__.py",
                                                      "nn/layers/spatial_conv.py", "nn/models/__init__.py",
                                                      "nn/models/kits.py"))
# the files that code/e23_conf_report.py writes into the second frozen record, besides those of this repository
E23_RECORD_FILES = ("evidence/E17_frozen.json", "plan/E23_design.md", "evidence/E23_preregistration.md",
                    "evidence/E23_predictions_eea2024.md", "evidence/E23_predictions_eea2025.md")
EEA_PREREGISTRATION = ("evidence/E23_preregistration.md",
                       "data_e23/eea2024/clean/aqs_pm25.meta.json", "data_e23/eea2024/clean/aqs_pm25.npz",
                       "data_e23/eea2025/clean/aqs_pm25.meta.json", "data_e23/eea2025/clean/aqs_pm25.npz")
E23_RECORD = Need("needs the files named by the second frozen record that are not included (README.md, Frozen "
                  "records)", E23_RECORD_FILES)

# (file of the test, test function) -> what the test needs. A parametrized test counts as one function.
NEEDS: dict[tuple[str, str], Need] = {
    ("test_cloud_e12.py", "test_check_e12_vs_e11"):
        Need("needs cloud/check_e12_vs_e11.py, which is not included", ("cloud/check_e12_vs_e11.py",)),
    ("test_e13_admin.py", "test_units_partition"): Need(CLEANED_DATA, ADMIN_DATA),
    ("test_e13_admin.py", "test_unit_counts_and_order"): Need(CLEANED_DATA, ADMIN_DATA),
    ("test_e13_admin.py", "test_make_splits_aurn"): Need(CLEANED_DATA, AURN_DATA),
    ("test_e13_admin.py", "test_make_splits_refuses_existing"): Need(CLEANED_DATA, AURN_DATA),
    ("test_e13_admin.py", "test_real_dir_partition"): Need(CLEANED_DATA, ADMIN_DATA),
    ("test_e13_admin.py", "test_job_list"): Need(CLEANED_DATA, ADMIN_DATA),
    ("test_e13_admin.py", "test_job_list_dry"): Need(CLEANED_DATA, ADMIN_DATA),
    ("test_e13_admin.py", "test_heavy_opens_caps"): Need(CLEANED_DATA, ADMIN_DATA),
    ("test_e13_deep.py", "test_official_network_ignores_target_readings"): Need(IGNNK_CODE, IGNNK_FILES),
    ("test_e5_ignnk.py", "test_official_class_loaded_without_bytecode"): Need(IGNNK_CODE, IGNNK_FILES),
    ("test_e5_ignnk.py", "test_training_runs_and_keeps_best_epoch"): Need(IGNNK_CODE, IGNNK_FILES),
    ("test_e5_ignnk.py", "test_training_never_reads_targets"): Need(IGNNK_CODE, IGNNK_FILES),
    ("test_e5_ignnk.py", "test_val_nodes_and_validation_segment_only_scored"): Need(IGNNK_CODE, IGNNK_FILES),
    ("test_e5_ignnk.py", "test_val_extra_nodes_use_geometry_only"): Need(IGNNK_CODE, IGNNK_FILES),
    ("test_e5_ignnk.py", "test_batched_equals_per_group"): Need(IGNNK_CODE, IGNNK_FILES),
    ("test_e5_ignnk.py", "test_non_context_inputs_are_zero"): Need(IGNNK_CODE, IGNNK_FILES),
    ("test_e5_ignnk.py", "test_predictions_in_original_units"): Need(IGNNK_CODE, IGNNK_FILES),
    ("test_e5_ignnk.py", "test_predict_rejects_foreign_nodes"): Need(IGNNK_CODE, IGNNK_FILES),
    **{("test_e5_kits.py", f): Need(KITS_CODE, KITS_FILES) for f in (
        "test_official_files_and_class", "test_hash_mismatch_is_refused", "test_forward_shapes_train_and_eval",
        "test_training_steps_add_virtual_nodes", "test_val_extra_nodes_use_geometry_only",
        "test_official_assert_condition_raises", "test_bad_inputs_raise", "test_training_runs_and_keeps_best_epoch",
        "test_scaler_uses_training_nodes_in_segment", "test_training_never_reads_targets",
        "test_val_nodes_and_validation_segment_only_scored", "test_same_seed_same_model_and_global_rngs_restored",
        "test_batched_equals_per_group", "test_graph_swap_follows_node_order", "test_non_context_inputs_are_zero",
        "test_predictions_in_original_units", "test_predict_rejects_foreign_nodes")},
    ("test_e17_alpha.py", "test_main_runs"):
        Need("compares the code files with the sha256 stored in the first frozen record, which the published code "
             "files no longer have (README.md, Frozen records)", always=True),
    ("test_e23_conf_report.py", "test_frozen_content_has_statement_digests_and_english_text"): E23_RECORD,
    ("test_e23_conf_report.py", "test_frozen_content_records_the_preregistration_document"): E23_RECORD,
    ("test_e23_conf_report.py", "test_preregistration_document_matches_the_frozen_wording_and_the_metadata"):
        Need("needs the cleaned EEA data (DATA.md) and evidence/E23_preregistration.md, which is not included",
             EEA_PREREGISTRATION),
}


def skip_reason(file: str, function: str, root: Path | None = None) -> str | None:
    """The reason to skip a test, or None to run it.

    Args:
        file: File name of the test module, for example ``test_e13_admin.py``.
        function: Name of the test function, without the parameters of a parametrized test.
        root: Repository root against which the paths of ``NEEDS`` are looked up (default: this repository).

    Returns:
        The reason when the test is in ``NEEDS`` and is always skipped or misses one of its files; otherwise None.
    """
    need = NEEDS.get((file, function))
    if need is None:
        return None
    base = ROOT if root is None else root
    if need.always or not all((base / p).exists() for p in need.paths):
        return need.reason
    return None


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Mark the collected tests that cannot run here as skipped (pytest hook).

    Args:
        config: The pytest configuration (not used).
        items: The collected tests.
    """
    for item in items:
        reason = skip_reason(item.path.name, getattr(item, "originalname", item.name))
        if reason is not None:
            item.add_marker(pytest.mark.skip(reason=reason))
