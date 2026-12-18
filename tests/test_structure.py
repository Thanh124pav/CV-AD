"""Verification tests for Lightning-Hydra-Template layout, experiments clustering, and syntax."""

from __future__ import annotations

import py_compile
import re
import unittest
from pathlib import Path

from src.utils.paths import EXPERIMENT_CLUSTERS, PROJECT_ROOT, get_project_root


class TestRepositoryStructure(unittest.TestCase):
    def test_project_root_marker(self) -> None:
        self.assertTrue((PROJECT_ROOT / ".project-root").exists())
        self.assertEqual(get_project_root(), PROJECT_ROOT)

    def test_lightning_hydra_scaffold(self) -> None:
        required_paths = [
            "pyproject.toml",
            "requirements.txt",
            ".env.example",
            "configs/train.yaml",
            "configs/eval.yaml",
            "configs/paths/default.yaml",
            "configs/data/default.yaml",
            "configs/model/readout_head.yaml",
            "configs/model/token_head.yaml",
            "configs/trainer/default.yaml",
            "configs/callbacks/default.yaml",
            "configs/logger/csv.yaml",
            "configs/hydra/default.yaml",
            "src/train.py",
            "src/eval.py",
            "src/data/candidate_bank_datamodule.py",
            "src/models/readout_module.py",
            "src/models/components/readout_head.py",
            "src/utils/paths.py",
            "src/utils/ranking.py",
            "src/utils/io.py",
            "scripts/env.sh",
        ]
        for rel in required_paths:
            self.assertTrue((PROJECT_ROOT / rel).exists(), f"Missing expected path: {rel}")

    def test_experiments_clustered_and_no_v2_filenames(self) -> None:
        exp_dir = PROJECT_ROOT / "experiments"
        self.assertFalse((exp_dir / "cv_deep").exists(), "Legacy experiments/cv_deep should be removed")

        # No loose top-level .py files other than __init__.py
        top_py = [p.name for p in exp_dir.glob("*.py") if p.name != "__init__.py"]
        self.assertEqual(top_py, [], f"Loose top-level scripts remain in experiments/: {top_py}")

        # All 13 clusters exist and are non-empty
        for cluster in EXPERIMENT_CLUSTERS:
            cdir = exp_dir / cluster
            self.assertTrue(cdir.is_dir(), f"Missing cluster directory: {cluster}")
            py_files = [p for p in cdir.glob("*.py") if p.name != "__init__.py"]
            self.assertGreater(len(py_files), 0, f"Empty cluster directory: {cluster}")

        # Zero filenames containing 'v2' under experiments/
        v2_files = [
            str(p.relative_to(PROJECT_ROOT))
            for p in exp_dir.rglob("*")
            if p.is_file() and "v2" in p.name.lower()
        ]
        self.assertEqual(v2_files, [], f"Files containing 'v2' remain in experiments/: {v2_files}")

    def test_no_stale_script_references(self) -> None:
        stale_re = re.compile(
            r"experiments/cv_deep/|experiments/env\.sh|"
            r"\bfrom\s+(?:v2_canonical|v2_oracles|train_heads_v2|train_gtrs_heads_v2|"
            r"train_drivor_decoder_v2|decision_feature_refiner_v3)\s+import\b"
        )
        hits = []
        for folder in ("experiments", "scripts"):
            for path in (PROJECT_ROOT / folder).rglob("*"):
                if not path.is_file() or path.suffix in {".md", ".pyc"}:
                    continue
                text = path.read_text(errors="ignore")
                if stale_re.search(text):
                    hits.append(str(path.relative_to(PROJECT_ROOT)))
        self.assertEqual(hits, [], f"Stale references found in: {hits}")

    def test_all_python_files_compile(self) -> None:
        errors = []
        for folder in ("src", "experiments", "tests"):
            for py_file in (PROJECT_ROOT / folder).rglob("*.py"):
                try:
                    py_compile.compile(str(py_file), doraise=True)
                except py_compile.PyCompileError as exc:
                    errors.append(f"{py_file.relative_to(PROJECT_ROOT)}: {exc}")
        self.assertEqual(errors, [], "Syntax errors detected:\n" + "\n".join(errors))


if __name__ == "__main__":
    unittest.main()
