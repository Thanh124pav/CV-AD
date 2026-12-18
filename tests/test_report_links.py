"""Verification tests for reconstructed reports/ layout and markdown link integrity."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from src.utils.paths import PROJECT_ROOT

LINK_RE = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")


class TestReportsAndLinks(unittest.TestCase):
    def test_reports_directory_structure(self) -> None:
        expected_dirs = [
            "reports/overview",
            "reports/late_layer_followup",
            "reports/visual_interventions",
            "reports/paper_visual_interactions",
            "reports/metadata",
        ]
        for rel in expected_dirs:
            path = PROJECT_ROOT / rel
            self.assertTrue(path.is_dir(), f"Missing reports directory: {rel}")
            self.assertGreater(len(list(path.iterdir())), 0, f"Empty reports directory: {rel}")

        # No stray top-level files in reports/ besides README.md
        top_files = [
            p.name
            for p in (PROJECT_ROOT / "reports").iterdir()
            if p.is_file() and p.name != "README.md"
        ]
        self.assertEqual(top_files, [], f"Unorganized files at reports/ root: {top_files}")

    def test_all_markdown_relative_links_resolve(self) -> None:
        md_files = [
            PROJECT_ROOT / "README.md",
            PROJECT_ROOT / "SUMMARY.md",
            PROJECT_ROOT / "experiments" / "README.md",
            *(PROJECT_ROOT / "reports").rglob("*.md"),
        ]
        # Subdirectories under runs/cv_deep_20261209/ that live only on the GPU experiment host
        host_only_prefixes = (
            "runs/cv_deep_20261209/paper_visual_interactions_20261211/",
            "runs/cv_deep_20261209/top5_visual_features_20261211/",
            "runs/cv_deep_20261209/relative_blur_20261211/",
            "runs/cv_deep_20261209/patch_interaction_bruteforce_20261212/",
            "runs/cv_deep_20261209/multipatch_learning_20261213/",
        )
        broken = []
        for md in md_files:
            text = md.read_text()
            for target in LINK_RE.findall(text):
                if target.startswith(("http://", "https://", "#", "mailto:")):
                    continue
                clean = target.split("#", 1)[0]
                if not clean:
                    continue
                resolved = (md.parent / clean).resolve()
                if not resolved.exists():
                    try:
                        rel_from_root = str(resolved.relative_to(PROJECT_ROOT))
                    except ValueError:
                        broken.append(f"{md.relative_to(PROJECT_ROOT)} -> {target}")
                        continue
                    is_gitignored_figure = rel_from_root.startswith("runs/cv_deep_20261209/") and "/figures/" in rel_from_root
                    is_host_only = rel_from_root.startswith(host_only_prefixes)
                    if not (is_gitignored_figure or is_host_only):
                        broken.append(f"{md.relative_to(PROJECT_ROOT)} -> {target}")
        self.assertEqual(broken, [], "Broken markdown links:\n" + "\n".join(broken))


if __name__ == "__main__":
    unittest.main()
