"""Documentation presence and content audit tests for TerraSpectra."""

from __future__ import annotations

from pathlib import Path
import unittest


class TestDocsPresence(unittest.TestCase):
    """Verify core project documentation exists, is non-empty, and reflects stack."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.root_dir = Path(__file__).resolve().parent.parent

    def test_all_core_docs_exist_and_are_non_empty(self) -> None:
        """All 7 core Markdown documents exist and contain non-whitespace text."""
        required_docs = (
            "README.md",
            "RELEASE_NOTES.md",
            "docs/ARCHITECTURE.md",
            "docs/PROJECT_REPORT.md",
            "docs/VIVA_QA.md",
            "docs/MID_REVIEW_BRIEF.md",
            "docs/FINAL_CHECKLIST.md",
        )
        for rel_path in required_docs:
            doc_path = self.root_dir / rel_path
            with self.subTest(document=rel_path):
                self.assertTrue(doc_path.is_file(), f"Missing documentation file: {rel_path}")
                content = doc_path.read_text(encoding="utf-8").strip()
                self.assertGreater(len(content), 0, f"Documentation file is empty: {rel_path}")

    def test_readme_mentions_pure_python_stack(self) -> None:
        """README.md explicitly references Streamlit, PyDeck, FastAPI, and PyTorch."""
        readme_text = (self.root_dir / "README.md").read_text(encoding="utf-8")
        for keyword in ("Streamlit", "PyDeck", "FastAPI", "PyTorch"):
            with self.subTest(keyword=keyword):
                self.assertIn(
                    keyword,
                    readme_text,
                    f"README.md must mention '{keyword}'.",
                )


if __name__ == "__main__":
    unittest.main()
