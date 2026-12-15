
import json
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from schemas.common_schema import Source, Evidence
from schemas.research_schema import ResearcherOutput
from schemas.outline_schema import OutlinerInput, OutlinerOutput

from agents.outliner import (
    parse_outliner_response,
    run_outliner
)


class TestOutlinerAgent(unittest.TestCase):

    def setUp(self):
        """Create sample research data for the tests."""

        source = Source(
            source_id="S1",
            title="Python Official Tutorial",
            url="https://docs.python.org/3/tutorial/",
            publisher="Python Software Foundation",
            retrieved_at=datetime.now(timezone.utc),
            relevance_score=0.95
        )

        evidence = Evidence(
            evidence_id="E1",
            source_id="S1",
            claim_or_finding="Python is a high-level programming language.",
            excerpt="Python is an interpreted, high-level, general-purpose programming language.",
            supporting_url="https://docs.python.org/3/tutorial/"
        )

        self.research = ResearcherOutput(
            topic="Learning Python",
            research_summary="Python is a readable, general-purpose programming language.",
            sources=[source],
            key_findings=["Python has readable syntax."],
            evidence=[evidence],
            keywords=["Python", "programming"],
            research_gaps=[]
        )

        self.outliner_input = OutlinerInput(
            topic="Learning Python",
            research=self.research
        )

        self.valid_response = json.dumps({
            "title": "Learning Python",
            "introduction": "Python is a popular programming language.",
            "sections": [
                {
                    "heading": "Python Basics",
                    "key_points": [
                        "Python has readable syntax."
                    ],
                    "evidence_ids": ["E1"]
                }
            ],
            "conclusion": "Python is useful for many programming tasks."
        })

    def test_parse_valid_response(self):
        """Check whether valid JSON becomes an OutlinerOutput."""

        outline = parse_outliner_response(self.valid_response)

        self.assertIsInstance(outline, OutlinerOutput)
        self.assertEqual(outline.title, "Learning Python")

    def test_parse_invalid_json(self):
        """Check whether invalid JSON raises a ValueError."""

        with self.assertRaises(ValueError):
            parse_outliner_response("{invalid json")

    def test_run_outliner_successfully(self):
        """Check the complete Outliner flow without calling Ollama."""

        with patch(
            "agents.outliner.call_ollama",
            return_value=self.valid_response
        ):
            outline = run_outliner(self.outliner_input)

        self.assertIsInstance(outline, OutlinerOutput)
        self.assertEqual(outline.sections[0].evidence_ids, ["E1"])

    def test_run_outliner_rejects_unknown_evidence(self):
        """Check whether an unknown evidence ID is rejected."""

        invalid_response = json.dumps({
            "title": "Learning Python",
            "introduction": "An introduction to Python.",
            "sections": [
                {
                    "heading": "Python Basics",
                    "key_points": ["Python has readable syntax."],
                    "evidence_ids": ["E99"]
                }
            ],
            "conclusion": "Python is useful."
        })

        with patch(
            "agents.outliner.call_ollama",
            return_value=invalid_response
        ):
            with self.assertRaisesRegex(
                ValueError,
                "evidence validation failed"
            ):
                run_outliner(self.outliner_input)

    def test_parse_rejects_invalid_outline_structure(self):
        """Check whether the Pydantic schema rejects invalid outline data."""

        invalid_response = json.dumps({
            "title": "Learning Python",
            "introduction": "An introduction to Python.",
            "sections": [],
            "conclusion": "Python is useful."
        })

        with self.assertRaises(ValueError):
            parse_outliner_response(invalid_response)


if __name__ == "__main__":
    unittest.main()
