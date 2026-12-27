import unittest

from schemas.common_schema import Source, Evidence
from schemas.research_schema import ResearcherOutput
from schemas.outline_schema import OutlinerOutput, OutlineSection
from pydantic import ValidationError
from schemas.writer_schema import (
    WriterInput,
    WriterSection,
    WriterOutput,
    validate_writer_evidence,
    validate_writer_outline
)
from agents.writer import (
    create_writer_prompt,
    parse_writer_response,
    run_writer
)

class TestWriterSchema(unittest.TestCase):
    def create_sample_research(self):
        source = Source(
            source_id="S1",
            title="Python Official Tutorial",
            url="https://docs.python.org/3/tutorial/",
            publisher="Python Software Foundation",
            retrieved_at="2026-12-22T10:00:00Z",
            relevance_score=0.95
        )

        evidence = Evidence(
            evidence_id="E1",
            source_id="S1",
            claim_or_finding="Python is a high-level programming language.",
            excerpt="Python is an interpreted, high-level programming language.",
            supporting_url="https://docs.python.org/3/tutorial/"
        )

        return ResearcherOutput(
            topic="Learning Python",
            research_summary="Python is a high-level programming language.",
            sources=[source],
            key_findings=["Python has readable syntax."],
            evidence=[evidence],
            keywords=["Python", "programming"],
            research_gaps=[]
        )

    def create_sample_outline(self):
        return OutlinerOutput(
            title="Learning Python",
            introduction="An introduction to Python.",
            sections=[
                OutlineSection(
                    heading="Python Basics",
                    key_points=[
                        "Python is a high-level language.",
                        "Python has readable syntax."
                    ],
                    evidence_ids=["E1"]
                )
            ],
            conclusion="Python is useful for programming."
        )

    def create_sample_writer_input(self):
        return WriterInput(
            topic="Learning Python",
            target_audience="Beginners",
            content_type="blog",
            tone="Friendly and informative",
            research=self.create_sample_research(),
            outline=self.create_sample_outline()
        )

    def test_create_writer_prompt(self):
        writer_input = self.create_sample_writer_input()

        prompt = create_writer_prompt(writer_input)

        self.assertIn("Learning Python", prompt)
        self.assertIn("Beginners", prompt)
        self.assertIn("blog", prompt)
        self.assertIn("Friendly and informative", prompt)
        self.assertIn("Python Basics", prompt)
        self.assertIn("E1", prompt)

    def test_parse_valid_writer_response(self):
        response_text = """
        {
            "title": "Learning Python",
            "introduction": "Python is a beginner-friendly programming language.",
            "sections": [
                {
                    "heading": "Python Basics",
                    "content": "Python has readable syntax.",
                    "evidence_ids": ["E1"]
                }
            ],
            "conclusion": "Python is useful for many applications."
        }
        """

        result = parse_writer_response(response_text)

        self.assertIsInstance(result, WriterOutput)
        self.assertEqual(result.title, "Learning Python")
        self.assertEqual(result.sections[0].heading, "Python Basics")
        self.assertIn("Python Basics", result.full_content)

# If Ollama returns plain text instead of valid JSON, our parser should reject it and raise a ValueError
    def test_parse_invalid_json_response(self):
        response_text = "This is not valid JSON"

        with self.assertRaises(ValueError):
            parse_writer_response(response_text)

    def test_valid_writer_output(self):
        writer_output = WriterOutput(
            title="Learning Python",
            introduction="Python is a popular programming language.",
            sections=[
                WriterSection(
                    heading="Python Basics",
                    content="Python is a high-level programming language.",
                    evidence_ids=["E1"]
                )
            ],
            conclusion="Python is useful for many applications."
        )

        self.assertEqual(writer_output.title, "Learning Python")
        self.assertEqual(len(writer_output.sections), 1)
        self.assertIn("Python Basics", writer_output.full_content)

    def test_empty_section_content_is_rejected(self):
        with self.assertRaises(ValueError):
            WriterSection(
                heading="Python Basics",
                content="",
                evidence_ids=["E1"]
            )

    def test_empty_evidence_id_is_rejected(self):
        with self.assertRaises(ValueError):
            WriterSection(
                heading="Python Basics",
                content="Python is easy to learn.",
                evidence_ids=[""]
            )

    def test_unknown_evidence_id_is_rejected(self):
        research = self.create_sample_research()

        writer_output = WriterOutput(
            title="Learning Python",
            introduction="Python is a programming language.",
            sections=[
                WriterSection(
                    heading="Python Basics",
                    content="Python has readable syntax.",
                    evidence_ids=["E99"]
                )
            ],
            conclusion="Python is useful."
        )

        with self.assertRaises(ValueError):
            validate_writer_evidence(writer_output, research)

    def test_unknown_outline_heading_is_rejected(self):
        outline = self.create_sample_outline()

        writer_output = WriterOutput(
            title="Learning Python",
            introduction="Python is a programming language.",
            sections=[
                WriterSection(
                    heading="Advanced Java",
                    content="Java is another programming language.",
                    evidence_ids=[]
                )
            ],
            conclusion="Programming is useful."
        )

        with self.assertRaises(ValueError):
            validate_writer_outline(writer_output, outline)

    def test_wrong_section_evidence_is_rejected(self):
        outline = self.create_sample_outline()

        writer_output = WriterOutput(
            title="Learning Python",
            introduction="Python is a programming language.",
            sections=[
                WriterSection(
                    heading="Python Basics",
                    content="Python has readable syntax.",
                    evidence_ids=["E99"]
                )
            ],
            conclusion="Python is useful."
        )

        with self.assertRaises(ValueError):
            validate_writer_outline(writer_output, outline)

    def test_writer_section_rejects_empty_content(self):
        with self.assertRaises(ValidationError):
            WriterSection(
                heading="Python Basics",
                content="",
                evidence_ids=["E1"]
            )

