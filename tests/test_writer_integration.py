"""
- test_writer.py : checks individual components quickly.
- test_writer_integration.py : checks the complete Writer Agent with the actual
  Ollama model.(JPMG10)
"""
# Add the integration test code
import unittest

from schemas.common_schema import Source, Evidence
from schemas.research_schema import ResearcherOutput
from schemas.outline_schema import OutlinerOutput, OutlineSection
from schemas.writer_schema import WriterInput, WriterOutput

from agents.writer import run_writer


class TestWriterIntegration(unittest.TestCase):

    def test_real_ollama_writer(self):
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

        research = ResearcherOutput(
            topic="Learning Python",
            research_summary="Python is a high-level programming language.",
            sources=[source],
            key_findings=[
                "Python has readable syntax."
            ],
            evidence=[evidence],
            keywords=["Python", "programming"],
            research_gaps=[]
        )

        outline = OutlinerOutput(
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

        writer_input = WriterInput(
            topic="Learning Python",
            target_audience="Beginners",
            content_type="blog",
            tone="Friendly and informative",
            research=research,
            outline=outline
        )

        writer_output = run_writer(writer_input)

        self.assertIsInstance(writer_output, WriterOutput)
        self.assertTrue(writer_output.title)
        self.assertTrue(writer_output.introduction)
        self.assertTrue(writer_output.sections)
        self.assertTrue(writer_output.conclusion)
        self.assertTrue(writer_output.full_content)

        print("\nGenerated Article:\n")
        print(writer_output.full_content)


if __name__ == "__main__":
    unittest.main()
"""
-It creates sample research and an approved outline, 
sends them to the real Ollama model through 
run_writer(), and checks the generated article.
"""