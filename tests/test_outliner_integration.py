from datetime import datetime, timezone
import unittest

from schemas.common_schema import Source, Evidence
from schemas.research_schema import ResearcherOutput
from schemas.outline_schema import OutlinerInput, validate_outline_evidence

from agents.outliner import run_outliner


class TestOutlinerIntegration(unittest.TestCase):

    def test_real_ollama_outliner(self):

        # 1. Create sample research source
        source = Source(
            source_id="S1",
            title="Python Official Tutorial",
            url="https://docs.python.org/3/tutorial/",
            publisher="Python Software Foundation",
            retrieved_at=datetime.now(timezone.utc),
            relevance_score=0.95
        )

        # 2. Create evidence from that source
        evidence = Evidence(
            evidence_id="E1",
            source_id="S1",
            claim_or_finding="Python is a high-level programming language.",
            excerpt="Python is an interpreted, high-level, general-purpose programming language.",
            supporting_url="https://docs.python.org/3/tutorial/"
        )

        # 3. Create researcher output
        research = ResearcherOutput(
            topic="Learning Python",
            research_summary=(
                "Python is a high-level, general-purpose programming "
                "language known for readable syntax."
            ),
            sources=[source],
            key_findings=[
                "Python has readable syntax.",
                "Python supports general-purpose programming."
            ],
            evidence=[evidence],
            keywords=["Python", "programming"],
            research_gaps=[]
        )

        # 4. Prepare input for Outliner Agent
        outliner_input = OutlinerInput(
            topic="Learning Python",
            research=research
        )

        # 5. Run the actual Outliner Agent
        outline = run_outliner(outliner_input)

        # 6. Check the generated output
        self.assertTrue(outline.title)
        self.assertTrue(outline.introduction)
        self.assertGreaterEqual(len(outline.sections), 1)
        self.assertTrue(outline.conclusion)

        # 7. Check evidence references
        validate_outline_evidence(outline, research)

        print("\nGenerated Outline:")
        print(outline.model_dump_json(indent=2))


if __name__ == "__main__":
    unittest.main()
