from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    computed_field
)
from schemas.research_schema import ResearcherOutput
from schemas.outline_schema import OutlinerOutput


class WriterInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    topic: str = Field(min_length=1)
    target_audience: str = Field(min_length=1)
    content_type: str = Field(min_length=1)
    tone: str = Field(min_length=1)

    research: ResearcherOutput
    outline: OutlinerOutput

class WriterSection(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    heading: str = Field(min_length=1)
    content: str = Field(min_length=1)
    evidence_ids: list[str]  
    @field_validator("evidence_ids")
    @classmethod
    def validate_evidence_ids(cls, value):
        if any(not evidence_id for evidence_id in value):
            raise ValueError("Evidence IDs cannot be empty")
        return value
    
class WriterOutput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    title: str = Field(min_length=1)
    introduction: str = Field(min_length=1)
    sections: list[WriterSection] = Field(min_length=1)
    conclusion: str = Field(min_length=1)

    @computed_field
    @property
    def full_content(self) -> str:
        section_content = "\n\n".join(
            f"{section.heading}\n\n{section.content}"
            for section in self.sections
        )

        return (
            f"{self.title}\n\n"
            f"{self.introduction}\n\n"
            f"{section_content}\n\n"
            f"{self.conclusion}"
        )

def validate_writer_evidence(
    writer_output: WriterOutput,
    research: ResearcherOutput
):
    valid_evidence_ids = {
        item.evidence_id
        for item in research.evidence
    }

    for section in writer_output.sections:
        for evidence_id in section.evidence_ids:
            if evidence_id not in valid_evidence_ids:
                raise ValueError(
                    f"Writer uses unknown evidence ID: {evidence_id}"
                )

def validate_writer_outline(
    writer_output: WriterOutput,
    outline: OutlinerOutput
):
    outline_sections = {
        section.heading.lower(): set(section.evidence_ids)
        for section in outline.sections
    }

    for section in writer_output.sections:
        heading = section.heading.lower()

        if heading not in outline_sections:
            raise ValueError(
                f"Writer uses an unknown section heading: {section.heading}"
            )

        allowed_evidence_ids = outline_sections[heading]

        for evidence_id in section.evidence_ids:
            if evidence_id not in allowed_evidence_ids:
                raise ValueError(
                    f"Evidence ID {evidence_id} is not assigned "
                    f"to outline section: {section.heading}"
                )

    return writer_output

