from pydantic import BaseModel, Field, field_validator


class ClassificationRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20_000)

    @field_validator("text")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Text must not be blank.")
        return value.strip()


class ClassificationResponse(BaseModel):
    label: str
    model: str
