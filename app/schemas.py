from pydantic import BaseModel, Field, field_validator

from app.config import settings

class NerRequest(BaseModel):
    text: str = Field(min_length=1, max_length=settings.max_text_chars)

    @field_validator("text")
    @classmethod
    def text_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be blank")
        return value


class Entity(BaseModel):
    label: str
    text: str
    score: float
    start: int  # character offsets in the original text
    end: int


class NerResponse(BaseModel):
    entities: list[Entity]