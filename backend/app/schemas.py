from pydantic import BaseModel, ConfigDict, Field, model_validator

from .config import MAX_TEXT_LENGTH


class PredictRequest(BaseModel):
    text: str | None = Field(default=None, max_length=MAX_TEXT_LENGTH)
    url: str | None = Field(default=None, max_length=2048)

    @model_validator(mode="after")
    def require_one_input(self):
        has_text = bool(self.text and self.text.strip())
        has_url = bool(self.url and self.url.strip())
        if has_text == has_url:
            raise ValueError("Provide exactly one non-empty 'text' or 'url'.")
        if has_text and len(self.text.strip()) < 20:
            raise ValueError("Text must contain at least 20 characters.")
        return self


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=20)

    @model_validator(mode="after")
    def validate_texts(self):
        for index, text in enumerate(self.texts):
            if not text.strip() or len(text.strip()) < 20:
                raise ValueError(f"Item {index} must contain at least 20 non-whitespace characters.")
            if len(text) > MAX_TEXT_LENGTH:
                raise ValueError(f"Item {index} exceeds the maximum text length.")
        return self


class HistoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    submitted_text: str
    predicted_label: str
    model_name: str
    model_version: str
    score: float | None
    created_at: str

