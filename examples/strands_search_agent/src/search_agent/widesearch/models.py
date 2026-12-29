from pydantic import BaseModel, ConfigDict, Field


class InvocationRequest(BaseModel):
    """One WideSearch task."""

    model_config = ConfigDict(populate_by_name=True)

    task_id: str
    question: str
    evaluation: dict  # the official evaluation spec: unique columns, required columns, per-column metrics
    gold_csv: str  # the gold table
    config: dict = Field(alias="_config")  # model_id, and base_url (OpenAI-compatible) or bedrock_fields (Bedrock)
