from pydantic import BaseModel


class FeedbackRequest(BaseModel):
    transaction_id: int
    corrected_category: str


class ChatRequest(BaseModel):
    question: str