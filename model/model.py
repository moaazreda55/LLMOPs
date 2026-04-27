from enum import Enum
from typing import Annotated
from pydantic import BaseModel,Field


class ChatAnswer(BaseModel):

    answer : Annotated[str,Field(max_length=4069,min_length=1)]

class PromptType(str,Enum):

    CONTEXTUALIZE_QUESTION = "contextualize_question"
    CONTEXT_QA = "context_qa"

class UploadResponce(BaseModel):
    session_id: str
    indexed: bool
    message: str | None = None

class ChatRequest(BaseModel):
    session_id: str
    message: str

class ChatResponce(BaseModel):
    answer: str
    