"""Structured outputs. Field ORDER matters: `reasoning` comes before `score`, so the
model writes its analysis first and the score is conditioned on it (chain-of-thought)."""
from pydantic import BaseModel, Field


class JudgeVerdict(BaseModel):
    reasoning: str = Field(description="Step-by-step analysis BEFORE deciding the score. 2-6 sentences.")
    score: int = Field(ge=1, le=5, description="Integer score from the rubric, 1 (worst) to 5 (best).")


class GeneratedQA(BaseModel):
    question: str = Field(description="A natural user question answerable from the passage.")
    reference_answer: str = Field(description="The correct answer, using only facts from the passage.")


class GeneratedQuestion(BaseModel):
    question: str = Field(description="A plausible question that the passages do NOT answer.")
