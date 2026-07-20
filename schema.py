"""
Pydantic models for the structured output of the LLM analysis call.
This is the one place in the POC where we enforce strict structure,
since it drives what gets written back to SQLite.
"""

from pydantic import BaseModel, Field
from typing import Literal
from enum import Enum


class IssueVerdict(str, Enum):
    IMPROVED = "improved"
    UNCHANGED = "unchanged"
    WORSE = "worse"


class IssueStatus(str, Enum):
    OPEN = "open"
    RESOLVED = "resolved"


class PriorIssueEvaluation(BaseModel):
    """One verdict per issue carried over from the previous session."""
    issue_description: str = Field(..., description="The exact issue text as it was flagged before")
    verdict: IssueVerdict
    evidence: str = Field(..., description="Specific quote or moment from THIS transcript supporting the verdict")
    new_status: IssueStatus


class NewIssue(BaseModel):
    """An issue not present in prior sessions, surfaced this time."""
    category: Literal["clarity", "structure", "filler_words", "confidence", "conciseness", "relevance"]
    description: str
    evidence: str
    severity: Literal["low", "medium", "high"]


class CommunicationScores(BaseModel):
    clarity: int = Field(..., ge=1, le=10)
    structure: int = Field(..., ge=1, le=10)
    conciseness: int = Field(..., ge=1, le=10)
    confidence: int = Field(..., ge=1, le=10)
    filler_word_frequency: Literal["low", "medium", "high"]


class SessionAnalysis(BaseModel):
    """The full structured output from a single LLM call."""
    scores: CommunicationScores
    prior_issue_evaluations: list[PriorIssueEvaluation] = Field(default_factory=list)
    new_issues: list[NewIssue] = Field(default_factory=list)
    overall_summary: str = Field(..., description="2-3 sentence plain-language summary for the candidate")
