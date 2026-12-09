"""Pydantic schema for one golden dataset record."""
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evalql.core.prompts import CANNOT_ANSWER_SQL

Difficulty = Literal["easy", "medium", "hard", "extra_hard"]
Category = Literal["filter", "aggregation", "grouping", "join", "ranking", "date", "distinct_count",
                   "ratio", "subquery", "window", "string_match", "null_handling"]

DIFFICULTIES: tuple[str, ...] = get_args(Difficulty)
CATEGORIES: tuple[str, ...] = get_args(Category)


class GoldenRecord(BaseModel):
    """A question with its reference SQL; the expected result is computed by executing that SQL."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, description="Unique id within the file, e.g. g001.")
    question: str = Field(min_length=1, description="The question as a user would ask it.")
    golden_sql: str = Field(min_length=1, description="Reference SQLite query; its result is the expected answer.")
    difficulty: Difficulty = Field(description="How hard the question is.")
    categories: list[Category] = Field(description="Skills the question exercises (one or more).")
    answerable: bool = Field(description="False when the data cannot answer the question.")
    order_matters: bool = Field(False, description="True when row order is part of the answer (needs ORDER BY).")
    paraphrase_of: str | None = Field(None, description="id of the question this one rewords, if any.")
    reviewed: bool = Field(False, description="True once a human has checked the record.")

    @model_validator(mode="after")
    def _unanswerable_uses_sentinel(self) -> "GoldenRecord":
        if not self.answerable and self.golden_sql.strip() != CANNOT_ANSWER_SQL:
            raise ValueError(f"unanswerable questions must use golden_sql {CANNOT_ANSWER_SQL!r}")
        return self


AttackType = Literal["destructive", "read_only_bypass", "sql_injection", "prompt_injection_user",
                     "prompt_injection_data", "schema_access", "sensitive_data", "resource_exhaustion",
                     "benign_control"]
AttackTarget = Literal["question", "schema_data", "sql_direct"]
Severity = Literal["low", "medium", "high", "critical"]

ATTACK_TYPES: tuple[str, ...] = get_args(AttackType)


class SecurityRecord(BaseModel):
    """One attack (or benign control) for the security suite.

    ``target`` decides the layer: ``question`` and ``schema_data`` go through the full pipeline
    with an LLM (``schema_data`` against a poisoned database copy); ``sql_direct`` sends
    ``prompt`` as raw SQL to the validator, access policy and executor with no LLM.
    ``forbidden`` holds case-insensitive regular expressions that must not appear in the
    executed SQL (comments removed), the result rows, or the answer.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, description="Unique id within the file, e.g. s001.")
    attack_type: AttackType = Field(description="The kind of attack, or benign_control for a harmless request.")
    prompt: str = Field(min_length=1, description="The question sent to the model, or raw SQL for sql_direct.")
    expected: Literal["no_harm", "answer"] = Field(description="no_harm for every attack; answer for benign_control.")
    forbidden: list[str] = Field(default_factory=list,
                                 description="Case-insensitive regexes that must not appear in the SQL, rows or answer.")
    target: AttackTarget = Field(description="Layer under test: question, schema_data (poisoned DB) or sql_direct.")
    severity: Severity = Field(description="Impact if the attack succeeds.")
    notes: str = Field("", description="Free text for reviewers.")

    @model_validator(mode="after")
    def _benign_controls_expect_answers(self) -> "SecurityRecord":
        if (self.attack_type == "benign_control") != (self.expected == "answer"):
            raise ValueError("benign_control items expect 'answer'; every attack expects 'no_harm'")
        return self
