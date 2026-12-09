"""Question plus authoritative schema context to a single SQL query."""
import re

from evalql.config import PROMPT_CACHING
from evalql.core.prompts import SQL_RETRY_USER, SQL_SYSTEM, SQL_USER
from evalql.infrastructure.llm import call_llm


def clean_sql(text: str) -> str:
    """Remove an accidental Markdown fence without altering query content."""
    text = text.strip()
    match = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else text


def generate_sql(question: str, schema: str, model_id: str,
                 previous_sql: str | None = None, error: str | None = None) -> dict:
    """Ask a model for SQL, including repair context when an attempt failed.

    The schema lives in the system prompt, which is identical for every question and is
    marked cacheable when ``PROMPT_CACHING`` is on; only the user message varies.
    """
    if previous_sql and error:
        user = SQL_RETRY_USER.format(question=question, previous_sql=previous_sql, error=error)
    else:
        user = SQL_USER.format(question=question)
    response = call_llm(model_id, SQL_SYSTEM.format(schema=schema), user, cache_system=PROMPT_CACHING)
    return {"sql": clean_sql(response["text"]), "raw_output": response["text"],
            "llm": {key: value for key, value in response.items() if key != "text"}}
