"""Query results to a grounded natural-language response."""
from evalql.config import MAX_ROWS_FOR_ANSWER
from evalql.core.prompts import ANSWER_SYSTEM, ANSWER_USER
from evalql.infrastructure.llm import call_llm


def format_rows(columns: list, rows: list) -> str:
    """Rows as pipe-separated text, capped at MAX_ROWS_FOR_ANSWER (also what the answer judge sees)."""
    if not rows:
        return "(no rows returned)"
    return "\n".join([" | ".join(columns)] + [" | ".join(str(value) for value in row) for row in rows[:MAX_ROWS_FOR_ANSWER]])


def generate_answer(question: str, sql: str, columns: list, rows: list, model_id: str) -> dict:
    """Summarise only result rows returned by the validated SQL query."""
    note = f", showing first {MAX_ROWS_FOR_ANSWER}" if len(rows) > MAX_ROWS_FOR_ANSWER else ""
    user = ANSWER_USER.format(question=question, sql=sql, total_rows=len(rows), truncation_note=note, results=format_rows(columns, rows))
    response = call_llm(model_id, ANSWER_SYSTEM, user)
    return {"answer": response["text"], "llm": {key: value for key, value in response.items() if key != "text"}}
