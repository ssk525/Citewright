"""Questions about paper metadata, answered with SQL over one read-only table.

Some questions are not about what a paper says but about the list of papers itself, for example
"How many video papers use a Transformer?". Searching text is a poor way to count, so the LLM
writes a SQL query over a small table built from data/papers.csv instead.

The query comes from a model, so it is treated as untrusted. Two independent layers protect it:
1. `check` parses the SQL into a syntax tree and accepts only one SELECT that reads only the
   papers table. Parsing sees the real structure, so tricks that fool a text search are caught.
2. The database connection itself is read-only, so even a query that got past the parser could
   not change anything.
"""

import csv
import sqlite3

import sqlglot
from langsmith import traceable
from pydantic import BaseModel
from sqlglot import exp

from .config import get_settings, shared
from .llm import LLM

TABLE = "papers"
MAX_ROWS = 50  # never return more rows than this
# The table description shown to the LLM, including the allowed values of the text columns.
SCHEMA = (
    "papers(name TEXT, arxiv_id TEXT, title TEXT, arxiv_year INTEGER, "
    "task TEXT -- 'image' or 'video', "
    "backbone TEXT -- 'CNN', 'GAN', 'RNN' or 'Transformer')"
)


class UnsafeQuery(ValueError):
    """Raised when a query is not a single SELECT over the papers table."""


class SQL(BaseModel):
    """The shape of the LLM's reply: just the query."""

    sql: str


def check(sql: str) -> str:
    """Parse the query and accept only one SELECT that reads only the papers table."""
    try:
        statements = sqlglot.parse(sql, read="sqlite")
    except sqlglot.errors.ParseError as error:
        raise UnsafeQuery(f"not valid SQL: {error}") from error
    # Exactly one statement, and it must be a SELECT: this rejects "SELECT ...; DROP TABLE ...",
    # DELETE, UPDATE, INSERT and any other kind of statement.
    if len(statements) != 1 or not isinstance(statements[0], exp.Select):
        raise UnsafeQuery("only a single SELECT is allowed")
    # Collect every table the query reads, including those inside subqueries, joins and UNIONs.
    tables = {t.name.lower() for t in statements[0].find_all(exp.Table)}
    if tables != {TABLE}:
        raise UnsafeQuery(f"only the {TABLE} table can be read, not {sorted(tables)}")
    # Return the query as rewritten by the parser, so exactly what was checked is what runs.
    return statements[0].sql(dialect="sqlite")


@shared
def _connection() -> sqlite3.Connection:
    """Build the papers table in memory from the CSV file, once, and make it read-only."""
    with get_settings().papers_csv.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    # check_same_thread=False: the API serves requests from several threads.
    connection = sqlite3.connect(":memory:", check_same_thread=False)
    connection.execute(
        "CREATE TABLE papers (name TEXT, arxiv_id TEXT, title TEXT, arxiv_year INTEGER, "
        "task TEXT, backbone TEXT)"
    )
    # Named placeholders fill each row from the CSV values safely, with no string building.
    connection.executemany(
        "INSERT INTO papers VALUES (:name, :arxiv_id, :title, :arxiv_year, :task, :backbone)", rows
    )
    connection.commit()
    # A second layer behind the parser: SQLite itself now refuses every write.
    connection.execute("PRAGMA query_only = ON")
    return connection


def run(sql: str) -> list[dict]:
    """Check the query, run it, and return up to MAX_ROWS rows as dictionaries."""
    cursor = _connection().execute(check(sql))
    columns = [c[0] for c in cursor.description]  # the column names of the result
    return [dict(zip(columns, row, strict=True)) for row in cursor.fetchmany(MAX_ROWS)]


# Traced as a "tool" step: the question, the SQL that ran and its rows.
@traceable(run_type="tool", name="sql_tool", process_inputs=lambda i: {"question": i["question"]})
def answer(question: str, llm: LLM) -> tuple[str, list[dict]]:
    """Return the SQL that ran and its rows."""
    reply = llm.ask(
        f"Write one SQLite SELECT that answers the question, using only this table:\n{SCHEMA}\n"
        # The name column lets the final answer say which papers matched, not only how many.
        "Always select the name column as well, unless the query is an aggregate. "
        # LIKE with wildcards finds "ESRGAN" even when the question writes it differently.
        "Match names with LIKE and wildcards.",
        question,
        SQL,
    )
    return check(reply.sql), run(reply.sql)
