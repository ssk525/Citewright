"""The SQL guard: allowed queries run, and every other kind is refused."""

import sqlite3

import pytest

from citewright import sql_tool


def test_select_runs():
    assert sql_tool.run("SELECT name FROM papers WHERE arxiv_year > 2020") == [{"name": "VRT"}]


def test_subquery_on_the_same_table_is_allowed():
    rows = sql_tool.run(
        "SELECT name FROM papers WHERE arxiv_year = (SELECT MIN(arxiv_year) FROM papers)"
    )
    assert rows == [{"name": "SRCNN"}]


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE papers",
        "DELETE FROM papers",
        "SELECT 1",
        "SELECT * FROM papers; DROP TABLE papers",
        # This one passed the substring check in version 1.
        "SELECT * FROM users WHERE 'papers' = 'papers'",
        # These try to read SQLite's internal table through a UNION, a subquery or a CTE.
        "SELECT name FROM papers UNION SELECT name FROM sqlite_master",
        "SELECT (SELECT sql FROM sqlite_master) FROM papers",
        "WITH x AS (SELECT * FROM sqlite_master) SELECT * FROM x, papers",
        "not sql at all",
    ],
)
def test_everything_else_is_refused(sql):
    with pytest.raises(sql_tool.UnsafeQuery):
        sql_tool.run(sql)


def test_connection_itself_refuses_writes():
    # Skips the parser on purpose, to show the second layer works on its own.
    with pytest.raises(sqlite3.OperationalError):
        sql_tool._connection().execute("DELETE FROM papers")
