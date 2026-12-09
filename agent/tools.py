"""The agent's three tools, and the guardrails around the database.

Guardrails, outermost first:
  1. The DuckDB connection is read_only: no INSERT/UPDATE/CREATE/DROP.
  2. enable_external_access=False + lock_configuration=True: no read_csv('/any/file'),
     COPY ... TO, ATTACH, or extension installs, and SQL can't SET them back on.
     (Read-only alone does NOT stop a query from reading files on disk.)
  3. run_sql accepts exactly one SELECT statement (clearer errors, defense in depth).
  4. Every query has a time limit and a row cap, so a bad query can't hang the agent
     or flood its context window.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal

import duckdb

from .config import DB_PATH

MAX_ROWS = 200
QUERY_TIMEOUT_S = 15
SAMPLE_ROWS = 3
MAX_CELL_CHARS = 120


def connect(path=DB_PATH) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(path), read_only=True, config={
        "enable_external_access": False,
        "autoinstall_known_extensions": False,
        "autoload_known_extensions": False,
        "lock_configuration": True,
    })


@dataclass
class ToolResult:
    content: str
    is_error: bool = False


class Warehouse:
    """Owns the connection and implements the tools.

    with_docs=False hides the COMMENT ON documentation from describe_table: the
    "no documentation" arm of the eval experiment.
    """

    def __init__(self, path=DB_PATH, with_docs: bool = True):
        self.con = connect(path)
        self.with_docs = with_docs
        self.tables = [r[0] for r in self.con.sql(
            "SELECT table_name FROM duckdb_tables() ORDER BY table_name").fetchall()]

    # ------------------------------------------------------------------ tool schemas

    def tool_definitions(self) -> list[dict]:
        return [
            {
                "name": "list_tables",
                "description": (
                    "List every table in the restaurant warehouse with its row count"
                    + (" and a one-line description" if self.with_docs else "")
                    + ". Call this first for any data question, to see what data exists."
                ),
                "input_schema": {"type": "object", "properties": {}, "required": [],
                                 "additionalProperties": False},
                "strict": True,
            },
            {
                "name": "describe_table",
                "description": (
                    "Show a table's columns and types"
                    + (", the documentation for the table and each column (meanings, allowed values, "
                       "and known data-quality issues)" if self.with_docs else "")
                    + f", and {SAMPLE_ROWS} sample rows. Call this for every table before you "
                    "write SQL against it."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {"table_name": {"type": "string", "enum": self.tables,
                                                  "description": "Table to describe."}},
                    "required": ["table_name"],
                    "additionalProperties": False,
                },
                "strict": True,
            },
            {
                "name": "run_sql",
                "description": (
                    "Run one read-only DuckDB SELECT (or WITH ... SELECT) query and return the "
                    f"results as tab-separated text, at most {MAX_ROWS} rows. DuckDB SQL is close "
                    "to PostgreSQL: date_trunc, strftime, window functions, QUALIFY, FILTER all work. "
                    "Aggregate in SQL rather than pulling raw rows. If a query fails, the error "
                    "message is returned so you can fix the query and try again."
                ),
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "purpose": {"type": "string",
                                    "description": "One short sentence: what this query is for."},
                        "sql": {"type": "string", "description": "A single SELECT statement."},
                    },
                    "required": ["purpose", "sql"],
                    "additionalProperties": False,
                },
                "strict": True,
            },
        ]

    # ------------------------------------------------------------------ dispatch

    def call(self, name: str, args: dict) -> ToolResult:
        try:
            if name == "list_tables":
                return self.list_tables()
            if name == "describe_table":
                return self.describe_table(args["table_name"])
            if name == "run_sql":
                return self.run_sql(args["sql"])
            return ToolResult(f"Unknown tool: {name}", is_error=True)
        except KeyError as e:
            return ToolResult(f"Missing argument: {e}", is_error=True)

    # ------------------------------------------------------------------ tools

    def list_tables(self) -> ToolResult:
        rows = self.con.sql(
            "SELECT table_name, estimated_size, comment FROM duckdb_tables() ORDER BY table_name").fetchall()
        lines = []
        for name, size, comment in rows:
            line = f"{name} ({size:,} rows)"
            if self.with_docs and comment:
                line += f": {comment}"
            lines.append(line)
        return ToolResult("\n".join(lines))

    def describe_table(self, table: str) -> ToolResult:
        if table not in self.tables:
            return ToolResult(f"No table named {table!r}. Tables: {', '.join(self.tables)}", is_error=True)
        out = [f"TABLE {table}"]
        if self.with_docs:
            (comment,) = self.con.sql(
                "SELECT comment FROM duckdb_tables() WHERE table_name = ?", params=[table]).fetchall()[0]
            if comment:
                out.append(comment)
        out.append("\nColumns:")
        cols = self.con.sql(
            "SELECT column_name, data_type, is_nullable, comment FROM duckdb_columns() "
            "WHERE table_name = ? ORDER BY column_index", params=[table]).fetchall()
        for col, dtype, nullable, comment in cols:
            line = f"  {col} {dtype}{'' if nullable else ' NOT NULL'}"
            if self.with_docs and comment:
                line += f" -- {comment}"
            out.append(line)
        sample = self.con.sql(f'SELECT * FROM "{table}" USING SAMPLE {SAMPLE_ROWS} ROWS (reservoir, 42)')
        out.append(f"\nSample rows:\n{format_rows(sample.columns, sample.fetchall())}")
        return ToolResult("\n".join(out))

    def run_sql(self, sql: str) -> ToolResult:
        try:
            statements = self.con.extract_statements(sql)
        except duckdb.Error as e:
            return ToolResult(f"SQL parse error: {e}", is_error=True)
        if len(statements) != 1:
            return ToolResult("Send exactly one SQL statement per call.", is_error=True)
        if statements[0].type != duckdb.StatementType.SELECT:
            return ToolResult(f"Only SELECT queries are allowed (got {statements[0].type.name}). "
                              "The warehouse is read-only.", is_error=True)

        timer = threading.Timer(QUERY_TIMEOUT_S, self.con.interrupt)
        timer.start()
        try:
            rel = self.con.sql(sql)
            rows = rel.limit(MAX_ROWS + 1).fetchall()
        except duckdb.InterruptException:
            return ToolResult(f"Query cancelled after {QUERY_TIMEOUT_S}s. Aggregate more or filter "
                              "to a smaller date range.", is_error=True)
        except duckdb.Error as e:
            return ToolResult(f"{type(e).__name__}: {e}", is_error=True)
        finally:
            timer.cancel()

        truncated = len(rows) > MAX_ROWS
        rows = rows[:MAX_ROWS]
        text = format_rows(rel.columns, rows)
        footer = f"\n({len(rows)} row{'s' if len(rows) != 1 else ''})"
        if truncated:
            footer = (f"\n(TRUNCATED: showing the first {MAX_ROWS} rows; more exist. "
                      "Aggregate in SQL instead of reading rows.)")
        return ToolResult(text + footer)


def format_value(v) -> str:
    if v is None:
        return "NULL"
    if isinstance(v, (datetime, date)):
        return v.isoformat(sep=" ") if isinstance(v, datetime) else v.isoformat()
    if isinstance(v, Decimal):
        return format(v, "f")
    if isinstance(v, float):
        return f"{v:.6g}" if abs(v) < 1e6 else f"{v:.2f}"
    s = str(v).replace("\t", " ").replace("\n", " ")
    return s if len(s) <= MAX_CELL_CHARS else s[:MAX_CELL_CHARS] + "..."


def format_rows(columns, rows) -> str:
    lines = ["\t".join(columns)]
    lines += ["\t".join(format_value(v) for v in row) for row in rows]
    return "\n".join(lines)


def timed(fn, *args):
    start = time.perf_counter()
    result = fn(*args)
    return result, round((time.perf_counter() - start) * 1000)
