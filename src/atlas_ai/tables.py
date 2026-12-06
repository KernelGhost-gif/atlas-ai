"""Safe, deterministic analysis of local CSV files."""

from __future__ import annotations

import argparse
import csv
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.casefold()))


def _number(value: str | None) -> float | None:
    if value is None:
        return None
    cleaned = value.strip().replace(",", "")
    if not cleaned:
        return None
    if cleaned.startswith(("$", "₹", "€")):
        cleaned = cleaned[1:].strip()
    try:
        result = float(cleaned)
    except ValueError:
        return None
    return result if math.isfinite(result) else None


def _format_number(value: float) -> str:
    if value.is_integer():
        return f"{int(value):,}"
    return f"{value:,.4f}".rstrip("0").rstrip(".")


@dataclass(frozen=True)
class CsvTable:
    source: str
    columns: tuple[str, ...]
    rows: tuple[dict[str, str], ...]
    numeric_columns: tuple[str, ...]
    truncated: bool = False


@dataclass(frozen=True)
class TableResult:
    answer: str
    source: str
    operation: str
    rows_used: int


class TableCatalog:
    """Read-only catalogue of CSV files with deterministic aggregate operations."""

    def __init__(self, tables: list[CsvTable]) -> None:
        if not tables:
            raise ValueError("No usable CSV tables were loaded.")
        self.tables = tuple(tables)

    @classmethod
    def from_directory(
        cls,
        directory: str | Path,
        max_file_bytes: int = 10_000_000,
        max_rows: int = 100_000,
    ) -> TableCatalog:
        root = Path(directory).expanduser().resolve()
        if not root.is_dir():
            raise NotADirectoryError(f"CSV directory not found: {root}")
        if max_rows < 1:
            raise ValueError("max_rows must be positive.")

        tables: list[CsvTable] = []
        for path in sorted(root.rglob("*.csv")):
            if path.is_symlink() or not path.is_file():
                continue
            if not path.resolve().is_relative_to(root):
                continue
            if path.stat().st_size > max_file_bytes:
                continue
            try:
                with path.open("r", encoding="utf-8-sig", newline="") as handle:
                    reader = csv.DictReader(handle)
                    columns = tuple(
                        field.strip()
                        for field in (reader.fieldnames or ())
                        if field and field.strip()
                    )
                    if not columns:
                        continue
                    rows: list[dict[str, str]] = []
                    truncated = False
                    for row in reader:
                        if len(rows) >= max_rows:
                            truncated = True
                            break
                        rows.append(
                            {
                                key.strip(): (value or "").strip()
                                for key, value in row.items()
                                if key is not None
                            }
                        )
            except (OSError, UnicodeDecodeError, csv.Error):
                continue
            if not rows:
                continue

            numeric_columns: list[str] = []
            for column in columns:
                non_empty = [
                    row.get(column, "")
                    for row in rows
                    if row.get(column, "").strip()
                ]
                if non_empty:
                    numeric_count = sum(
                        _number(value) is not None for value in non_empty
                    )
                    if numeric_count / len(non_empty) >= 0.8:
                        numeric_columns.append(column)

            tables.append(
                CsvTable(
                    path.relative_to(root).as_posix(),
                    columns,
                    tuple(rows),
                    tuple(numeric_columns),
                    truncated,
                )
            )

        if not tables:
            raise ValueError(
                f"No readable CSV files with headers and data found in {root}."
            )
        return cls(tables)

    def _choose_table(self, query: str) -> CsvTable | None:
        if len(self.tables) == 1:
            return self.tables[0]
        query_terms = _words(query)
        ranked = [
            (len(query_terms & _words(Path(table.source).stem)), table)
            for table in self.tables
        ]
        ranked.sort(key=lambda item: item[0], reverse=True)
        if not ranked or ranked[0][0] == 0:
            return None
        if len(ranked) > 1 and ranked[0][0] == ranked[1][0]:
            return None
        return ranked[0][1]

    @staticmethod
    def _operation(query: str) -> str | None:
        text = query.casefold()
        patterns = (
            ("average", r"\b(average|mean)\b"),
            ("median", r"\bmedian\b"),
            ("sum", r"\b(sum|total)\b"),
            ("maximum", r"\b(maximum|max|highest|largest)\b"),
            ("minimum", r"\b(minimum|min|lowest|smallest)\b"),
            ("count", r"\b(count|how many|number of rows|number of records)\b"),
            ("summary", r"\b(summarize|summary|describe)\b"),
        )
        for operation, pattern in patterns:
            if re.search(pattern, text):
                return operation
        return None

    @staticmethod
    def _match_column(
        columns: tuple[str, ...],
        query: str,
    ) -> str | None:
        query_terms = _words(query)
        ranked: list[tuple[float, str]] = []
        for column in columns:
            terms = _words(column)
            if not terms:
                continue
            overlap = len(terms & query_terms)
            if overlap:
                ranked.append((overlap / len(terms), column))
        ranked.sort(key=lambda item: item[0], reverse=True)
        if not ranked:
            return None
        if len(ranked) > 1 and ranked[0][0] == ranked[1][0]:
            return None
        return ranked[0][1]

    @staticmethod
    def _group_column(table: CsvTable, query: str) -> str | None:
        match = re.search(
            r"\bby\s+([a-z0-9_ -]+?)(?:[?.!,;]|$)",
            query,
            re.IGNORECASE,
        )
        if not match:
            return None
        candidates = tuple(
            column for column in table.columns
            if column not in table.numeric_columns
        )
        return TableCatalog._match_column(candidates, match.group(1).strip())

    @staticmethod
    def _aggregate(values: list[float], operation: str) -> float | int | None:
        if operation == "count":
            return len(values)
        if not values:
            return None
        if operation == "average":
            return mean(values)
        if operation == "median":
            return median(values)
        if operation == "sum":
            return sum(values)
        if operation == "maximum":
            return max(values)
        if operation == "minimum":
            return min(values)
        return None

    def analyze(self, query: str) -> TableResult | None:
        """Run one explicitly requested aggregate; return None if intent is unclear."""
        operation = self._operation(query)
        if operation is None:
            return None
        table = self._choose_table(query)
        if table is None:
            return None

        truncated_note = ""
        if table.truncated:
            truncated_note = (
                f" Only the first {len(table.rows):,} rows were loaded "
                "because the safety limit was reached."
            )
        if operation == "summary":
            summaries: list[str] = []
            for column in table.numeric_columns:
                values = [
                    number
                    for row in table.rows
                    if (number := _number(row.get(column))) is not None
                ]
                if values:
                    summaries.append(
                        f"{column}: count {len(values)}, "
                        f"mean {_format_number(mean(values))}, "
                        f"min {_format_number(min(values))}, "
                        f"max {_format_number(max(values))}"
                    )
            if not summaries:
                answer = (
                    f"{table.source}: {len(table.rows):,} row(s), "
                    f"columns: {', '.join(table.columns)}.{truncated_note}"
                )
            else:
                answer = (
                    f"Summary of {table.source} ({len(table.rows):,} row(s)):\n"
                    + "\n".join(summaries)
                    + truncated_note
                )
            return TableResult(answer, table.source, operation, len(table.rows))

        group_column = self._group_column(table, query)
        if operation == "count":
            if group_column:
                groups: dict[str, int] = defaultdict(int)
                for row in table.rows:
                    label = row.get(group_column, "").strip() or "(blank)"
                    groups[label] += 1
                lines = [
                    f"{label}: {count:,}"
                    for label, count in sorted(
                        groups.items(),
                        key=lambda item: item[0].casefold(),
                    )
                ]
                answer = (
                    f"Row count by {group_column} in {table.source}:\n"
                    + "\n".join(lines)
                )
            else:
                answer = f"{table.source} contains {len(table.rows):,} row(s)."
            return TableResult(
                answer + truncated_note,
                table.source,
                operation,
                len(table.rows),
            )

        numeric_column = self._match_column(table.numeric_columns, query)
        if numeric_column is None:
            if len(table.numeric_columns) == 1:
                numeric_column = table.numeric_columns[0]
            elif not table.numeric_columns:
                return TableResult(
                    f"No numeric columns were found in {table.source}.",
                    table.source,
                    operation,
                    0,
                )
            else:
                available = ", ".join(table.numeric_columns)
                return TableResult(
                    f"Please specify which numeric column to analyze in "
                    f"{table.source}. Available columns: {available}.",
                    table.source,
                    operation,
                    0,
                )

        if group_column:
            grouped_values: dict[str, list[float]] = defaultdict(list)
            for row in table.rows:
                number = _number(row.get(numeric_column))
                if number is None:
                    continue
                label = row.get(group_column, "").strip() or "(blank)"
                grouped_values[label].append(number)
            lines: list[str] = []
            used_rows = 0
            for label, values in sorted(
                grouped_values.items(),
                key=lambda item: item[0].casefold(),
            ):
                aggregate = self._aggregate(values, operation)
                if aggregate is None:
                    continue
                used_rows += len(values)
                lines.append(
                    f"{label}: {_format_number(float(aggregate))} "
                    f"({len(values):,} value(s))"
                )
            answer = (
                f"{operation.title()} {numeric_column} by {group_column} "
                f"in {table.source}:\n" + "\n".join(lines)
            )
        else:
            values = [
                number
                for row in table.rows
                if (number := _number(row.get(numeric_column))) is not None
            ]
            aggregate = self._aggregate(values, operation)
            if aggregate is None:
                return TableResult(
                    f"No numeric values were found in column {numeric_column}.",
                    table.source,
                    operation,
                    0,
                )
            used_rows = len(values)
            answer = (
                f"{operation.title()} {numeric_column} in {table.source}: "
                f"{_format_number(float(aggregate))} "
                f"({used_rows:,} numeric row(s))."
            )

        return TableResult(
            answer + truncated_note,
            table.source,
            operation,
            used_rows,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect and analyze local CSV files with Atlas."
    )
    parser.add_argument("directory", help="folder containing CSV files")
    parser.add_argument("--max-rows", type=int, default=100_000)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    catalog = TableCatalog.from_directory(
        args.directory,
        max_rows=args.max_rows,
    )
    print(f"Loaded {len(catalog.tables):,} CSV file(s).")
    for table in catalog.tables:
        print(
            f"- {table.source}: {len(table.rows):,} row(s), "
            f"{len(table.columns):,} column(s)"
        )


if __name__ == "__main__":
    main()
