#!/usr/bin/env python3
"""Parse ``asv continuous`` output and update the benchmark-regression issue.

The nightly workflow compares one commit with its parent. This module turns
that log into a verdict and an issue comment, and applies the comment to a
single labeled tracker issue: open or comment on a regression, and comment
then close when a later comparison recovers. A later regression reopens that
same issue.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_SHA_IN_HEADER = re.compile(r"\[([0-9a-fA-F]{7,40})\]")
_MACHINE_SUFFIX = re.compile(r"\s+\[([^\]]+)\]\s*$")
_DECREASED = "PERFORMANCE DECREASED"
_INCREASED = "PERFORMANCE INCREASED"
_UNCHANGED = "BENCHMARKS NOT SIGNIFICANTLY CHANGED"
_WORSE_MARKS = frozenset({"+", "!"})
_MAX_ROWS = 40
_MAX_EXCERPT = 2500
_TRACKER_TITLE = "Nightly benchmark regression detected"
_DEFAULT_LABEL = "benchmark-regression"

Verdict = str  # "decreased" | "improved" | "unchanged" | "incomplete"


@dataclass(frozen=True)
class BenchmarkRow:
    """One compared benchmark, after the table has been split into fields."""

    change: str
    name: str
    params: str
    before: str
    after: str
    ratio: str

    @property
    def worsened(self) -> bool:
        """True when asv marked the row slower or newly failed."""
        return self.change in _WORSE_MARKS


@dataclass(frozen=True)
class ComparisonReport:
    """What a completed ``asv continuous`` log says, plus the comment bodies."""

    verdict: Verdict
    rows: tuple[BenchmarkRow, ...]
    before_sha: str
    after_sha: str
    before_sha_header: str
    after_sha_header: str
    run_url: str
    regression_body: str
    recovery_body: str


@dataclass(frozen=True)
class TrackerIssue:
    """A labeled issue the nightly job may comment on, close, or reopen."""

    number: int
    state: str
    updated_at: str


@dataclass(frozen=True)
class TrackerPlan:
    """The single GitHub write the verdict calls for."""

    action: str
    issue_number: int | None
    body: str
    title: str


def parse_comparison(
    log: str,
    *,
    before_sha: str = "",
    after_sha: str = "",
    run_url: str = "",
) -> ComparisonReport:
    """Read an ``asv continuous`` log.

    ``before_sha`` and ``after_sha`` are the commits the workflow compared.
    Short hashes printed in the table header fill in when those are empty.
    A log with no completion sentinel has verdict ``incomplete``.
    """
    text = _ANSI.sub("", log).replace("\r\n", "\n").replace("\r", "\n")
    verdict = _verdict(text)
    rows, header_before, header_after = _parse_rows(text)
    before = before_sha or header_before
    after = after_sha or header_after
    worsened = tuple(row for row in rows if row.worsened)
    regression_body = _regression_body(
        worsened, before, after, header_before, header_after, run_url, text, verdict
    )
    recovery_body = _recovery_body(verdict, before, after, run_url)
    return ComparisonReport(
        verdict=verdict,
        rows=tuple(rows),
        before_sha=before,
        after_sha=after,
        before_sha_header=header_before,
        after_sha_header=header_after,
        run_url=run_url,
        regression_body=regression_body,
        recovery_body=recovery_body,
    )


def plan_tracker(
    report: ComparisonReport,
    issues: list[TrackerIssue],
    *,
    title: str = _TRACKER_TITLE,
) -> TrackerPlan:
    """Choose create, comment, reopen, close, or noop for the labeled issue.

    An incomplete comparison is not a plan: the caller fails the job instead
    of touching the tracker. Reopening the newest labeled issue, open or
    closed, avoids a second tracker when the regression returns.
    """
    if report.verdict == "incomplete":
        raise ValueError("asv log has no completed comparison to record")
    issue = _choose_issue(issues)
    if report.verdict == "decreased":
        body = report.regression_body
        if issue is None:
            return TrackerPlan("create", None, body, title)
        if issue.state == "closed":
            return TrackerPlan("reopen", issue.number, body, title)
        return TrackerPlan("comment", issue.number, body, title)
    if issue is not None and issue.state == "open":
        return TrackerPlan("close", issue.number, report.recovery_body, title)
    return TrackerPlan("noop", None, "", title)


class TrackerClient:
    """The GitHub issue calls the nightly job makes."""

    def list_labeled(self, label: str) -> list[TrackerIssue]:
        raise NotImplementedError

    def create(self, title: str, body: str, label: str) -> int:
        raise NotImplementedError

    def comment(self, number: int, body: str) -> None:
        raise NotImplementedError

    def set_state(self, number: int, state: str) -> None:
        raise NotImplementedError

    def notes(self, number: int) -> list[str]:
        """Issue body and comment bodies already posted on ``number``."""
        del number
        return []


class RecordingClient(TrackerClient):
    """In-memory issue tracker for the close/reopen round trip."""

    def __init__(self, issues: list[TrackerIssue] | None = None) -> None:
        self.issues = list(issues or [])
        self.events: list[tuple[str, int | None, str]] = []
        self._notes: dict[int, list[str]] = {}
        self._next = 1 + max((issue.number for issue in self.issues), default=0)

    def list_labeled(self, label: str) -> list[TrackerIssue]:
        del label
        return list(self.issues)

    def create(self, title: str, body: str, label: str) -> int:
        del title, label
        number = self._next
        self._next += 1
        self.issues.append(TrackerIssue(number, "open", f"{number:04d}"))
        self._notes[number] = [body]
        self.events.append(("create", number, body))
        return number

    def comment(self, number: int, body: str) -> None:
        self._notes.setdefault(number, []).append(body)
        self.events.append(("comment", number, body))

    def notes(self, number: int) -> list[str]:
        return list(self._notes.get(number, []))

    def set_state(self, number: int, state: str) -> None:
        self.issues = [
            TrackerIssue(issue.number, state, issue.updated_at)
            if issue.number == number
            else issue
            for issue in self.issues
        ]
        self.events.append((state, number, ""))


class GitHubClient(TrackerClient):
    """Issues API using ``GH_TOKEN`` or ``GITHUB_TOKEN``. Reads no other secret."""

    def __init__(
        self, repo: str, token: str, api_url: str = "https://api.github.com"
    ) -> None:
        owner, _, name = repo.partition("/")
        if not owner or not name or "/" in name:
            raise ValueError(f"repo must be owner/name, got {repo!r}")
        self._repo = f"{owner}/{name}"
        self._token = token
        self._api = api_url.rstrip("/")

    def list_labeled(self, label: str) -> list[TrackerIssue]:
        found: list[TrackerIssue] = []
        for page in range(1, 6):
            query = urllib.parse.urlencode(
                {
                    "state": "all",
                    "labels": label,
                    "per_page": "100",
                    "page": str(page),
                    "sort": "updated",
                    "direction": "desc",
                }
            )
            payload = self._request("GET", f"/repos/{self._repo}/issues?{query}")
            if not isinstance(payload, list) or not payload:
                break
            for item in payload:
                if "pull_request" in item:
                    continue
                found.append(
                    TrackerIssue(
                        number=int(item["number"]),
                        state=str(item["state"]),
                        updated_at=str(item.get("updated_at") or ""),
                    )
                )
            if len(payload) < 100:
                break
        return found

    def create(self, title: str, body: str, label: str) -> int:
        payload = self._request(
            "POST",
            f"/repos/{self._repo}/issues",
            {"title": title, "body": body, "labels": [label]},
        )
        return int(payload["number"])

    def comment(self, number: int, body: str) -> None:
        self._request(
            "POST",
            f"/repos/{self._repo}/issues/{number}/comments",
            {"body": body},
        )

    def set_state(self, number: int, state: str) -> None:
        self._request(
            "PATCH",
            f"/repos/{self._repo}/issues/{number}",
            {"state": state},
        )

    def notes(self, number: int) -> list[str]:
        issue = self._request("GET", f"/repos/{self._repo}/issues/{number}")
        texts: list[str] = []
        if isinstance(issue, dict) and issue.get("body"):
            texts.append(str(issue["body"]))
        for page in range(1, 6):
            comments = self._request(
                "GET",
                f"/repos/{self._repo}/issues/{number}/comments?per_page=100&page={page}",
            )
            if not isinstance(comments, list) or not comments:
                break
            texts.extend(str(item.get("body") or "") for item in comments)
            if len(comments) < 100:
                break
        return texts

    def _request(
        self, method: str, path: str, body: dict[str, Any] | None = None
    ) -> Any:
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(
            self._api + path,
            data=data,
            method=method,
            headers={
                "Authorization": f"Bearer {self._token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(
                f"GitHub {method} {path} failed: HTTP {exc.code} {detail}"
            ) from exc
        if not raw:
            return {}
        return json.loads(raw)


def apply_plan(client: TrackerClient, plan: TrackerPlan, label: str) -> str:
    """Perform one tracker plan. Returns the action name.

    A second run of the same night posts the same body. That write is
    skipped. A close or reopen whose note is already present still moves
    the issue state.
    """
    if plan.action == "noop":
        return "noop"
    if plan.action == "create":
        client.create(plan.title, plan.body, label)
        return "create"
    if plan.issue_number is None:
        raise ValueError(f"{plan.action} requires an issue number")
    seen = _body_seen(client, plan.issue_number, plan.body)
    if plan.action == "comment":
        if seen:
            return "noop"
        client.comment(plan.issue_number, plan.body)
        return "comment"
    if plan.action == "reopen":
        client.set_state(plan.issue_number, "open")
        if not seen:
            client.comment(plan.issue_number, plan.body)
        return "reopen"
    if plan.action == "close":
        if not seen:
            client.comment(plan.issue_number, plan.body)
        client.set_state(plan.issue_number, "closed")
        return "close"
    raise ValueError(f"unknown tracker action {plan.action!r}")


def _body_seen(client: TrackerClient, number: int, body: str) -> bool:
    target = body.strip()
    return any(note.strip() == target for note in client.notes(number))


def _verdict(text: str) -> Verdict:
    """The last completion sentence in the log is the comparison result.

    asv prints exactly one of these after the table. ``--show-stderr`` can
    echo an earlier copy from a benchmark, so a decrease mentioned above
    the final sentence does not override a later unchanged or improved line.
    """
    found: list[tuple[int, Verdict]] = []
    for verdict, needle in (
        ("decreased", _DECREASED),
        ("improved", _INCREASED),
        ("unchanged", _UNCHANGED),
    ):
        index = text.rfind(needle)
        if index >= 0:
            found.append((index, verdict))
    if not found:
        return "incomplete"
    found.sort()
    return found[-1][1]


def _parse_rows(text: str) -> tuple[list[BenchmarkRow], str, str]:
    rows, before, after = _parse_markdown_tables(text)
    if rows:
        return rows, before, after
    plain, plain_before, plain_after = _parse_plain_rows(text)
    return plain, before or plain_before, after or plain_after


def _parse_markdown_tables(text: str) -> tuple[list[BenchmarkRow], str, str]:
    lines = text.splitlines()
    rows: list[BenchmarkRow] = []
    before = ""
    after = ""
    index = 0
    while index < len(lines) - 1:
        header = _split_cells(lines[index])
        separator = _split_cells(lines[index + 1]) if index + 1 < len(lines) else None
        if header and separator and _is_separator(separator) and _header_map(header):
            columns = _header_map(header)
            before = before or _sha_from(header[columns["before"]])
            after = after or _sha_from(header[columns["after"]])
            index += 2
            while index < len(lines):
                cells = _split_cells(lines[index])
                if not cells:
                    break
                rows.append(_row_from_cells(cells, columns))
                index += 1
            continue
        index += 1
    return rows, before, after


def _parse_plain_rows(text: str) -> tuple[list[BenchmarkRow], str, str]:
    """Fallback for a whitespace table if asv stops emitting Markdown."""
    rows: list[BenchmarkRow] = []
    pattern = re.compile(r"^\s*([+!-])\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S.*?)\s*$")
    for line in text.splitlines():
        match = pattern.match(line)
        if not match:
            continue
        change, before, after, ratio, raw_name = match.groups()
        name, params = _split_benchmark(raw_name)
        rows.append(BenchmarkRow(change, name, params, before, after, ratio))
    return rows, "", ""


def _split_cells(line: str) -> list[str] | None:
    stripped = line.strip()
    if not stripped.startswith("|"):
        return None
    cells = [cell.strip() for cell in stripped.strip("|").split("|")]
    return cells


def _is_separator(cells: list[str]) -> bool:
    if not cells:
        return False
    return all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in cells)


def _header_map(cells: list[str]) -> dict[str, int] | None:
    found: dict[str, int] = {}
    for index, cell in enumerate(cells):
        key = cell.strip().lower()
        if key.startswith("change"):
            found["change"] = index
        elif key.startswith("before"):
            found["before"] = index
        elif key.startswith("after"):
            found["after"] = index
        elif key.startswith("ratio"):
            found["ratio"] = index
        elif "benchmark" in key:
            found["benchmark"] = index
    needed = ("change", "before", "after", "ratio", "benchmark")
    if any(name not in found for name in needed):
        return None
    return found


def _row_from_cells(cells: list[str], columns: dict[str, int]) -> BenchmarkRow:
    def cell(name: str) -> str:
        index = columns[name]
        if name != "benchmark":
            return cells[index] if index < len(cells) else ""
        if index >= len(cells):
            return ""
        # A benchmark name that itself contains a pipe splits into extra cells.
        return " | ".join(cells[index:])

    change = cell("change").strip()
    if change and change[0] in _WORSE_MARKS | {"-", "*", "x"}:
        change = change[0]
    else:
        change = change[:1]
    name, params = _split_benchmark(cell("benchmark"))
    return BenchmarkRow(
        change=change,
        name=name,
        params=params,
        before=cell("before"),
        after=cell("after"),
        ratio=cell("ratio").replace(" ", ""),
    )


def _split_benchmark(raw: str) -> tuple[str, str]:
    text = raw.strip()
    machine = ""
    suffix = _MACHINE_SUFFIX.search(text)
    if suffix:
        machine = suffix.group(1).strip()
        text = text[: suffix.start()].strip()
    params = ""
    if text.endswith(")") and "(" in text:
        name, rest = text.split("(", 1)
        params = rest[:-1].strip()
        text = name.strip()
    if machine:
        params = f"{params} [{machine}]".strip() if params else f"[{machine}]"
    return text, params


def _sha_from(header: str) -> str:
    match = _SHA_IN_HEADER.search(header)
    return match.group(1) if match else ""


def _choose_issue(issues: list[TrackerIssue]) -> TrackerIssue | None:
    if not issues:
        return None
    opens = [issue for issue in issues if issue.state == "open"]
    pool = opens or issues
    return max(pool, key=lambda issue: issue.updated_at)


def _sha_bullet(label: str, full: str, short: str) -> str:
    if full and short and not full.startswith(short):
        return f"- {label}: `{full}` (table header showed `{short}`)"
    shown = full or short or "unknown"
    return f"- {label}: `{shown}`"


def _regression_body(
    rows: tuple[BenchmarkRow, ...],
    before: str,
    after: str,
    header_before: str,
    header_after: str,
    run_url: str,
    log: str,
    verdict: Verdict,
) -> str:
    lines = [
        "ASV flagged a wall-time regression.",
        "",
        _sha_bullet("Before", before, header_before),
        _sha_bullet("After", after, header_after),
        f"- Run: {run_url or 'unavailable'}",
        "",
    ]
    if rows:
        shown = rows[:_MAX_ROWS]
        lines.extend(
            [
                "| Benchmark | Parameters | Before | After | Ratio |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        lines.extend(_markdown_row(row) for row in shown)
        if len(rows) > len(shown):
            lines.append("")
            lines.append(f"{len(rows) - len(shown)} further decreased row(s) omitted.")
    else:
        lines.append(
            "The log reported a regression, but no decreased benchmark row "
            f"(mark `+` or `!`) was parsed (verdict `{verdict}`)."
        )
        lines.append("")
        lines.append("```")
        lines.append(_excerpt(log))
        lines.append("```")
    return "\n".join(lines) + "\n"


def _recovery_body(verdict: Verdict, before: str, after: str, run_url: str) -> str:
    if verdict == "improved":
        how = f"`{_INCREASED}`"
    else:
        how = f"`{_UNCHANGED}`"
    return (
        "The nightly comparison no longer reports a wall-time regression "
        f"({how}).\n\n"
        f"- Before: `{before or 'unknown'}`\n"
        f"- After: `{after or 'unknown'}`\n"
        f"- Run: {run_url or 'unavailable'}\n\n"
        "Closing this tracker. The next `PERFORMANCE DECREASED` result will "
        "reopen it.\n"
    )


def _markdown_row(row: BenchmarkRow) -> str:
    cells = (row.name, row.params or "none", row.before, row.after, row.ratio)
    return "| " + " | ".join(_md(part) for part in cells) + " |"


def _md(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ").strip()


def _excerpt(log: str) -> str:
    kept = [line for line in log.splitlines() if line.strip()]
    tail = "\n".join(kept[-40:])
    if len(tail) > _MAX_EXCERPT:
        tail = tail[-_MAX_EXCERPT:]
    return tail


def _read_text(path: str) -> str:
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def _write_text(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def _cmd_classify(args: argparse.Namespace) -> int:
    report = parse_comparison(
        _read_text(args.log),
        before_sha=args.before,
        after_sha=args.after,
        run_url=args.run_url,
    )
    payload = {
        "verdict": report.verdict,
        "before_sha": report.before_sha,
        "after_sha": report.after_sha,
        "regression_body": report.regression_body,
        "recovery_body": report.recovery_body,
        "rows": [
            {
                "change": row.change,
                "name": row.name,
                "params": row.params,
                "before": row.before,
                "after": row.after,
                "ratio": row.ratio,
            }
            for row in report.rows
        ],
    }
    _write_text(args.json_out, json.dumps(payload))
    if args.github_output:
        with open(args.github_output, "a", encoding="utf-8") as handle:
            handle.write(f"verdict={report.verdict}\n")
    sys.stdout.write(report.verdict + "\n")
    return 0


def _cmd_apply(args: argparse.Namespace) -> int:
    payload = json.loads(_read_text(args.json_in))
    report = ComparisonReport(
        verdict=payload["verdict"],
        rows=(),
        before_sha=payload.get("before_sha", ""),
        after_sha=payload.get("after_sha", ""),
        before_sha_header="",
        after_sha_header="",
        run_url="",
        regression_body=payload["regression_body"],
        recovery_body=payload["recovery_body"],
    )
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    if not token:
        raise SystemExit("GH_TOKEN or GITHUB_TOKEN is required to update the tracker")
    client = GitHubClient(args.repo, token, api_url=args.api_url)
    issues = client.list_labeled(args.label)
    plan = plan_tracker(report, issues, title=args.title)
    action = apply_plan(client, plan, args.label)
    number = plan.issue_number if plan.issue_number is not None else ""
    sys.stdout.write(f"{action} {number}\n")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    classify = sub.add_parser("classify", help="parse an asv continuous log")
    classify.add_argument("--log", required=True)
    classify.add_argument("--before", default="")
    classify.add_argument("--after", default="")
    classify.add_argument("--run-url", default="")
    classify.add_argument("--json-out", required=True)
    classify.add_argument("--github-output", default="")
    classify.set_defaults(func=_cmd_classify)

    apply = sub.add_parser("apply", help="create, comment, reopen, or close the tracker")
    apply.add_argument("--repo", required=True)
    apply.add_argument("--json-in", required=True)
    apply.add_argument("--label", default=_DEFAULT_LABEL)
    apply.add_argument("--title", default=_TRACKER_TITLE)
    apply.add_argument("--api-url", default="https://api.github.com")
    apply.set_defaults(func=_cmd_apply)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
