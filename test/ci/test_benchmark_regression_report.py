"""Parser and tracker-state tests for the nightly benchmark issue.

The cases feed sample ``asv continuous`` logs through the workflow script
and check the verdict, the comment text, and the in-memory issue state
machine.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

_SCRIPT = (
    Path(__file__).resolve().parents[2] / "scripts" / "benchmark_regression_report.py"
)
_spec = importlib.util.spec_from_file_location("benchmark_regression_report", _SCRIPT)
assert _spec and _spec.loader
report = importlib.util.module_from_spec(_spec)
sys.modules["benchmark_regression_report"] = report
_spec.loader.exec_module(report)

BEFORE = "4c73f5fccbef6abf5a1d6cad9b51cf7afd159317"
AFTER = "799c4e67a3a2b468611e5aa2d47e1ed5b6fb694f"
RUN = "https://github.com/wmayner/pyphi/actions/runs/49454979821"


def _table(
    rows: list[list[str]], *, before: str = "4c73f5fc", after: str = "799c4e67"
) -> str:
    """Build a GitHub-flavored table in the shape asv's compare printer emits.

    The table is written by hand so the test does not need the ``tabulate``
    package. The lowest-direct CI job does not install it.

    Parameters
    ----------
    rows : list of list of str
        Body rows. Each row is change, before, after, ratio, benchmark.
    before : str, optional
        Short hash printed in the before column header.
    after : str, optional
        Short hash printed in the after column header.

    Returns
    -------
    str
        A Markdown table.
    """
    headers = [
        "Change",
        f"Before [{before}] <main>",
        f"After [{after}] <main>",
        "Ratio",
        "Benchmark (Parameter)",
    ]

    def line(cells: list[str]) -> str:
        return "| " + " | ".join(cells) + " |"

    separator = "| " + " | ".join("---" for _ in headers) + " |"
    return "\n".join([line(headers), separator, *(line(row) for row in rows)])


def _parse(text: str, **kwargs: str) -> Any:
    """Parse a sample log with the workflow's default SHAs and run URL.

    Parameters
    ----------
    text : str
        Sample ``asv continuous`` output.
    **kwargs : str
        Overrides for ``before_sha``, ``after_sha``, and ``run_url``.

    Returns
    -------
    ComparisonReport
        The parsed comparison from the workflow script.
    """
    return report.parse_comparison(
        text,
        before_sha=kwargs.get("before_sha", BEFORE),
        after_sha=kwargs.get("after_sha", AFTER),
        run_url=kwargs.get("run_url", RUN),
    )


def test_decreased_table_splits_name_params_and_keeps_shas() -> None:
    """A slowed row keeps the name, parameters, times, ratio, and SHAs."""
    text = "\n".join(
        [
            "Building commit 799c4e67",
            _table(
                [
                    [
                        "+",
                        "28.2±0.5ms",
                        "53.1±0.5ms",
                        "1.88",
                        "layers.Layers.time_grain(basic_iit3_emd, mechanism_mips)",
                    ]
                ]
            ),
            "",
            "SOME BENCHMARKS HAVE CHANGED SIGNIFICANTLY.",
            "PERFORMANCE DECREASED.",
        ]
    )
    parsed = _parse(text)
    assert parsed.verdict == "decreased"
    assert parsed.before_sha == BEFORE
    assert parsed.after_sha == AFTER
    assert len(parsed.rows) == 1
    row = parsed.rows[0]
    assert row.change == "+"
    assert row.name == "layers.Layers.time_grain"
    assert row.params == "basic_iit3_emd, mechanism_mips"
    assert row.before == "28.2±0.5ms"
    assert row.after == "53.1±0.5ms"
    assert row.ratio == "1.88"
    body = parsed.regression_body
    assert "layers.Layers.time_grain" in body
    assert "basic_iit3_emd, mechanism_mips" in body
    assert "28.2±0.5ms" in body
    assert "53.1±0.5ms" in body
    assert "1.88" in body
    assert BEFORE in body
    assert AFTER in body
    assert RUN in body


def test_mixed_change_reports_only_decreased_rows() -> None:
    """A mixed table reports slower rows and new failures, and omits the rest."""
    text = "\n".join(
        [
            _table(
                [
                    ["+", "28.2±0.5ms", "53.1±0.5ms", "1.88", "slow.bench(a, b)"],
                    ["-", "130±3ms", "64.2±0.2ms", "0.49", "fast.bench(grid, sia)"],
                    [
                        "!",
                        "333±3ms",
                        "failed",
                        "n/a",
                        "layers.Layers.time_grain(reducible, mechanism_mips)",
                    ],
                    [" ", "1.00ms", "n/a", "n/a", "micro.Emd.time_emd(4)"],
                ]
            ),
            "PERFORMANCE DECREASED.",
        ]
    )
    parsed = _parse(text)
    assert parsed.verdict == "decreased"
    worsened = [row for row in parsed.rows if row.worsened]
    assert [row.change for row in worsened] == ["+", "!"]
    assert worsened[1].after == "failed"
    assert worsened[1].ratio == "n/a"
    assert "slow.bench" in parsed.regression_body
    assert "failed" in parsed.regression_body
    assert "fast.bench" not in parsed.regression_body
    assert "micro.Emd" not in parsed.regression_body


def test_improved_and_unchanged_sentinels() -> None:
    """An improved or unchanged completion sentence writes a recovery note."""
    improved = _parse(
        _table([["-", "10ms", "4ms", "0.40", "micro.Emd.time_emd(8)"]])
        + "\nPERFORMANCE INCREASED.\n"
    )
    assert improved.verdict == "improved"
    assert improved.recovery_body.count("PERFORMANCE INCREASED") == 1
    assert "reopen" in improved.recovery_body

    unchanged = _parse("Fetching results\nBENCHMARKS NOT SIGNIFICANTLY CHANGED.\n")
    assert unchanged.verdict == "unchanged"
    assert unchanged.rows == ()
    assert "BENCHMARKS NOT SIGNIFICANTLY CHANGED" in unchanged.recovery_body
    assert BEFORE in unchanged.recovery_body
    assert RUN in unchanged.recovery_body


def test_incomplete_log_has_no_sentinel() -> None:
    """A log with no completion sentence is incomplete and is not planned."""
    text = "asv: error: could not build environment for python 3.12\nCommand failed with exit code 1\n"
    parsed = _parse(text)
    assert parsed.verdict == "incomplete"
    with pytest.raises(ValueError, match="no completed comparison"):
        report.plan_tracker(parsed, [])


def test_format_quirks_ansi_crlf_tilde_ratio_and_pipe() -> None:
    """ANSI codes, CRLF, a tilde ratio, and a pipe in a name still parse."""
    table = _table(
        [
            [
                "+",
                "1.00ms",
                "2.50ms",
                "~1.60",
                "bench.with|pipe(param, a)",
            ]
        ]
    )
    colored = "\r\n".join(
        [
            "\x1b[31m" + table.replace("\n", "\r\n") + "\x1b[0m",
            "\x1b[31mPERFORMANCE DECREASED.\x1b[0m",
        ]
    )
    parsed = _parse(colored, before_sha="", after_sha="")
    assert parsed.verdict == "decreased"
    assert parsed.before_sha == "4c73f5fc"
    assert parsed.after_sha == "799c4e67"
    row = next(row for row in parsed.rows if row.worsened)
    assert row.ratio == "~1.60"
    # A pipe inside the name splits the Markdown row; the cells are joined back.
    assert row.name == "bench.with | pipe"
    assert "param, a" in row.params
    assert r"\|" in parsed.regression_body


def test_header_sha_disagreement_is_called_out() -> None:
    """A table header hash that disagrees with the given SHA is named."""
    text = _table(
        [["+", "1", "3", "3.00", "only.bench"]], before="aaaaaaaa", after="bbbbbbbb"
    )
    text += "\nPERFORMANCE DECREASED.\n"
    parsed = _parse(text)
    assert "table header showed `aaaaaaaa`" in parsed.regression_body
    assert BEFORE in parsed.regression_body


def test_plain_whitespace_fallback_and_machine_suffix() -> None:
    """A whitespace row is parsed, and a machine suffix stays in the parameters."""
    text = "\n".join(
        [
            "+  10.0ms  20.0ms  2.00  layers.Layers.time_grain(basic, sia) [mach/py3.13]",
            "PERFORMANCE DECREASED.",
        ]
    )
    parsed = _parse(text)
    assert parsed.verdict == "decreased"
    row = parsed.rows[0]
    assert row.name == "layers.Layers.time_grain"
    assert row.params == "basic, sia [mach/py3.13]"
    assert row.ratio == "2.00"


def test_decreased_without_rows_includes_log_excerpt() -> None:
    """A decrease sentence with no parsed rows quotes a log excerpt."""
    text = "something odd\nPERFORMANCE DECREASED.\n"
    parsed = _parse(text)
    assert parsed.verdict == "decreased"
    assert "no decreased benchmark row" in parsed.regression_body
    assert "something odd" in parsed.regression_body


def test_last_completion_sentence_is_the_verdict() -> None:
    """An earlier copy of a status line, as from --show-stderr, is ignored."""
    noisy = "\n".join(
        [
            "benchmark stderr: PERFORMANCE DECREASED.",
            _table([["-", "10ms", "4ms", "0.40", "micro.Emd.time_emd(8)"]]),
            "BENCHMARKS NOT SIGNIFICANTLY CHANGED.",
        ]
    )
    assert _parse(noisy).verdict == "unchanged"
    assert (
        _parse("PERFORMANCE INCREASED.\nPERFORMANCE DECREASED.\n").verdict == "decreased"
    )
    assert (
        _parse("PERFORMANCE DECREASED.\nBENCHMARKS NOT SIGNIFICANTLY CHANGED.\n").verdict
        == "unchanged"
    )
    assert (
        _parse("BENCHMARKS NOT SIGNIFICANTLY CHANGED.\nPERFORMANCE INCREASED.\n").verdict
        == "improved"
    )


def test_tracker_round_trip_reopens_the_same_issue() -> None:
    """Create, close, and reopen keep a single issue."""
    client = report.RecordingClient()
    decreased = _parse(
        _table([["+", "1ms", "2ms", "2.00", "micro.Emd.time_emd(4)"]])
        + "\nPERFORMANCE DECREASED.\n"
    )
    recovered = _parse("BENCHMARKS NOT SIGNIFICANTLY CHANGED.\n")
    again = _parse("PERFORMANCE DECREASED.\n")

    created = report.plan_tracker(decreased, client.list_labeled("benchmark-regression"))
    assert created.action == "create"
    assert report.apply_plan(client, created, "benchmark-regression") == "create"
    number = client.issues[0].number

    closed = report.plan_tracker(recovered, client.list_labeled("benchmark-regression"))
    assert closed.action == "close"
    assert closed.issue_number == number
    assert "reopen" in closed.body
    report.apply_plan(client, closed, "benchmark-regression")
    assert client.issues[0].state == "closed"

    reopened = report.plan_tracker(again, client.list_labeled("benchmark-regression"))
    assert reopened.action == "reopen"
    assert reopened.issue_number == number
    report.apply_plan(client, reopened, "benchmark-regression")
    assert client.issues[0].state == "open"
    assert [event[0] for event in client.events] == [
        "create",
        "comment",
        "closed",
        "open",
        "comment",
    ]
    assert len(client.issues) == 1


def test_repeating_the_same_night_does_not_comment_twice() -> None:
    """A second pass of the same regression posts no extra comment."""
    client = report.RecordingClient()
    label = "benchmark-regression"
    decreased = _parse(
        _table(
            [
                [
                    "+",
                    "333±1ms",
                    "700±2ms",
                    "2.10",
                    "layers.Layers.time_grain(reducible, mechanism_mips)",
                ]
            ]
        )
        + "\nPERFORMANCE DECREASED.\n"
    )
    first = report.plan_tracker(decreased, client.list_labeled(label))
    assert report.apply_plan(client, first, label) == "create"
    second = report.plan_tracker(decreased, client.list_labeled(label))
    assert second.action == "comment"
    assert report.apply_plan(client, second, label) == "noop"
    assert [event[0] for event in client.events] == ["create"]


def test_close_retry_does_not_repeat_the_note() -> None:
    """Closing again after the note is present still closes, and does not repeat it."""
    client = report.RecordingClient()
    label = "benchmark-regression"
    recovered = _parse("BENCHMARKS NOT SIGNIFICANTLY CHANGED.\n")
    client.issues.append(report.TrackerIssue(7, "open", "0001"))
    client._notes[7] = [recovered.recovery_body]
    plan = report.plan_tracker(recovered, client.list_labeled(label))
    assert plan.action == "close"
    assert report.apply_plan(client, plan, label) == "close"
    assert client.issues[0].state == "closed"
    assert client.events == [("closed", 7, "")]


def test_only_improved_comparison_closes_an_open_tracker() -> None:
    """An improved night, including failed and n/a rows, closes an open tracker."""
    improved = _parse(
        _table(
            [
                ["*", "failed", "1.00ms", "n/a", "micro.Emd.time_emd(4)"],
                [" ", "n/a", "n/a", "n/a", "micro.Emd.time_emd(8)"],
                ["-", "10ms", "4ms", "0.40", "micro.Emd.time_emd(16)"],
            ]
        )
        + "\nPERFORMANCE INCREASED.\n"
    )
    assert improved.verdict == "improved"
    assert [row.change for row in improved.rows if row.worsened] == []
    plan = report.plan_tracker(
        improved, [report.TrackerIssue(143, "open", "2026-12-15")]
    )
    assert plan.action == "close"
    assert "PERFORMANCE INCREASED" in plan.body


def test_new_failure_is_a_decreased_row() -> None:
    """A new failure marked ``!`` is reported with its parameter and ratio."""
    parsed = _parse(
        _table(
            [
                [
                    "!",
                    "333±3ms",
                    "failed",
                    "n/a",
                    "layers.Layers.time_grain(reducible_iit4_2023, mechanism_mips)",
                ]
            ]
        )
        + "\nPERFORMANCE DECREASED.\n"
    )
    assert parsed.verdict == "decreased"
    row = parsed.rows[0]
    assert row.change == "!"
    assert row.name == "layers.Layers.time_grain"
    assert row.params == "reducible_iit4_2023, mechanism_mips"
    assert row.before == "333±3ms"
    assert row.after == "failed"
    assert row.ratio == "n/a"
    assert "failed" in parsed.regression_body


def test_empty_and_partial_logs_are_incomplete() -> None:
    """An empty log, or a table with no completion sentence, is incomplete."""
    assert _parse("").verdict == "incomplete"
    partial = _table([["+", "1ms", "2ms", "2.00", "micro.Emd.time_emd(4)"]])
    assert "PERFORMANCE" not in partial
    assert _parse(partial).verdict == "incomplete"
    with pytest.raises(ValueError, match="no completed comparison"):
        report.plan_tracker(_parse(""), [])


def test_open_issue_is_commented_not_duplicated_and_idle_recovery_is_noop() -> None:
    """An open tracker is commented, and a recovery on a closed one is a no-op."""
    issue = report.TrackerIssue(143, "open", "2026-07-11T09:01:43Z")
    decreased = _parse("PERFORMANCE DECREASED.\n")
    plan = report.plan_tracker(
        decreased, [issue, report.TrackerIssue(99, "closed", "2026-07-01")]
    )
    assert plan.action == "comment"
    assert plan.issue_number == 143

    recovered = _parse("PERFORMANCE INCREASED.\n")
    idle = report.plan_tracker(
        recovered, [report.TrackerIssue(143, "closed", "2026-12-15")]
    )
    assert idle.action == "noop"


def test_classify_cli_writes_json_and_github_output(tmp_path: Path) -> None:
    """The classify command writes the verdict JSON and the GitHub output file.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory for the log and the output files.
    """
    log = tmp_path / "asv.txt"
    log.write_text(
        _table(
            [
                [
                    "+",
                    "333±1ms",
                    "700±2ms",
                    "2.10",
                    "layers.Layers.time_grain(reducible_iit4_2026, mechanism_mips)",
                ]
            ]
        )
        + "\nPERFORMANCE DECREASED.\n",
        encoding="utf-8",
    )
    output = tmp_path / "github.out"
    payload_path = tmp_path / "report.json"
    code = report.main(
        [
            "classify",
            "--log",
            str(log),
            "--before",
            BEFORE,
            "--after",
            AFTER,
            "--run-url",
            RUN,
            "--json-out",
            str(payload_path),
            "--github-output",
            str(output),
        ]
    )
    assert code == 0
    assert "verdict=decreased" in output.read_text(encoding="utf-8")
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    assert payload["rows"][0]["name"] == "layers.Layers.time_grain"
    assert payload["rows"][0]["params"] == "reducible_iit4_2026, mechanism_mips"
    assert payload["rows"][0]["before"] == "333±1ms"
    assert payload["rows"][0]["ratio"] == "2.10"


def test_asv_print_table_round_trip(monkeypatch: pytest.MonkeyPatch) -> None:
    """Feed a table from asv's compare printer back through the parser.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Replaces the benchmark loader and the log flush used by the printer.
    """
    pytest.importorskip("asv")
    from asv.commands import compare

    def _no_benchmarks(_conf: object) -> dict[str, object]:
        return {}

    monkeypatch.setattr(compare.Benchmarks, "load", staticmethod(_no_benchmarks))
    monkeypatch.setattr(compare.log, "flush", lambda: None)

    def results(
        pairs: list[tuple[str, tuple[tuple[str, ...], ...], float | None]],
    ) -> Iterator[tuple[Any, ...]]:
        """Yield asv result rows for the compare printer.

        Parameters
        ----------
        pairs : list of tuple
            Benchmark name, parameter groups, and a timing in seconds.

        Yields
        ------
        tuple
            One row in the shape ``Compare.print_table`` expects.
        """
        for name, params, value in pairs:
            yield (name, params, [value], [None], [None], 1, "mach", "py")

    base = [
        (
            "layers.Layers.time_grain",
            (("reducible_iit4_2023",), ("mechanism_mips",)),
            0.333,
        ),
        ("layers.Layers.time_grain", (("reducible_iit4_2023",), ("sia",)), 0.00053),
    ]
    head = [
        (
            "layers.Layers.time_grain",
            (("reducible_iit4_2023",), ("mechanism_mips",)),
            0.700,
        ),
        ("layers.Layers.time_grain", (("reducible_iit4_2023",), ("sia",)), 0.00050),
    ]
    import io
    from contextlib import redirect_stdout

    buffer = io.StringIO()
    with redirect_stdout(buffer):
        worsened, improved = compare.Compare.print_table(
            object(),
            BEFORE,
            AFTER,
            factor=1.5,
            split=False,
            resultset_1=results(base),
            resultset_2=results(head),
            only_changed=True,
            sort="ratio",
            use_stats=False,
            commit_names={BEFORE: "main", AFTER: "main"},
        )
    assert worsened is True
    assert improved is False
    text = buffer.getvalue() + "\nPERFORMANCE DECREASED.\n"
    parsed = _parse(text, before_sha="", after_sha="")
    assert parsed.verdict == "decreased"
    assert parsed.before_sha == BEFORE[:8]
    slowed = next(row for row in parsed.rows if row.worsened)
    assert slowed.name == "layers.Layers.time_grain"
    assert "reducible_iit4_2023" in slowed.params
    assert "mechanism_mips" in slowed.params
    assert slowed.before.startswith("0.333")
    assert slowed.after.startswith("0.7")
    assert float(slowed.ratio) == pytest.approx(0.700 / 0.333, rel=1e-3)
