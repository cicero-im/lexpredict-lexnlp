"""Features that tell the section model how each line is numbered.

A section start is mostly a matter of numbering: "4." after "3." starts a section, while
the same "4." in a table, a contents list or a list inside an exhibit does not. So each line
is described by its own marker ("4.", "4.1", "(a)", "ARTICLE IV", "Exhibit B"), by the
sequence of markers it belongs to, and by the lines around it.

The trainer and ``get_sections`` both use this module, so a model always reads the features
it was trained on.
"""

__author__ = "ContraxSuite, LLC; LexPredict, LLC"
__copyright__ = "Copyright 2015-2021, ContraxSuite, LLC"
__license__ = "https://github.com/LexPredict/lexpredict-lexnlp/blob/2.3.0/LICENSE"
__version__ = "2.3.0"
__maintainer__ = "LexPredict, LLC"
__email__ = "support@contraxsuite.com"


import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from typing import NamedTuple

import numpy
import pandas

ROMAN_DIGITS = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100}
ATTACHMENTS = {"exhibit", "schedule", "annex", "addendum", "attachment", "appendix"}
NUMBERED_WORDS = {"article", "section", "item"}
STYLES = (
    "attachment",
    "article",
    "article.",
    "section",
    "section.",
    "item",
    "item.",
    "word",
    "1",
    "1.",
    "1.1",
    "1.1.1",
    "(1)",
    "(a)",
    "(i)",
    "A.",
    "I.",
)
STYLE_CODES = {style: code for code, style in enumerate(STYLES, 1)}
TOP_STYLES = ("1.", "1", "article", "section")
# Stands for "no such line in the document" where a feature is a distance in lines.
NOWHERE = 9999

WORD_MARKER = re.compile(
    r"(exhibit|schedule|annex|addendum|attachment|appendix|article|section|item|part|paragraph)\b"
    r"[\s:.\-]*[\"\u201c\u201d']?\s*([A-Za-z]{1,5}\b|\d+(?:\.\d+)*)?[\"\u201c\u201d']?",
    re.IGNORECASE,
)
NUMBER_MARKER = re.compile(r"(\()?(\d{1,3}(?:\.\d{1,3})*)([.)]*)(?=\s|$|[A-Za-z\"\u201c])")
LETTER_MARKER = re.compile(r"(\()?([a-z]{1,4}|[A-Z]{1,4})([.)]+)(?=\s|$|[A-Za-z\"\u201c])")
RUN_IN_TITLE = re.compile(r"[^.:]{2,70}[.:](\s|$)")
CONTENTS_HINT = re.compile(r"(\.\s?){4,}|\s{3,}\d{1,3}$|\t\d{1,3}$")
# "Term ........ 12": dot leaders up to a page number.
CONTENTS_ENTRY = re.compile(r"(?:\.\s?){4,}\s*(?:\d{1,3}|[ivxl]{1,6})$", re.IGNORECASE)
OPEN_ENDING = re.compile(r"\b(section|sections|article|paragraph|exhibit|schedule|and|or|of|to|the|in|under)$", re.I)
PAGE_NUMBER = re.compile(r"-?\s*\d{1,3}\s*-?")


class Marker(NamedTuple):
    """The number, letter or word that opens a line."""

    style: str
    parent: str  # "4.1" for "4.1.2"
    value: int
    end: int  # where the text after the marker starts

    @property
    def depth(self) -> int:
        """1 for "4.", 2 for "4.1", 3 for "4.1.2"."""
        return self.parent.count(".") + 2 if self.parent else 1


class Run:
    """Markers of one style that count up one by one: 1, 2, 3."""

    def __init__(self, style: str, first: int):
        self.style = style
        self.first = first
        self.last = first
        self.lines: list[int] = []

    def measure(self, line_count: int, starts: numpy.ndarray, ends: numpy.ndarray) -> None:
        """Compare this run with the long runs, given by their first and last lines."""
        start, end = self.lines[0], self.lines[-1]
        self.span = (end - start) / line_count
        self.gap = (end - start) / max(1, len(self.lines) - 1)
        self.inside = int(((starts < start) & (end < ends)).sum())
        self.holds = int(((start < starts) & (ends < end)).sum())
        self.overlap = int(((starts < start) & (start < ends)).sum())


def roman_value(numeral: str) -> int | None:
    numeral = numeral.lower()
    if not numeral or any(c not in ROMAN_DIGITS for c in numeral):
        return None
    values = [ROMAN_DIGITS[c] for c in numeral]
    return sum(-a if b > a else a for a, b in zip(values, [*values[1:], 0], strict=True))


def parse_marker(line: str) -> Marker | None:
    """Read the marker at the start of a stripped line."""
    if match := WORD_MARKER.match(line):
        word, number = match[1].lower(), match[2] or ""
        if word in ATTACHMENTS:
            single = len(number) == 1 and number.isalpha()
            value = ord(number.upper()) - 64 if single else int(number) if number.isdecimal() else 0
            return Marker("attachment", word, value, match.end())
        if word in NUMBERED_WORDS and number:
            if number[0].isdecimal():
                *parents, last = number.split(".")
                return Marker(f"{word}." if parents else word, ".".join(parents), int(last), match.end())
            if value := roman_value(number):
                return Marker(word, "", value, match.end())
        return Marker("word", word, 0, match.end())
    if match := NUMBER_MARKER.match(line):
        *parents, last = match[2].split(".")
        if match[3].startswith(")"):
            style = "(1)"
        elif not parents and not match[3]:
            style = "1"
        else:
            style = ("1.", "1.1", "1.1.1")[min(len(parents), 2)]
        return Marker(style, ".".join(parents), int(last), match.end())
    if match := LETTER_MARKER.match(line):
        letters = match[2]
        if len(letters) == 1:
            return Marker("(a)" if letters.islower() else "A.", "", ord(letters.lower()) - 96, match.end())
        if value := roman_value(letters):
            return Marker("(i)" if letters.islower() else "I.", "", value, match.end())
    return None


class _Places:
    """Where each marker occurs, to find the nearest one before or after a line."""

    def __init__(self, markers: list[Marker | None]):
        self.lines: dict[tuple[str, str, int], list[int]] = defaultdict(list)
        for i, marker in enumerate(markers):
            if marker:
                self.lines[marker[:3]].append(i)

    def before(self, line: int, style: str, parent: str, value: int) -> int:
        places = self.lines.get((style, parent, value), [])
        k = bisect_left(places, line)
        return line - places[k - 1] if k else NOWHERE

    def after(self, line: int, style: str, parent: str, value: int) -> int:
        places = self.lines.get((style, parent, value), [])
        k = bisect_right(places, line)
        return places[k] - line if k < len(places) else NOWHERE


def _is_upper(text: str) -> bool:
    return bool(text) and text == text.upper()


def _capital_share(words: list[str]) -> float:
    return sum(word[0].isupper() for word in words) / len(words) if words else 0


def _normalized(text: str) -> str:
    return re.sub(r"[\W_]+", " ", text).strip().lower()


def _run_style(line: str, marker: Marker) -> str:
    """Keep "1)" apart from "(1)": a document may use them for different lists."""
    return "1)" if marker.style == "(1)" and not line.startswith("(") else marker.style


def _find_runs(stripped: list[str], markers: list[Marker | None]) -> tuple[list[Run], list[Run | None]]:
    runs: list[Run] = []
    run_of: list[Run | None] = [None] * len(markers)
    # The latest run that ended at each number, so a stray marker does not cut a run short.
    open_runs: dict[tuple[str, str, int], Run] = {}
    for i, marker in enumerate(markers):
        if not marker or marker.style == "word":
            continue
        style = _run_style(stripped[i], marker)
        run = open_runs.pop((style, marker.parent, marker.value - 1), None)
        if run is None:
            run = Run(style, marker.value)
            runs.append(run)
        run.lines.append(i)
        run.last = marker.value
        open_runs[style, marker.parent, marker.value] = run
        run_of[i] = run
    return runs, run_of


def _find_twins(stripped: list[str], markers: list[Marker | None]) -> dict[int, tuple[int, int]]:
    """For each heading, how many times it appears before and after: a contents list repeats them all."""
    groups = defaultdict(list)
    for i, marker in enumerate(markers):
        if marker:
            title = re.sub(r"[\W\d_]+", "", stripped[i][marker.end :]).lower()[:12]
            if len(title) >= 4:
                groups[marker.style.rstrip("."), marker.value, title].append(i)
    return {i: (k, len(group) - 1 - k) for group in groups.values() for k, i in enumerate(group)}


def _find_lines_that_open_subsections(markers: list[Marker | None]) -> list[bool]:
    """Find the headings followed by their own first subsection: "SECTION 2." and then "2.01"."""
    opens = [False] * len(markers)
    following = None
    for i in reversed(range(len(markers))):
        marker = markers[i]
        if not marker:
            continue
        if marker.style in TOP_STYLES:
            opens[i] = following is not None and following.parent == str(marker.value) and following.value <= 1
        elif marker.style in ("1.1", "section."):
            following = marker
    return opens


def _neighbours(stripped: list[str]) -> tuple[list[int], list[int]]:
    """The nearest lines with text before and after each line."""
    count = len(stripped)
    before, after = [-1] * count, [count] * count
    last = -1
    for i in range(count):
        before[i] = last
        if stripped[i]:
            last = i
    last = count
    for i in reversed(range(count)):
        after[i] = last
        if stripped[i]:
            last = i
    return before, after


def build_section_features(lines: list[str]) -> pandas.DataFrame:
    """Describe every line of a document, one row per line."""
    count = len(lines)
    stripped = [line.strip() for line in lines]
    markers = [parse_marker(line) for line in stripped]
    places = _Places(markers)
    styles = Counter(marker.style for marker in markers if marker)
    marked = max(1, sum(styles.values()))
    repeats = Counter(_normalized(line) for line in stripped if line)
    with_decimals = {marker.parent.split(".")[0] for marker in markers if marker and marker.style == "1.1"}
    before, after = _neighbours(stripped)
    marked_so_far = numpy.cumsum([0, *(marker is not None for marker in markers)])

    runs, run_of = _find_runs(stripped, markers)
    long_runs = [run for run in runs if len(run.lines) >= 3 and run.first <= 2]
    starts = numpy.array([run.lines[0] for run in long_runs], dtype=int)
    ends = numpy.array([run.lines[-1] for run in long_runs], dtype=int)
    for run in runs:
        run.measure(count, starts, ends)
    spans = numpy.array([run.span for run in long_runs], dtype=float)
    widest = spans.max() if long_runs else 0
    top_style = next((run.style for run in long_runs if run.span >= widest), None)
    restarts = Counter(run.style for run in runs if run.first == 1)
    twins = _find_twins(stripped, markers)

    rows = []
    last_value: dict[str, int] = {}
    open_number = None
    for i, (line, marker, run) in enumerate(zip(stripped, markers, run_of, strict=True)):
        rest = line[marker.end :].strip(" .:-\t") if marker else line
        words = re.findall(r"[A-Za-z]+", rest)
        title = RUN_IN_TITLE.match(rest)
        previous_line = stripped[before[i]] if before[i] >= 0 else ""
        next_line = stripped[after[i]] if after[i] < count else ""
        previous_marker = markers[before[i]] if before[i] >= 0 else None
        next_marker = markers[after[i]] if after[i] < count else None
        indent = len(lines[i]) - len(lines[i].lstrip()) if line else -1
        has_letters = any(c.isalpha() for c in line)
        twins_before, twins_after = twins.get(i, (0, 0))
        row = {
            # The marker
            "style": STYLE_CODES[marker.style] if marker else 0,
            "value": marker.value if marker else -1,
            "depth": marker.depth if marker else 0,
            "closing_bracket_only": bool(marker) and _run_style(line, marker) == "1)",
            "style_share": styles[marker.style] / marked if marker else 0,
            "style_count": styles[marker.style] if marker else 0,
            "previous_number": places.before(i, *marker[:2], marker.value - 1) if marker else NOWHERE,
            "next_number": places.after(i, *marker[:2], marker.value + 1) if marker else NOWHERE,
            "same_number_before": places.before(i, *marker[:3]) if marker else NOWHERE,
            "same_number_after": places.after(i, *marker[:3]) if marker else NOWHERE,
            "same_number_count": len(places.lines[marker[:3]]) if marker else 0,
            "step": marker.value - last_value[marker.style] if marker and marker.style in last_value else -99,
            "parent_open": bool(marker) and marker.style == "1.1" and marker.parent == str(open_number),
            "has_decimals": bool(marker) and marker.style in TOP_STYLES and str(marker.value) in with_decimals,
            # The run of markers it belongs to
            "run_length": len(run.lines) if run else 0,
            "run_first": run.first if run else -1,
            "run_span": run.span if run else -1,
            "run_gap": run.gap if run else -1,
            "run_inside": run.inside if run else -1,
            "run_holds": run.holds if run else -1,
            "run_overlap": run.overlap if run else -1,
            "run_restarts": restarts[run.style] if run else 0,
            "run_is_widest": bool(run) and len(run.lines) >= 3 and run.span >= widest,
            "run_to_widest": run.span / widest if run and widest else 0,
            "inside_wider_runs": int(((starts < i) & (i < ends) & (spans > run.span)).sum()) if run else 0,
            # The text of the line
            "rest_length": len(rest),
            "rest_upper": _is_upper(rest) and any(c.isalpha() for c in rest),
            "rest_starts_upper": rest[:1].isupper(),
            "rest_starts_lower": rest[:1].islower(),
            "rest_words": len(words),
            "rest_capital_share": _capital_share(words),
            "run_in_title": bool(title),
            "run_in_title_capital_share": _capital_share(re.findall(r"[A-Za-z]{4,}", title[0])) if title else 0,
            "contents_hint": bool(CONTENTS_HINT.search(line)),
            "ends_with_digit": line[-1:].isdigit(),
            "ends_with_colon": line[-1:] == ":",
            "ends_with_stop": line[-1:] == ".",
            "starts_with_quote": line[:1] in ('"', "\u201c", "'"),
            "repeats": repeats[_normalized(line)] if line else 0,
            "twins_before": twins_before,
            "twins_after": twins_after,
            "length": len(line),
            "indent": indent,
            "centered": indent > 15,
            "upper": _is_upper(line) and has_letters,
            "digits": sum(c.isdigit() for c in line),
            "letter_share": sum(c.isalpha() for c in line) / max(1, len(line)),
            "underscores": line.count("_"),
            # The lines around it
            "blank_before": min(i - before[i] - 1, 9),
            "blank_after": min(after[i] - i - 1, 9),
            "previous_ending": _ending(previous_line),
            "previous_open": bool(OPEN_ENDING.search(previous_line)),
            "previous_length": len(previous_line),
            "previous_upper": _is_upper(previous_line),
            "previous_style": STYLE_CODES[previous_marker.style] if previous_marker else 0,
            "next_length": len(next_line),
            "next_upper": _is_upper(next_line),
            "next_starts_lower": next_line[:1].islower(),
            "next_style": STYLE_CODES[next_marker.style] if next_marker else 0,
            "markers_nearby": int(marked_so_far[min(count, i + 7)] - marked_so_far[max(0, i - 6)]),
            "page_mark": "<page>" in (previous_line + next_line).lower() or bool(PAGE_NUMBER.fullmatch(line)),
            # The document
            "position": i / count,
            "line_count": count,
            "top_style": STYLE_CODES.get(top_style, 0),
            "document_numbers": min(styles["1."], 50),
            "document_decimals": min(styles["1.1"], 50),
            "document_letters": min(styles["(a)"], 50),
            "document_articles": min(styles["article"], 50),
            "document_sections": min(styles["section"], 50),
        }
        rows.append(row)
        if marker:
            last_value[marker.style] = marker.value
            if marker.style in TOP_STYLES:
                open_number = marker.value
    return pandas.DataFrame(rows).astype(float)


def _ending(line: str) -> int:
    if not line:
        return 0
    if line[-1] in ".;:":
        return 1
    if line[-1] == ",":
        return 2
    return 3 if line[-1].isalnum() else 4


def find_lines_that_cannot_start_a_section(lines: list[str]) -> numpy.ndarray:
    """
    Mark clauses of three levels or more (1.1.1) and the entries of a contents list.

    A section starts at an article, a section or a decimal subsection (1.1). The model is
    not asked about these lines, whatever score it gives them.
    """
    stripped = [line.strip() for line in lines]
    markers = [parse_marker(line) for line in stripped]
    _, after = _neighbours(stripped)
    excluded = numpy.zeros(len(lines), dtype=bool)
    for i, marker in enumerate(markers):
        if not marker:
            continue
        # A long entry wraps, and the page number is then on the next line.
        following = after[i]
        wraps = following < len(lines) and not markers[following] and bool(CONTENTS_ENTRY.search(stripped[following]))
        excluded[i] = marker.depth >= 3 or bool(CONTENTS_ENTRY.search(stripped[i])) or wraps
    return excluded


def find_lines_that_must_start_a_section(lines: list[str]) -> numpy.ndarray:
    """
    Mark the headings like "SECTION 2. Fees" or "ARTICLE II" whose own 2.01 comes next.

    The sample documents hold too few of them for the model to learn this reliably.
    """
    stripped = [line.strip() for line in lines]
    markers = [parse_marker(line) for line in stripped]
    opens = _find_lines_that_open_subsections(markers)
    certain = numpy.zeros(len(lines), dtype=bool)
    for i, marker in enumerate(markers):
        if marker and opens[i] and marker.style in ("article", "section"):
            rest = stripped[i][marker.end :].strip(" .:-\t")
            set_apart = i == 0 or not stripped[i - 1]
            certain[i] = set_apart and not rest[:1].islower()
    return certain & ~find_lines_that_cannot_start_a_section(lines)
