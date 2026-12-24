"""Prepares untrusted text for the web page.

Streamlit turns Markdown into images, links and formulas. Filenames, questions
and answers must not be able to do that: an image address inside an answer
could send private text to someone else's server as soon as it is shown.
"""

import re

_MARKDOWN_SYMBOLS = re.compile(r"([\\`*_{}\[\]()<>#+\-.!|~$:])")
# Answers may keep bold text, lists and code. These symbols build images,
# links with misleading names, HTML and formulas, so they are switched off.
_RISKY_SYMBOLS = re.compile(r"([\\\[\]()<>!$])")
_CITATION = re.compile(r"\s*\\\[(S\d+(?:, S\d+)*)\\\]")


def plain(text: str) -> str:
    """Escape every Markdown symbol, so the text appears exactly as written."""
    return _MARKDOWN_SYMBOLS.sub(r"\\\1", " ".join(text.split()))


def format_answer(text: str) -> str:
    """Make a checked answer safe to show, with its citations highlighted.

    A web address in the text still becomes a link, but its real target is
    always visible and nothing is loaded until the visitor clicks it.
    """
    # The model likes special hyphens and spaces that some fonts draw badly.
    text = text.replace("\u2011", "-").replace("\u202f", " ")
    text = _RISKY_SYMBOLS.sub(r"\\\1", text)
    return _CITATION.sub(_highlight, text)


def _highlight(match: re.Match[str]) -> str:
    return "".join(f" {label_badge(label)}" for label in match.group(1).split(", "))


def label_badge(label: str) -> str:
    """The yellow S1 mark, used in answers and beside their passages."""
    return f":yellow-background[**{label}**]"


def format_pages(first: int | None, last: int | None) -> str:
    """'page 5', 'pages 5-6', or nothing for a TXT file, which has no pages."""
    if first is None:
        return ""
    return f"page {first}" if last in (None, first) else f"pages {first}-{last}"
