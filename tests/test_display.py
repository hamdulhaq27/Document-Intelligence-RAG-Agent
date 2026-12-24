"""Tests for app/display.py: untrusted text must not become images or disguised links."""

from app.display import format_answer, format_pages, plain


def test_citations_are_highlighted():
    assert format_answer("14 days[S1].") == "14 days :yellow-background[**S1**]."
    assert (
        format_answer("Yes [S1, S3]") == "Yes :yellow-background[**S1**] :yellow-background[**S3**]"
    )


def test_an_image_in_an_answer_is_switched_off():
    picture = "!" + "[x](https://attacker.example/?q=secret)"

    shown = format_answer(f"Done {picture}")

    assert r"\!\[x\]" in shown
    assert "](" not in shown


def test_an_answer_keeps_bold_text_and_lists():
    assert format_answer("**Rules**\n- one\n- two") == "**Rules**\n- one\n- two"


def test_prices_do_not_become_a_formula():
    assert format_answer("$5 or $6") == r"\$5 or \$6"


def test_a_filename_is_shown_exactly_as_written():
    assert plain("my_file*[x](y).pdf") == r"my\_file\*\[x\]\(y\)\.pdf"


def test_page_labels():
    assert format_pages(5, 5) == "page 5"
    assert format_pages(5, 6) == "pages 5-6"
    assert format_pages(None, None) == ""
