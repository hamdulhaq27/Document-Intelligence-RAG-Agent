"""The DocuMind web page. Start it with: streamlit run streamlit_app.py

Streamlit runs this whole file again after every click. Two things survive:
start_site() is kept once for the whole site, and st.session_state once per visitor.
"""

import base64
import logging
import threading
from pathlib import Path

import streamlit as st
from streamlit.runtime import get_instance
from streamlit.runtime.scriptrunner import get_script_run_ctx

from app import config
from app.answering import Answer, AnswerServiceError, InvalidQuestionError
from app.display import format_answer, format_pages, label_badge, plain
from app.embeddings import Embedder
from app.ingestion import IngestionError
from app.llm import MissingApiKeyError, make_llm
from app.registry import DuplicateDocumentError
from app.vector_store import SearchResult
from app.visits import DailyLimit, QuestionLimitError, Visit, VisitKeeper, delete_old_visits

logger = logging.getLogger("documind.page")

ASSETS = Path(__file__).parent / "assets"
SAMPLE_FILE = ASSETS / "store-policy.txt"
SAMPLE_QUESTIONS = ["How long do refunds take?", "Can I return an opened game?"]


# ---------- what survives a rerun ----------


@st.cache_resource(show_spinner="Starting DocuMind. The first start takes a minute...")
def start_site() -> VisitKeeper:
    """Load what every visitor shares. The keeper hands each one a private visit."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    delete_old_visits(config.VISITS_DIR)
    llm = make_llm(
        config.GROQ_API_KEY,
        config.LLM_MODEL,
        config.LLM_REASONING_EFFORT,
        config.LLM_TIMEOUT_SECONDS,
        config.LLM_MAX_RETRIES,
        config.MAX_ANSWER_TOKENS,
    )
    embedder = Embedder(config.EMBEDDING_MODEL, config.EMBEDDING_REVISION)
    daily_limit = DailyLimit(config.MAX_QUESTIONS_PER_DAY)
    keeper = VisitKeeper(
        start_visit=lambda: Visit(config.VISITS_DIR, embedder, llm, daily_limit),
        is_connected=get_instance().is_active_session,
    )
    threading.Thread(target=keeper.run_forever, daemon=True).start()
    return keeper


def current_visit() -> Visit:
    """This browser session's private visit."""
    context = get_script_run_ctx()
    assert context is not None  # always set while Streamlit runs this file
    return start_site().get(context.session_id)


# ---------- actions ----------


def add_document(visit: Visit, file_bytes: bytes, filename: str) -> str | None:
    """Add one file. Returns its id, or None after saving an error to show."""
    try:
        with st.spinner("Reading the document..."):
            result = visit.documents.ingest(file_bytes, filename)
    except IngestionError as error:
        st.session_state.upload_error = error.message
    except DuplicateDocumentError as error:
        st.session_state.upload_error = str(error)
    except Exception:
        logger.exception("Upload failed")
        st.session_state.upload_error = "Something went wrong while reading this file."
    else:
        st.session_state.upload_warnings = result.warnings
        return result.document_id
    return None


def delete_document(visit: Visit, document_id: str) -> None:
    visit.documents.delete_document(document_id)
    # Also remove past answers that show text from the deleted document.
    st.session_state.answers = [
        (question, answer)
        for question, answer in st.session_state.answers
        if all(chunk.document_id != document_id for chunk in answer.candidates)
    ]


def ask(visit: Visit, question: str) -> None:
    try:
        with st.spinner("Searching your documents..."):
            answer = visit.ask(question)
    except (InvalidQuestionError, QuestionLimitError, AnswerServiceError) as error:
        st.session_state.question_error = error.message
    except Exception:
        logger.exception("Question failed")
        st.session_state.question_error = "Something went wrong. Please try again."
    else:
        st.session_state.answers.insert(0, (question.strip(), answer))


# ---------- parts of the page ----------


def show_header() -> None:
    picture = base64.b64encode((ASSETS / "hero.svg").read_bytes()).decode()
    st.html(
        f"""<div class="hero"><div><div class="name"><i></i>DocuMind</div>
        <h1>Answers you can check against the page</h1>
        <p>Add your PDFs and text files, ask a question in plain English, and see the exact
        passage behind every answer.</p></div>
        <img alt="A highlighted line on a page, linked to the answer it supports"
        src="data:image/svg+xml;base64,{picture}"></div>"""
    )


def show_documents(visit: Visit) -> None:
    st.subheader("Your documents", anchor=False)
    documents = visit.registry.list_documents()
    for document in documents:
        with st.container(
            key=f"document_{document.document_id}", horizontal=True, vertical_alignment="center"
        ):
            is_pdf = document.file_type == ".pdf"
            st.badge("PDF" if is_pdf else "TXT", color="red" if is_pdf else "green")
            size = f"{document.page_count} pages, " if is_pdf else ""
            details = f"{size}{document.chunk_count} passages"
            st.markdown(f"**{plain(document.filename)}**  \n:small[{details}]", width="stretch")
            st.button(
                "",
                key=f"delete_{document.document_id}",
                icon=":material/delete:",
                type="tertiary",
                help="Delete this document",
                on_click=delete_document,
                args=(visit, document.document_id),
            )

    # A new key empties the upload box after each file, so a rerun can't add it twice.
    upload_number = st.session_state.upload_number
    file = st.file_uploader(
        f"Add a PDF or TXT file (up to {config.MAX_DOCUMENTS_PER_VISIT} files)",
        type=["pdf", "txt"],
        key=f"upload_{upload_number}",
    )
    if file is not None:
        add_document(visit, file.getvalue(), file.name)
        st.session_state.upload_number += 1
        st.rerun()

    if not documents and st.button("Try a sample document", icon=":material/auto_stories:"):
        st.session_state.sample_id = add_document(visit, SAMPLE_FILE.read_bytes(), SAMPLE_FILE.name)
        st.rerun()

    if message := st.session_state.pop("upload_error", None):
        st.error(plain(message))
    for warning in st.session_state.pop("upload_warnings", []):
        st.warning(plain(warning))
    st.caption(
        "Private to this visit, and deleted a few minutes after you close the page. Matching "
        "passages go to Groq, an outside AI service, so please don't upload confidential files."
    )


def show_question_box(visit: Visit) -> None:
    st.subheader("Ask a question", anchor=False)
    document_ids = [document.document_id for document in visit.registry.list_documents()]
    can_ask = bool(document_ids) and visit.questions_left > 0

    with st.form("question_form", border=False, clear_on_submit=True):
        typed = st.text_area(
            "Your question",
            placeholder="Ask in your own words" if document_ids else "Add a document first",
            max_chars=config.MAX_QUESTION_CHARS,
            height=112,
            disabled=not can_ask,
        )
        with st.container(horizontal=True, vertical_alignment="center"):
            submitted = st.form_submit_button(
                "Find the answer", type="primary", icon=":material/search:", disabled=not can_ask
            )
            if document_ids:
                st.caption(
                    f"{visit.questions_left} of {config.MAX_QUESTIONS_PER_VISIT} questions left"
                )
    question = typed if submitted else None

    if can_ask and st.session_state.get("sample_id") in document_ids:
        st.caption("Questions to try on the sample")
        with st.container(horizontal=True):
            for sample_question in SAMPLE_QUESTIONS:
                if st.button(sample_question):
                    question = sample_question

    if question is not None:
        ask(visit, question)
        st.rerun()
    if message := st.session_state.pop("question_error", None):
        st.error(plain(message))


def show_steps() -> None:
    st.html(
        f"""<div class="steps">
        <div><b>1. Add a document</b>Up to {config.MAX_DOCUMENTS_PER_VISIT} files,
        {config.MAX_UPLOAD_MB} MB each. Reading one takes a few seconds.</div>
        <div><b>2. Ask a question</b>DocuMind searches by meaning, so your words don't have to
        match the file.</div>
        <div><b>3. Check the proof</b>Each answer shows its passage and page. If nothing supports
        an answer, it says so.</div></div>"""
    )


def show_answer(number: int, question: str, answer: Answer) -> None:
    with st.container(key=f"answer_{number}"):
        if answer.status == "answered":
            left, right = st.columns([5, 6], gap="large")
            with left:
                st.subheader(plain(question), anchor=False)
                st.markdown(format_answer(answer.text))
            with right:
                for citation in answer.citations:
                    with st.container(key=f"passage_{number}_{citation.label}"):
                        pages = format_pages(citation.page_start, citation.page_end)
                        source = f"**{plain(citation.filename)}**" + (f", {pages}" if pages else "")
                        st.markdown(f"{label_badge(citation.label)} {source}")
                        show_passage(citation.excerpt)
                        show_similarity(citation.similarity)
        else:
            st.subheader(plain(question), anchor=False)
            st.markdown(f":material/search_off: **No answer found.** {plain(answer.text)}")

        if answer.candidates:
            with st.expander(f"See the {len(answer.candidates)} closest passages"):
                for chunk in answer.candidates:
                    show_candidate(chunk)


def show_candidate(chunk: SearchResult) -> None:
    pages = format_pages(chunk.page_start, chunk.page_end)
    used = chunk.similarity >= config.MIN_SIMILARITY
    st.markdown(f"**{plain(chunk.filename)}**" + (f", {pages}" if pages else ""))
    show_passage(chunk.text)
    show_similarity(chunk.similarity, "" if used else ", too low to use")


def show_passage(text: str) -> None:
    # st.text never reads Markdown, so document text can't add links or images.
    st.text(text.replace("\n\n", "\n"))


def show_similarity(similarity: float, note: str = "") -> None:
    st.progress(min(max(similarity, 0.0), 1.0), text=f"Similarity {similarity:.2f}{note}")


# ---------- the page itself ----------


def main() -> None:
    st.set_page_config(page_title="DocuMind", page_icon=":material/find_in_page:", layout="wide")
    st.html(ASSETS / "style.css")
    show_header()
    st.session_state.setdefault("answers", [])
    st.session_state.setdefault("upload_number", 0)

    try:
        visit = current_visit()
    except MissingApiKeyError:
        logger.error("GROQ_API_KEY is not set")
        st.error("DocuMind is not set up yet. Please come back later.")
        st.stop()

    with st.container(key="desk"):
        left, right = st.columns(2, gap="large")
        with left:
            show_documents(visit)
        with right:
            show_question_box(visit)

    answers = st.session_state.answers
    if not answers and not visit.registry.list_documents():
        show_steps()
    for position, (question, answer) in enumerate(answers):
        show_answer(len(answers) - position, question, answer)


main()
