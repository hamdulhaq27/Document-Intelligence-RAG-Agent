# Runbook

What to do when the live site needs attention. The site runs on [Streamlit Community Cloud](https://share.streamlit.io) and follows the `main` branch.

## Is it working?

1. Open https://document-rag-agent.streamlit.app/. If it is asleep, press the wake-up button and wait about a minute.
2. Press **Try a sample document**, then **How long do refunds take?**
3. You should get "within 5 working days", with the passage beside it.

This checks everything at once: the page, the embedding model, the vector store and Groq.

## Publish a change

1. Run `ruff format .`, `ruff check .`, `mypy` and `python -m pytest`.
2. Push to `main`, and wait for the green tick under **Actions** on GitHub.
3. The site updates by itself. If `requirements.txt` changed, this takes a few minutes.
4. Repeat the check above.

The site updates even if the checks fail, so run them **before** you push.

## Undo a bad change

```powershell
git revert HEAD
git push
```

This adds a new commit that cancels the last one. Don't rewrite the history of `main`.

## Problems

Find the logs on Community Cloud under **Manage app**, at the bottom right of the live page while you are signed in.

| What you see | Likely cause | What to do |
|---|---|---|
| "Groq rejected the API key" | The key was deleted or mistyped | Create a new key, then update the secret (see below) |
| "Groq is limiting requests" | More than 8,000 tokens in one minute | Wait a minute. If it happens often, lower `TOP_K` |
| "DocuMind has reached its question limit for today" | The site used its daily questions | It resets at midnight UTC (5 am in Pakistan) |
| "Groq returned an error (status 404)" | The model was retired | Pick a current model from [Groq's list](https://console.groq.com/docs/models), set `LLM_MODEL`, then run `python -m evaluation.answers` before you trust it |
| "Could not reach Groq" | A Groq or network outage | Check [groqstatus.com](https://groqstatus.com) and wait |
| The page says "Oh no" | An error at the start, or no memory left | Read the logs. If they show no error, it is memory: reboot the app under **Manage app**. If it returns, lower `MAX_CHUNKS_PER_DOCUMENT` |
| Many answers say "not enough evidence" | Wrong setting, or a bad change to search | Run `python -m evaluation.retrieval` and compare with the scores in the README |
| `ModelMismatchError` | `EMBEDDING_MODEL` changed over an existing index | Restart the app. Visits are deleted at the start, so the index is rebuilt |

## Change the Groq key

Do this at once if a key was ever shown in a chat, a screenshot or a commit.

1. Create a new key in the [Groq console](https://console.groq.com/keys).
2. On Community Cloud: **Manage app**, then **Settings**, then **Secrets**. Replace the value, with quotes: `GROQ_API_KEY = "..."`.
3. Update your local `.env`.
4. Check that the site works, then delete the old key in the Groq console.

## Backups

There is nothing to back up. Visitors' documents are temporary by design, and everything else is in Git, except your `.env` file and `evaluation/private/`. Keep your own copy of that folder.

## Change the embedding model or the passage size

1. Change the setting in `app/config.py`.
2. Run `python -m evaluation.retrieval`, and keep the change only if the scores improve.
3. Check the cutoff again. Each model has its own scale: with MiniLM, a cutoff of 0.50 blocks 24 of 71 good questions.
