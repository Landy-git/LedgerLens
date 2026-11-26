import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import streamlit as st

from agent import extract_ticket, render_pdf_preview

# Number of concurrent extraction tasks (1-8); lower it if the gateway rate-limits you
MAX_CONCURRENCY = max(1, min(int(os.getenv("BATCH_CONCURRENCY", "3")), 8))


def _extract_one(name: str, data: bytes) -> dict:
    item: dict = {"filename": name}
    started = time.time()
    try:
        item["result"] = extract_ticket(data, name)
    except Exception as exc:
        item["error"] = str(exc)
    item["elapsed"] = time.time() - started
    return item

st.set_page_config(page_title="LedgerLens · Receipt Extraction", page_icon="🧾", layout="wide")

st.title("🧾 LedgerLens")
st.caption(
    "Read any receipt. Fill the ledger. Upload multiple invoice, receipt, or bill images / PDFs "
    "and extract each one into structured JSON."
)

with st.sidebar:
    st.header("Impact")
    st.markdown(
        "**Manual processing:** ~2–3 minutes per bill  \n"
        "*(manual entry + verification)*\n\n"
        "**AI Agent processing:** ~5–10 seconds per bill  \n"
        "*(upload + parsing)*\n\n"
        "**Efficiency gain:** ~70%  \n"
        "*(based on actual project data)*"
    )

uploaded_files = st.file_uploader(
    "Upload receipt files (multiple allowed)",
    type=["png", "jpg", "jpeg", "webp", "pdf"],
    accept_multiple_files=True,
)

if not uploaded_files:
    st.info(
        "Supports PNG, JPG, WebP, and PDF. Select multiple files at once; "
        "keep each file under 10 MB."
    )
    st.stop()

files = [(item.name, item.getvalue()) for item in uploaded_files]

# Clear previous results when the file selection changes. Results live in
# session_state so they survive the rerun triggered by the download button.
digest = hashlib.sha1()
for name, data in files:
    digest.update(name.encode("utf-8"))
    digest.update(hashlib.sha1(data).digest())
digest = digest.hexdigest()
if st.session_state.get("digest") != digest:
    st.session_state.pop("results", None)
    st.session_state.pop("total_elapsed", None)
    st.session_state["digest"] = digest

previewed = files[:9]
with st.expander(f"File preview ({len(files)} files)", expanded=len(files) == 1):
    columns = st.columns(min(len(previewed), 3))
    for index, (name, data) in enumerate(previewed):
        with columns[index % 3]:
            st.markdown(f"**{name}**")
            if name.lower().endswith(".pdf"):
                preview = render_pdf_preview(data)
                if preview:
                    st.image(preview, caption="Page 1", width="stretch")
                else:
                    st.caption("(Preview unavailable)")
            else:
                st.image(data, width="stretch")
            st.caption(f"{len(data) / 1024:.1f} KB")
    if len(files) > len(previewed):
        st.caption(
            f"Only the first {len(previewed)} files are previewed; "
            f"the remaining {len(files) - len(previewed)} will still be processed."
        )

start_button = st.button(f"Start extraction ({len(files)} files)", type="primary", width="stretch")

if start_button:
    results: list[dict | None] = [None] * len(files)
    progress = st.progress(0.0, text="Preparing…")
    total_started = time.time()
    workers = min(MAX_CONCURRENCY, len(files))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_extract_one, name, data): index
            for index, (name, data) in enumerate(files)
        }
        for done, future in enumerate(as_completed(futures), start=1):
            index = futures[future]
            try:
                item = future.result()
            except Exception as exc:
                item = {"filename": files[index][0], "error": str(exc), "elapsed": 0.0}
            results[index] = item
            progress.progress(
                done / len(files), text=f"Done {done}/{len(files)}: {item['filename']}"
            )
    progress.empty()
    st.session_state["results"] = results
    st.session_state["total_elapsed"] = time.time() - total_started

results = st.session_state.get("results")
if results is None:
    st.stop()

succeeded = [item for item in results if "error" not in item]
failed = [item for item in results if "error" in item]
st.success(
    f"Extraction complete: {len(succeeded)} succeeded, {len(failed)} failed, "
    f"total {st.session_state.get('total_elapsed', 0.0):.2f}s."
)

if failed:
    with st.expander(f"Files that failed ({len(failed)})", expanded=True):
        for item in failed:
            st.error(f"{item['filename']}: {item['error']}")

if len(succeeded) > 1:
    st.download_button(
        f"Download all results ({len(succeeded)} JSON files)",
        data=json.dumps([item["result"] for item in succeeded], ensure_ascii=False, indent=2),
        file_name="tickets.json",
        mime="application/json",
        key="download-all",
        width="stretch",
    )

if succeeded:
    labels: list[str] = []
    seen: dict[str, int] = {}
    for item in succeeded:
        stem = Path(item["filename"]).stem
        seen[stem] = seen.get(stem, 0) + 1
        labels.append(stem if seen[stem] == 1 else f"{stem} ({seen[stem]})")

    tabs = st.tabs(labels)
    for index, (tab, item) in enumerate(zip(tabs, succeeded)):
        with tab:
            st.caption(f"{item['filename']} · extracted in {item['elapsed']:.2f}s")
            st.json(item["result"])
            st.download_button(
                "Download JSON",
                data=json.dumps(item["result"], ensure_ascii=False, indent=2),
                file_name=f"{Path(item['filename']).stem}.json",
                mime="application/json",
                key=f"download-{index}",
            )
            if item["result"].get("raw_text"):
                with st.expander("Receipt transcription (raw text)"):
                    st.text(item["result"]["raw_text"])
