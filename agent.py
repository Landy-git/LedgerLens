import base64
import io
import json
import os
import re
from functools import lru_cache
from pathlib import Path

import pymupdf
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from openai import APIConnectionError, APIStatusError, APITimeoutError
from PIL import Image, ImageOps
from pydantic import BaseModel, Field, ValidationError, field_validator

load_dotenv()

DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen-vl-max"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "10"))
MAX_IMAGE_SIDE = int(os.getenv("MAX_IMAGE_SIDE", "2000"))
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "8192"))
VISION_TIMEOUT = int(os.getenv("VISION_TIMEOUT", "300"))

# Thinking models (e.g. Qwen3) are much faster with reasoning off; leave empty to omit the parameter
_THINKING_FLAG = os.getenv("VISION_ENABLE_THINKING", "").strip().lower()
VISION_ENABLE_THINKING: bool | None = (
    True if _THINKING_FLAG in {"1", "true", "yes"} else
    False if _THINKING_FLAG in {"0", "false", "no"} else None
)
VISION_JSON_MODE = os.getenv("VISION_JSON_MODE", "").strip().lower() in {"1", "true", "yes"}

# PDF pages with fewer extracted characters are treated as scans and rendered to images
MIN_TEXT_CHARS = 30

SYSTEM_PROMPT = """You are a meticulous financial receipt information extraction assistant. Read the receipt provided by the user (an image, or text extracted from a PDF) and organize it into a single JSON object.

Rules:
1. Output only one JSON object. Do not output Markdown code fences, explanations, or any other text.
2. Strictly follow the fields below. If a piece of information is not present on the receipt, set it to null. Do not guess or fabricate.
3. Amounts must be plain numbers (no thousands separators, currency symbols, or units), in the receipt's base currency unit.
4. Dates must use YYYY-MM-DD. If the full date cannot be determined, use null.
5. category must be one of: Meals, Transport, Accommodation, Office, Telecom, Services, Goods, Other.
6. bill_type must be one of: VAT Special Invoice, VAT General Invoice, E-Invoice, Receipt, Travel Itinerary, Statement, Other.
7. items is an array of line items (at most 30 rows); output [] when there are no line items. Each row has name, quantity, unit_price, amount, tax_rate.
8. raw_text is a faithful line-by-line transcription of the receipt content, preserving headings, line items, amounts, tax IDs, dates and other key information. Do not add anything that is not on the receipt.
9. If the input contains multiple pages that belong to the same receipt, merge the information across pages into one output.

Output fields (fixed keys):
- bill_type: receipt type
- invoice_code: invoice code
- invoice_number: invoice number
- issue_date: issue date
- seller_name: seller/vendor name
- seller_tax_id: seller tax ID
- buyer_name: buyer name
- buyer_tax_id: buyer tax ID
- amount_total: total amount (tax inclusive)
- amount_excl_tax: amount excluding tax
- tax_amount: tax amount
- currency: currency code, e.g. CNY; null if it cannot be determined
- category: expense category
- items: line items array
- remarks: remarks or other useful information
- raw_text: full receipt transcription"""


def _as_number(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    cleaned = re.sub(r"[^\d.\-]", "", str(value))
    if cleaned in {"", "-", ".", "-."}:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


class TicketItem(BaseModel):
    name: str | None = Field(None, description="Line item name")
    quantity: float | None = Field(None, description="Quantity")
    unit_price: float | None = Field(None, description="Unit price")
    amount: float | None = Field(None, description="Amount")
    tax_rate: str | None = Field(None, description="Tax rate, e.g. 13%")

    @field_validator("quantity", "unit_price", "amount", mode="before")
    @classmethod
    def _numbers(cls, value: object) -> float | None:
        return _as_number(value)

    @field_validator("name", "tax_rate", mode="before")
    @classmethod
    def _texts(cls, value: object) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None


class TicketData(BaseModel):
    bill_type: str | None = Field(None, description="Receipt type")
    invoice_code: str | None = Field(None, description="Invoice code")
    invoice_number: str | None = Field(None, description="Invoice number")
    issue_date: str | None = Field(None, description="Issue date YYYY-MM-DD")
    seller_name: str | None = Field(None, description="Seller name")
    seller_tax_id: str | None = Field(None, description="Seller tax ID")
    buyer_name: str | None = Field(None, description="Buyer name")
    buyer_tax_id: str | None = Field(None, description="Buyer tax ID")
    amount_total: float | None = Field(None, description="Total amount (tax inclusive)")
    amount_excl_tax: float | None = Field(None, description="Amount excluding tax")
    tax_amount: float | None = Field(None, description="Tax amount")
    currency: str | None = Field(None, description="Currency")
    category: str | None = Field(None, description="Expense category")
    items: list[TicketItem] = Field(default_factory=list, description="Line items")
    remarks: str | None = Field(None, description="Remarks")
    raw_text: str | None = Field(None, description="Full receipt transcription")

    @field_validator("amount_total", "amount_excl_tax", "tax_amount", mode="before")
    @classmethod
    def _amounts(cls, value: object) -> float | None:
        return _as_number(value)

    @field_validator(
        "bill_type",
        "invoice_code",
        "invoice_number",
        "issue_date",
        "seller_name",
        "seller_tax_id",
        "buyer_name",
        "buyer_tax_id",
        "currency",
        "category",
        "remarks",
        "raw_text",
        mode="before",
    )
    @classmethod
    def _texts(cls, value: object) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    @field_validator("items", mode="before")
    @classmethod
    def _items(cls, value: object) -> object:
        return [] if value is None else value


@lru_cache(maxsize=1)
def _get_llm() -> ChatOpenAI:
    api_key = os.getenv("VISION_API_KEY") or os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Vision model API key is not configured. Create a .env file in the project root "
            "and set VISION_API_KEY (see .env.example)."
        )
    extra: dict = {}
    if VISION_ENABLE_THINKING is not None:
        extra["extra_body"] = {"enable_thinking": VISION_ENABLE_THINKING}
    if VISION_JSON_MODE:
        extra["model_kwargs"] = {"response_format": {"type": "json_object"}}
    return ChatOpenAI(
        model=os.getenv("VISION_MODEL", DEFAULT_MODEL),
        api_key=api_key,
        base_url=os.getenv("VISION_BASE_URL", DEFAULT_BASE_URL),
        temperature=0,
        max_tokens=MAX_OUTPUT_TOKENS,
        timeout=VISION_TIMEOUT,
        **extra,
    )


def _image_data_url(data: bytes) -> str:
    try:
        with Image.open(io.BytesIO(data)) as image:
            image = ImageOps.exif_transpose(image)
            if image.mode in {"RGBA", "LA", "P"}:
                rgba = image.convert("RGBA")
                rgb = Image.new("RGB", rgba.size, "white")
                rgb.paste(rgba, mask=rgba.getchannel("A"))
            else:
                rgb = image.convert("RGB")
            rgb.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
            buffer = io.BytesIO()
            rgb.save(buffer, format="JPEG", quality=85)
    except Exception as exc:
        raise ValueError("Unable to read the image. Make sure the file is a valid PNG/JPG image.") from exc
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _load_pdf_pages(file_bytes: bytes) -> tuple[list[dict], int]:
    try:
        document = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError("Unable to open the PDF file; it may be corrupted or encrypted.") from exc
    try:
        if document.needs_pass:
            raise ValueError("The PDF is password-protected. Remove the password before uploading.")
        total = document.page_count
        if total == 0:
            raise ValueError("The PDF contains no pages.")

        pages: list[dict] = []
        for index in range(min(total, MAX_PDF_PAGES)):
            page = document.load_page(index)
            text = page.get_text("text").strip()
            if len(re.sub(r"\s+", "", text)) >= MIN_TEXT_CHARS:
                pages.append({"page": index + 1, "type": "text", "text": text})
            else:
                pixmap = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False)
                pages.append(
                    {"page": index + 1, "type": "image", "data_url": _image_data_url(pixmap.tobytes("png"))}
                )
        return pages, total
    finally:
        document.close()


def _load_pages(file_bytes: bytes, filename: str) -> tuple[list[dict], int]:
    suffix = Path(filename).suffix.lower()
    if not file_bytes:
        raise ValueError("The file is empty.")
    if suffix == ".pdf":
        return _load_pdf_pages(file_bytes)
    if suffix in IMAGE_SUFFIXES:
        return [{"page": 1, "type": "image", "data_url": _image_data_url(file_bytes)}], 1
    raise ValueError(f"Unsupported file type: {suffix or 'unknown'}. Upload a PNG, JPG, or PDF.")


def _build_messages(pages: list[dict], filename: str) -> list:
    content: list[dict] = [
        {"type": "text", "text": f"Filename: {filename}. Identify the receipt below and output JSON as required by the system prompt."}
    ]
    for page in pages:
        if page["type"] == "image":
            content.append({"type": "image_url", "image_url": {"url": page["data_url"]}})
        else:
            content.append({"type": "text", "text": f"[Page {page['page']} text]\n{page['text']}"})
    return [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=content)]


def _message_text(message: AIMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") in {"text", "output_text"}:
            parts.append(str(block.get("text", "")))
    return "".join(parts)


def _parse_model_json(text: str) -> dict:
    cleaned = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.S | re.I)
    if fence:
        cleaned = fence.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("No JSON object found in the output.")
    return json.loads(cleaned[start : end + 1])


def extract_ticket(file_bytes: bytes, filename: str) -> dict:
    """Send a ticket image/PDF to the vision model and return validated structured JSON."""
    pages, page_count = _load_pages(file_bytes, filename)
    llm = _get_llm()
    messages = _build_messages(pages, filename)

    last_error: Exception | None = None
    last_output = ""
    last_finish_reason: str | None = None
    for _ in range(2):
        try:
            reply = llm.invoke(messages)
        except APITimeoutError as exc:
            raise RuntimeError(
                f"Timed out calling the vision model ({VISION_TIMEOUT}s). Increase VISION_TIMEOUT in .env, "
                "or switch to a faster model (e.g. qwen3.8-flash)."
            ) from exc
        except APIConnectionError as exc:
            raise RuntimeError(
                "Unable to reach the vision model service. Check your network and VISION_BASE_URL configuration."
            ) from exc
        except APIStatusError as exc:
            raise RuntimeError(
                f"The vision model API returned an error (HTTP {exc.status_code}): {exc.message}"
            ) from exc
        text = _message_text(reply)
        finish_reason = reply.response_metadata.get("finish_reason")
        last_output, last_finish_reason = text, finish_reason
        try:
            bill = TicketData.model_validate(_parse_model_json(text))
        except (ValueError, ValidationError) as exc:
            last_error = exc
            if finish_reason == "length":
                raise ValueError(
                    f"Model output was truncated: MAX_OUTPUT_TOKENS={MAX_OUTPUT_TOKENS} was exhausted by "
                    "reasoning and/or the response, so no complete JSON was returned. "
                    "Increase MAX_OUTPUT_TOKENS in .env (e.g. 8192) and retry."
                ) from exc
            reason = str(exc).splitlines()[0][:300]
            messages = messages + [
                AIMessage(content=text),
                HumanMessage(
                    content=f"The output above cannot be used as valid receipt JSON: {reason}. "
                    "Output only a single JSON object with the required keys and field formats, "
                    "without code fences or explanations."
                ),
            ]
            continue

        result = bill.model_dump()
        result["source"] = {
            "filename": filename,
            "page_count": page_count,
            "pages_processed": len(pages),
            "truncated": page_count > len(pages),
        }
        return result

    raise ValueError(
        f"Model output could not be parsed as valid JSON: {last_error} "
        f"(finish_reason={last_finish_reason}, output preview: {last_output[:200]!r})"
    )


def render_pdf_preview(file_bytes: bytes) -> bytes | None:
    """Render the first PDF page as a PNG for UI previews."""
    try:
        document = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception:
        return None
    try:
        if document.needs_pass or document.page_count == 0:
            return None
        pixmap = document.load_page(0).get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), alpha=False)
        return pixmap.tobytes("png")
    finally:
        document.close()
