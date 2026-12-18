import asyncio
import hashlib
import hmac
import io
import json
import re
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import edge_tts
from docx import Document
from google import genai
from pypdf import PdfReader
import streamlit as st

DEFAULT_MODEL = "gemini-4-hydrogen"
FALLBACK_MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
]
PINECONE_NAMESPACE = "docs"
PINECONE_API_VERSION = "2026-07"

st.set_page_config(
    page_title="EN → KO Reader",
    page_icon="🎧",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .stButton > button {
        width: 100%;
        min-height: 46px;
        font-size: 16px;
        border-radius: 10px;
    }
    .stDownloadButton > button {
        width: 100%;
        min-height: 46px;
        font-size: 16px;
        border-radius: 10px;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 780px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_secret_str(key: str) -> str:
    val = st.secrets.get(key, "")
    return str(val).strip() if val is not None else ""


def require_password() -> bool:
    expected = get_secret_str("APP_PASSWORD")
    if not expected:
        return True
    if st.session_state.get("authenticated"):
        return True

    st.title("🎧 EN → KO Reader")
    st.info("비밀번호를 입력해 주세요.")
    entered = st.text_input("Password", type="password", key="login_pw_input")
    if st.button("열기", type="primary"):
        if hmac.compare_digest(entered, expected):
            st.session_state["authenticated"] = True
            st.rerun()
        st.error("비밀번호가 올바르지 않습니다.")
    return False


if not require_password():
    st.stop()


# -------------------------
# Gemini 유틸
# -------------------------
@st.cache_resource(show_spinner=False)
def get_gemini_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_available_models(api_key: str) -> list[str]:
    if not api_key:
        return []
    try:
        client = get_gemini_client(api_key)
        names: list[str] = []
        for m in client.models.list():
            raw_name = getattr(m, "name", "") or ""
            clean_name = raw_name.removeprefix("models/").strip()
            if not clean_name:
                continue
            supported = getattr(m, "supported_actions", None) or getattr(
                m, "supported_generation_methods", None
            )
            if supported is None or any("generateContent" in str(act) for act in supported):
                names.append(clean_name)
        return list(dict.fromkeys(names))
    except Exception:
        return []


def get_model_options(api_key: str) -> list[str]:
    secret_model = get_secret_str("GEMINI_MODEL").removeprefix("models/").strip() or DEFAULT_MODEL
    available = fetch_available_models(api_key) if api_key else []
    options: list[str] = [secret_model]
    for m in FALLBACK_MODELS + available:
        if m and m not in options:
            options.append(m)
    return options


def translate_en_to_ko(text: str, model_name: str, api_key: str) -> str:
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY가 Streamlit Secrets에 설정되어 있지 않습니다.")
    clean_model = model_name.removeprefix("models/").strip()
    client = get_gemini_client(api_key)
    prompt = (
        "Translate the following English document excerpt into natural, accurate, "
        "and clear Korean suitable for listening via text-to-speech. "
        "Preserve paragraph breaks, numbers, and proper nouns accurately. "
        "Output ONLY the Korean translation without commentary or markdown fences.\n\n"
        f"{text}"
    )
    response = client.models.generate_content(
        model=clean_model,
        contents=prompt,
    )
    output = (response.text or "").strip()
    if not output:
        raise RuntimeError("Gemini에서 빈 번역 결과를 반환했습니다.")
    return output


# -------------------------
# 문서 추출 / 분할 / TTS
# -------------------------
def make_doc_id(file_name: str, file_bytes: bytes) -> str:
    digest = hashlib.sha256(file_bytes).hexdigest()[:10]
    safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(file_name).stem).strip("_") or "doc"
    return f"{safe_stem[:28]}_{digest}"


def extract_text_from_bytes(file_name: str, file_bytes: bytes) -> str:
    lower = file_name.lower()
    stream = io.BytesIO(file_bytes)

    if lower.endswith(".docx"):
        doc = Document(stream)
        parts: list[str] = []
        for block in doc.element.body:
            tag = block.tag.rsplit("}", 1)[-1]
            if tag == "p":
                text = "".join(block.itertext()).strip()
                if text:
                    parts.append(text)
            elif tag == "tbl":
                for row in block.findall(".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}tr"):
                    cells = [
                        " ".join("".join(tc.itertext()).split())
                        for tc in row.findall(".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}tc")
                    ]
                    cells = [c for c in cells if c]
                    if cells:
                        parts.append(" | ".join(cells))
        return "\n\n".join(parts)

    if lower.endswith(".pdf"):
        reader = PdfReader(stream)
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        return "\n\n".join(p for p in pages if p)

    raise ValueError("지원하지 않는 파일 형식입니다. (.docx, .pdf만 가능)")


def split_into_chunks(text: str, max_chars: int = 1200) -> list[str]:
    normalized = re.sub(r"\r\n?", "\n", text).strip()
    if not normalized:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", normalized) if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            sentences = re.split(r"(?<=[.!?])\s+", para)
            buf = ""
            for s in sentences:
                if len(buf) + len(s) + 1 <= max_chars:
                    buf = f"{buf} {s}".strip()
                else:
                    if buf:
                        chunks.append(buf)
                    buf = s[:max_chars]
            if buf:
                chunks.append(buf)
        elif len(current) + len(para) + 2 <= max_chars:
            current = f"{current}\n\n{para}".strip()
        else:
            chunks.append(current)
            current = para

    if current:
        chunks.append(current)

    return chunks


async def synthesize_ko_mp3(text: str, voice: str = "ko-KR-SunHiNeural", rate: str = "+0%") -> bytes:
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    buf = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    return buf.getvalue()


# -------------------------
# Pinecone Documents API 클라이언트
# -------------------------
def _pc_base_url() -> str:
    host = get_secret_str("PINECONE_INDEX_HOST")
    if not host:
        raise RuntimeError("PINECONE_INDEX_HOST가 Secrets에 없습니다.")
    return host if host.startswith("http") else f"https://{host}"


def _pc_request(method: str, path: str, payload: dict | None = None) -> dict:
    api_key = get_secret_str("PINECONE_API_KEY")
    if not api_key:
        raise RuntimeError("PINECONE_API_KEY가 Secrets에 없습니다.")

    url = f"{_pc_base_url().rstrip('/')}{path}"
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url=url,
        data=data,
        method=method,
        headers={
            "Api-Key": api_key,
            "Content-Type": "application/json",
            "X-Pinecone-API-Version": PINECONE_API_VERSION,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8").strip()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Pinecone HTTP {err.code}: {body}") from err


def pinecone_is_configured() -> bool:
    return bool(get_secret_str("PINECONE_API_KEY") and get_secret_str("PINECONE_INDEX_HOST"))


def save_doc_to_pinecone(
    doc_id: str,
    file_name: str,
    chunks: list[str],
    translations: dict[int, str],
) -> int:
    now_iso = datetime.now(timezone.utc).isoformat()
    docs_payload = []
    for i, src in enumerate(chunks):
        ko_text = (translations.get(i) or "").strip()
        rec_id = f"{doc_id}__chunk_{i:04d}"
        docs_payload.append(
            {
                "_id": rec_id,
                "id": rec_id,
                "chunk_text": src,
                "title": file_name,
                "ko_text": ko_text,
                "doc_id": doc_id,
                "chunk_index": i,
                "total_chunks": len(chunks),
                "updated_at": now_iso,
            }
        )

    batch_size = 50
    for start in range(0, len(docs_payload), batch_size):
        batch = docs_payload[start : start + batch_size]
        _pc_request(
            "POST",
            f"/namespaces/{PINECONE_NAMESPACE}/documents/upsert",
            {"documents": batch},
        )
    return len(docs_payload)


def _extract_docs_from_response(resp: dict) -> list[dict]:
    if isinstance(resp.get("documents"), list):
        return [d for d in resp["documents"] if isinstance(d, dict)]
    if isinstance(resp.get("matches"), list):
        out = []
        for m in resp["matches"]:
            if isinstance(m, dict):
                doc = m.get("document") or m
                if isinstance(doc, dict):
                    out.append(doc)
        return out
    return []


def list_pinecone_docs() -> list[dict]:
    resp = _pc_request(
        "POST",
        f"/namespaces/{PINECONE_NAMESPACE}/documents/search",
        {
            "top_k": 100,
            "filter": {"chunk_index": {"$eq": 0}},
        },
    )
    items = _extract_docs_from_response(resp)
    if not items:
        resp = _pc_request(
            "POST",
            f"/namespaces/{PINECONE_NAMESPACE}/documents/search",
            {"top_k": 100},
        )
        items = _extract_docs_from_response(resp)

    doc_map: dict[str, dict] = {}
    for d in items:
        raw_id = str(d.get("_id") or d.get("id") or "")
        doc_id = str(d.get("doc_id") or raw_id.split("__chunk_")[0]).strip()
        if not doc_id:
            continue
        if doc_id not in doc_map:
            doc_map[doc_id] = {
                "doc_id": doc_id,
                "title": str(d.get("title") or doc_id),
                "total_chunks": int(d.get("total_chunks") or 0),
                "updated_at": str(d.get("updated_at") or ""),
            }

    return sorted(doc_map.values(), key=lambda x: x.get("updated_at", ""), reverse=True)


def load_doc_from_pinecone(doc_id: str) -> tuple[str, list[str], dict[int, str]]:
    resp = _pc_request(
        "POST",
        f"/namespaces/{PINECONE_NAMESPACE}/documents/search",
        {
            "top_k": 500,
            "filter": {"doc_id": {"$eq": doc_id}},
        },
    )
    rows = _extract_docs_from_response(resp)
    if not rows:
        raise RuntimeError("저장된 구간 데이터를 찾지 못했습니다.")

    rows.sort(key=lambda r: int(r.get("chunk_index", 0)))
    title = str(rows[0].get("title") or doc_id)
    chunks = [str(r.get("chunk_text") or "") for r in rows]
    translations = {
        int(r.get("chunk_index", i)): str(r.get("ko_text") or "")
        for i, r in enumerate(rows)
        if str(r.get("ko_text") or "").strip()
    }
    return title, chunks, translations


def delete_doc_from_pinecone(doc_id: str) -> int:
    resp = _pc_request(
        "POST",
        f"/namespaces/{PINECONE_NAMESPACE}/documents/search",
        {
            "top_k": 500,
            "filter": {"doc_id": {"$eq": doc_id}},
        },
    )
    rows = _extract_docs_from_response(resp)
    ids = [str(r.get("_id") or r.get("id")) for r in rows if (r.get("_id") or r.get("id"))]
    if ids:
        _pc_request(
            "POST",
            f"/namespaces/{PINECONE_NAMESPACE}/documents/delete",
            {"ids": ids},
        )
    return len(ids)


# -------------------------
# 세션 상태 초기화
# -------------------------
for k, v in {
    "chunks": [],
    "translations": {},
    "audios": {},
    "doc_id": "",
    "doc_title": "",
    "current_idx": 0,
    "editor_rev": 0,
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

api_key = get_secret_str("GEMINI_API_KEY")
pinecone_ready = pinecone_is_configured()
model_options = get_model_options(api_key)

# -------------------------
# 사이드바 (설정)
# -------------------------
with st.sidebar:
    st.header("설정")
    gemini_model = st.selectbox("Gemini 모델", model_options, index=0)
    voice = st.selectbox("한국어 음성", ["ko-KR-SunHiNeural", "ko-KR-InJoonNeural"], index=0)
    rate_pct = st.slider("읽기 속도 (%)", min_value=-30, max_value=40, value=0, step=5)
    max_chars = st.number_input("구간 최대 글자 수", min_value=500, max_value=2500, value=1200, step=100)
    show_english = st.toggle("원문(English) 함께 보기", value=True)

    st.divider()
    if pinecone_ready:
        st.success("Pinecone 보관함 연결됨")
    else:
        st.warning("Secrets에 Pinecone 키/호스트가 없습니다.")

    if get_secret_str("APP_PASSWORD") and st.session_state.get("authenticated"):
        if st.button("잠금 (로그아웃)"):
            st.session_state["authenticated"] = False
            st.rerun()

# -------------------------
# 메인 화면 (모바일 탭 UI)
# -------------------------
st.title("🎧 EN → KO Reader")

tab_listen, tab_upload, tab_cloud = st.tabs(["▶️ 듣기", "📤 문서 올리기", "☁️ 보관함"])

# === 탭 1: 듣기 (핸드폰 메인 화면) ===
with tab_listen:
    chunks = st.session_state.chunks
    if not chunks:
        st.info("불러온 문서가 없습니다. **📤 문서 올리기** 또는 **☁️ 보관함** 탭에서 문서를 열어 주세요.")
    else:
        total = len(chunks)
        cur = max(0, min(st.session_state.current_idx, total - 1))
        st.session_state.current_idx = cur

        st.caption(f"📄 {st.session_state.doc_title or '현재 문서'}  |  총 {total}개 구간")

        nav1, nav2, nav3 = st.columns([1, 2, 1])
        with nav1:
            if st.button("◀ 이전", disabled=(cur == 0), key="prev_btn"):
                st.session_state.current_idx = cur - 1
                st.rerun()
        with nav2:
            picked = st.selectbox(
                "구간 선택",
                options=list(range(total)),
                index=cur,
                format_func=lambda i: f"구간 {i + 1} / {total}" + (" ✅" if st.session_state.translations.get(i, "").strip() else ""),
                label_visibility="collapsed",
                key="jump_select",
            )
            if picked != cur:
                st.session_state.current_idx = picked
                st.rerun()
        with nav3:
            if st.button("다음 ▶", disabled=(cur >= total - 1), key="next_btn"):
                st.session_state.current_idx = cur + 1
                st.rerun()

        src_text = chunks[cur]
        ko_text = st.session_state.translations.get(cur, "")

        act1, act2 = st.columns(2)
        with act1:
            if st.button("🌐 이 구간 번역", key=f"tr_cur_{cur}"):
                try:
                    with st.spinner("번역 중..."):
                        translated = translate_en_to_ko(
                            src_text, model_name=gemini_model, api_key=api_key
                        )
                    st.session_state.translations[cur] = translated
                    st.session_state.editor_rev += 1
                    st.rerun()
                except Exception as exc:
                    st.error(f"번역 중 오류: {exc}")
