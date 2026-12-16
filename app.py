import asyncio
import io
import re
import edge_tts
import streamlit as st
from docx import Document
from pypdf import PdfReader

st.set_page_config(page_title="EN → KO Document Reader", layout="wide")
st.title("영어 문서 한국어 번역 & 음성 리더 (Streamlit)")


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


def split_into_chunks(text: str, max_chars: int = 1500) -> list[str]:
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


def translate_en_to_ko(text: str) -> str:
    """
    실제 운영 시 원하는 번역 API 또는 LLM 호출 함수로 교체하세요.
    예: st.secrets["OPENAI_API_KEY"] 또는 st.secrets["GEMINI_API_KEY"] 활용
    """
    return f"[번역 함수 연결 필요]\n{text}"


async def synthesize_ko_mp3(text: str, voice: str = "ko-KR-SunHiNeural", rate: str = "+0%") -> bytes:
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    buf = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    return buf.getvalue()


if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "translations" not in st.session_state:
    st.session_state.translations = {}
if "audios" not in st.session_state:
    st.session_state.audios = {}

with st.sidebar:
    st.header("음성 및 청크 설정")
    voice = st.selectbox(
        "한국어 음성",
        ["ko-KR-SunHiNeural", "ko-KR-InJoonNeural"],
        index=0,
    )
    rate_pct = st.slider("읽기 속도 (%)", min_value=-30, max_value=40, value=0, step=5)
    max_chars = st.number_input("구간 최대 글자 수", min_value=500, max_value=3000, value=1500, step=250)

uploaded_file = st.file_uploader(
    "Google Drive에서 내려받은 .docx 또는 .pdf 파일 업로드",
    type=["docx", "pdf"],
)

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    try:
        raw_text = extract_text_from_bytes(uploaded_file.name, file_bytes)
    except Exception as exc:
        st.error(f"문서 추출 오류: {exc}")
        st.stop()

    if not raw_text.strip():
        st.warning("추출된 텍스트가 없습니다. 이미지 스캔 PDF인지 확인해 주세요.")
        st.stop()

    new_chunks = split_into_chunks(raw_text, max_chars=int(max_chars))
    if new_chunks != st.session_state.chunks:
        st.session_state.chunks = new_chunks
        st.session_state.translations = {}
        st.session_state.audios = {}

    st.success(f"**{uploaded_file.name}** — 총 **{len(st.session_state.chunks)}개 구간**으로 분리됨")

    if st.button("전체 구간 번역하기", type="primary"):
        progress = st.progress(0)
        total = len(st.session_state.chunks)
        for i, src in enumerate(st.session_state.chunks):
            if i not in st.session_state.translations:
                st.session_state.translations[i] = translate_en_to_ko(src)
            progress.progress((i + 1) / total)
        st.rerun()

    rate_str = f"{rate_pct:+d}%"

    for idx, src in enumerate(st.session_state.chunks):
        with st.expander(f"구간 {idx + 1} / {len(st.session_state.chunks)}", expanded=(idx == 0)):
            col1, col2 = st.columns(2)
            with col1:
                st.caption("원문 (English)")
                st.write(src)
            with col2:
                st.caption("번역문 (한국어)")
                ko_val = st.session_state.translations.get(idx, "")
                edited_ko = st.text_area(
                    f"구간 {idx + 1} 한국어 텍스트",
                    value=ko_val,
                    height=150,
                    key=f"ko_area_{idx}",
                )
                st.session_state.translations[idx] = edited_ko

                btn_col1, btn_col2 = st.columns(2)
                with btn_col1:
                    if st.button("이 구간 번역", key=f"tr_btn_{idx}"):
                        st.session_state.translations[idx] = translate_en_to_ko(src)
                        st.rerun()
                with btn_col2:
                    if st.button("음성(MP3) 생성", key=f"tts_btn_{idx}"):
                        target_text = edited_ko.strip() or src
                        with st.spinner("음성 합성 중..."):
                            mp3_data = asyncio.run(synthesize_ko_mp3(target_text, voice=voice, rate=rate_str))
                        st.session_state.audios[idx] = mp3_data

            if idx in st.session_state.audios:
                st.audio(st.session_state.audios[idx], format="audio/mp3")
                st.download_button(
                    label=f"구간 {idx + 1} MP3 다운로드",
                    data=st.session_state.audios[idx],
                    file_name=f"section_{idx + 1:02d}.mp3",
                    mime="audio/mpeg",
                    key=f"dl_btn_{idx}",
                )