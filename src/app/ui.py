"""Giao diện Web cơ bản (Streamlit) cho AI Vision System.

Chạy bằng lệnh:
    streamlit run src/app/ui.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    import streamlit as st
    from src.app.pipeline import VisionPipeline

    st.set_page_config(page_title="AI Vision System", layout="wide")
    st.title("AI Vision System – Fall Detection & Hand Gesture")

    with st.sidebar:
        st.header("Cấu hình chạy")
        mode = st.selectbox("Chế độ (Mode)", options=["fall", "gesture", "both"], index=0)
        source_type = st.radio("Nguồn đầu vào", options=["Upload Video", "Đường dẫn / Webcam / RTSP"])

        st.divider()
        st.subheader("Cảnh báo Telegram (tùy chọn)")
        tg_token = st.text_input("TELEGRAM_BOT_TOKEN", value=os.environ.get("TELEGRAM_BOT_TOKEN", ""), type="password")
        tg_chat = st.text_input("TELEGRAM_CHAT_ID", value=os.environ.get("TELEGRAM_CHAT_ID", ""))

    input_source: str | None = None
    if source_type == "Upload Video":
        uploaded = st.file_uploader("Chọn file video (.mp4, .avi, .mov)", type=["mp4", "avi", "mov", "mkv"])
        if uploaded is not None:
            tmp_dir = Path(tempfile.gettempdir()) / "ai_vision_uploads"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            tmp_file = tmp_dir / uploaded.name
            tmp_file.write_bytes(uploaded.read())
            input_source = str(tmp_file)
    else:
        input_source = st.text_input("Nhập đường dẫn video, số webcam (0) hoặc RTSP URL", value="0")

    if st.button("Chạy phân tích", type="primary", disabled=not input_source):
        if tg_token:
            os.environ["TELEGRAM_BOT_TOKEN"] = tg_token
        if tg_chat:
            os.environ["TELEGRAM_CHAT_ID"] = tg_chat

        out_video = Path("outputs/annotated_videos/ui_result.mp4")
        with st.spinner("Đang xử lý video..."):
            pipeline = VisionPipeline(mode=mode)
            summary = pipeline.run(
                source=input_source,
                display=False,
                save_video_path=out_video,
            )

        col1, col2 = st.columns(2)
        col1.metric("Số frame đã xử lý", summary["processed_frames"])
        col2.metric("Số sự kiện cảnh báo", summary["events_count"])

        events_file = Path(summary["events_json"])
        if events_file.exists():
            events_data = json.loads(events_file.read_text(encoding="utf-8"))
            st.subheader("Danh sách sự kiện")
            if events_data:
                st.dataframe(events_data, use_container_width=True)
            else:
                st.info("Không phát hiện sự kiện cảnh báo nào.")
            st.download_button(
                "Tải events.json",
                data=events_file.read_text(encoding="utf-8"),
                file_name="events.json",
                mime="application/json",
            )

        if out_video.exists():
            st.subheader("Video kết quả")
            st.video(str(out_video))


if __name__ == "__main__":
    main()
