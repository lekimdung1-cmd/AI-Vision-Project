"""Giao diện Web (Streamlit) hỗ trợ xem trực tiếp Webcam/RTSP và phân tích video cho AI Vision System.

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


def _is_live_source(source: str) -> bool:
    return source.isdigit() or source.lower().startswith(("rtsp://", "http://", "https://"))


def main() -> None:
    import cv2
    import streamlit as st
    from src.alerts.telegram_notifier import TelegramNotifier, _load_dotenv_if_needed
    from src.app.pipeline import VisionPipeline
    from src.common.config import load_config

    _load_dotenv_if_needed()
    sys_cfg = load_config("configs/system_config.yaml")
    cam_cfg = sys_cfg.get("camera", {})
    default_source = (
        os.environ.get("RTSP_URL", "").strip()
        or str(cam_cfg.get("rtsp_url", "")).strip()
        or str(cam_cfg.get("default_index", 0))
    )

    st.set_page_config(page_title="AI Vision System", layout="wide")
    st.title("AI Vision System – Fall Detection & Hand Gesture")

    if "running" not in st.session_state:
        st.session_state["running"] = False

    with st.sidebar:
        st.header("Cấu hình chạy")
        mode = st.selectbox("Chế độ (Mode)", options=["fall", "gesture", "both"], index=2)
        source_type = st.radio("Nguồn đầu vào", options=["Webcam / RTSP / Đường dẫn", "Upload Video"])
        save_output = st.checkbox("Lưu video kết quả (.mp4)", value=False)

        st.divider()
        st.subheader("Cảnh báo Telegram (tùy chọn)")
        tg_token = st.text_input(
            "TELEGRAM_BOT_TOKEN", value=os.environ.get("TELEGRAM_BOT_TOKEN", ""), type="password"
        )
        tg_chat = st.text_input("TELEGRAM_CHAT_ID", value=os.environ.get("TELEGRAM_CHAT_ID", ""))
        if st.button("Gửi thử Telegram", disabled=not (tg_token and tg_chat)):
            ok = TelegramNotifier(bot_token=tg_token, chat_id=tg_chat).send_message(
                "[AI VISION] Kết nối Telegram thành công."
            )
            if ok:
                st.success("Đã gửi tin nhắn thử tới Telegram.")
            else:
                st.error("Gửi thất bại. Kiểm tra lại Bot Token, Chat ID hoặc mạng.")

    input_source: str | None = None
    if source_type == "Upload Video":
        uploaded = st.file_uploader("Chọn file video (.mp4, .avi, .mov)", type=["mp4", "avi", "mov", "mkv"])
        if uploaded is not None:
            tmp_dir = Path(tempfile.gettempdir()) / "ai_vision_uploads"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            tmp_file = tmp_dir / uploaded.name
            data = uploaded.getvalue()
            if data:
                tmp_file.write_bytes(data)
            input_source = str(tmp_file)
    else:
        input_source = (
            st.text_input(
                "Nhập RTSP URL (rtsp://user:pass@IP:554/...), số webcam (0) hoặc đường dẫn file video",
                value=default_source,
            )
            .strip()
            .strip('"')
            .strip("'")
        )

    btn_col1, btn_col2 = st.columns([1, 1])
    start_clicked = btn_col1.button(
        "Bắt đầu giám sát / phân tích",
        type="primary",
        disabled=not input_source or st.session_state["running"],
    )
    stop_clicked = btn_col2.button("Dừng", disabled=not st.session_state["running"])

    if stop_clicked:
        st.session_state["running"] = False

    if start_clicked and input_source:
        if tg_token:
            os.environ["TELEGRAM_BOT_TOKEN"] = tg_token
        if tg_chat:
            os.environ["TELEGRAM_CHAT_ID"] = tg_chat

        st.session_state["running"] = True
        is_live = _is_live_source(input_source)
        out_video = Path("outputs/annotated_videos/ui_result.mp4") if (save_output or not is_live) else None

        status_slot = st.empty()
        status_slot.info("Đang nạp mô hình và mở nguồn video...")
        m1, m2, m3, m4 = st.columns(4)
        metric_frames = m1.empty()
        metric_fps = m2.empty()
        metric_res = m3.empty()
        metric_events = m4.empty()
        frame_slot = st.empty()
        ui_state = {"last_draw": 0.0, "last_events": -1}

        def _on_frame(bgr_frame, stats: dict) -> None:
            import time

            now = time.monotonic()
            # Giới hạn tốc độ vẽ WebSocket (~10 FPS) để không làm chậm pipeline xử lý video
            if (
                stats["frame_index"] > 1
                and stats["events_count"] == ui_state["last_events"]
                and (now - ui_state["last_draw"]) < 0.10
            ):
                return
            ui_state["last_draw"] = now
            ui_state["last_events"] = stats["events_count"]
            rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            frame_slot.image(rgb, channels="RGB", width="stretch")
            metric_frames.metric("Frames", stats["frame_index"])
            metric_fps.metric("FPS", stats["fps"])
            metric_res.metric("Độ phân giải gốc", stats["raw_size"])
            metric_events.metric("Cảnh báo", stats["events_count"])

        try:
            pipeline = VisionPipeline(mode=mode)
            status_slot.info("Đang chạy phân tích...")
            summary = pipeline.run(
                source=input_source,
                display=False,
                save_video_path=out_video,
                on_frame=_on_frame,
                stop_check=lambda: not st.session_state.get("running", False),
            )
            st.session_state["last_summary"] = summary
            st.session_state["last_video"] = str(out_video) if out_video and out_video.exists() else None
            status_slot.success(
                f"Hoàn tất: đã xử lý {summary['processed_frames']} frames, phát hiện {summary['events_count']} cảnh báo."
            )
        except Exception as exc:
            import traceback

            traceback.print_exc()
            status_slot.error(f"Lỗi khi chạy pipeline: {exc}")
            st.exception(exc)
        finally:
            st.session_state["running"] = False

    summary = st.session_state.get("last_summary")
    if summary:
        events_file = Path(summary["events_json"])
        if events_file.exists():
            events_data = json.loads(events_file.read_text(encoding="utf-8"))
            st.subheader(f"Danh sách sự kiện ({len(events_data)})")
            if events_data:
                st.dataframe(events_data, width="stretch")
                ev_imgs = [
                    ev["evidence_path"]
                    for ev in events_data[-6:]
                    if ev.get("evidence_path") and Path(ev["evidence_path"]).exists()
                ]
                if ev_imgs:
                    st.subheader("Ảnh minh chứng gần nhất")
                    cols = st.columns(min(3, len(ev_imgs)))
                    for i, img_p in enumerate(ev_imgs):
                        cols[i % len(cols)].image(img_p, caption=Path(img_p).name, width="stretch")
            else:
                st.info("Không phát hiện sự kiện cảnh báo nào.")
            dl1, dl2 = st.columns(2)
            dl1.download_button(
                "Tải events.json",
                data=events_file.read_text(encoding="utf-8"),
                file_name="events.json",
                mime="application/json",
            )
            csv_file = Path(summary["events_csv"])
            if csv_file.exists():
                dl2.download_button(
                    "Tải events.csv",
                    data=csv_file.read_text(encoding="utf-8"),
                    file_name="events.csv",
                    mime="text/csv",
                )

        last_vid = st.session_state.get("last_video")
        if last_vid and Path(last_vid).exists():
            st.subheader("Video kết quả đã lưu")
            st.video(last_vid)


if __name__ == "__main__":
    main()
