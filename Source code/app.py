"""PPE Detection demo: nhận diện ảnh, video và so sánh 2 mô hình."""

from __future__ import annotations

import io
import os
import random
import sys
import tempfile
import time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cv2
import pandas as pd
import streamlit as st
import torch
from PIL import Image

from demo_utils import (
    CLASS_META,
    CLASS_ORDER,
    WEIGHT_GROUPS,
    get_available_models,
    load_val_sample_paths,
    load_vn_sample_paths,
    load_yolo_model,
    run_inference,
)

st.set_page_config(page_title="PPE Detection", layout="wide", initial_sidebar_state="collapsed")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
    html, body, [class*="css"], .stApp { font-family: 'Inter', system-ui, sans-serif; }
    #MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
    .block-container { padding: 1.5rem 2.5rem 2rem; max-width: 1400px; }
    h1 { font-size: 1.35rem !important; font-weight: 600; letter-spacing: -0.01em; padding: 0 0 .5rem; }
    section[data-testid="stSidebar"] { background: #fafafa; border-right: 1px solid #e5e7eb; }
    section[data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }
    .stTabs [data-baseweb="tab-list"] { gap: 1.5rem; border-bottom: 1px solid #e5e7eb; }
    .stTabs [data-baseweb="tab"] { padding: .4rem 0; font-weight: 500; }
    [data-testid="stImage"] { display: flex; justify-content: center; }
    [data-testid="stImage"] img { max-height: 88vh; width: auto !important; max-width: 100%;
        object-fit: contain; border-radius: 6px; }
    .stButton > button, .stDownloadButton > button { border-radius: 6px; font-weight: 500; }
    .status { display: flex; align-items: center; gap: .6rem; padding: .5rem .75rem; margin: .25rem 0 .75rem;
        border-radius: 6px; font-size: .9rem; border: 1px solid; }
    .status b { font-weight: 600; }
    .status.violation { background: #fef2f2; border-color: #fecaca; color: #991b1b; }
    .status.safe { background: #f0fdf4; border-color: #bbf7d0; color: #166534; }
    .status.empty { background: #f9fafb; border-color: #e5e7eb; color: #6b7280; }
    .meta { color: #6b7280; font-size: .82rem; margin: 0 0 .25rem; }
    .chips { display: flex; flex-wrap: wrap; gap: .4rem; margin: .25rem 0 .5rem; }
    .chip { font-size: .8rem; padding: .15rem .55rem; border-radius: 999px; color: #fff; }
    .chip.info { background: #3b82f6; } .chip.safe { background: #22c55e; }
    .chip.violation { background: #ef4444; } .chip.blur { background: #f59e0b; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Đang nạp mô hình...")
def get_cached_model(weight_path: str):
    return load_yolo_model(weight_path)


@st.cache_data(show_spinner=False)
def get_samples() -> dict[str, list[str]]:
    """Ảnh mẫu của từng bộ dữ liệu; ảnh tiêu biểu (featured_images.json) được xếp lên đầu."""
    import json

    featured_file = SRC_DIR / "featured_images.json"
    featured = json.loads(featured_file.read_text(encoding="utf-8")) if featured_file.is_file() else {}

    def order(group: str, paths: list[Path]) -> list[str]:
        top = {n: i for i, n in enumerate(featured.get(group, []))}
        paths = sorted(paths, key=lambda p: top.get(p.name, len(top)))
        return [str(p) for p in paths]

    return {
        "SFCHD": order("SFCHD", load_val_sample_paths()),
        "CCTV Việt Nam": order("CCTV Việt Nam", load_vn_sample_paths(1000)),
    }


def model_caption(m: dict) -> str:
    """Nhãn hiển thị: hạng · tên · mAP(0.5:0.95)."""
    score = f" · mAP {m['score']:.3f}" if m.get("score") is not None else ""
    return f"#{m.get('rank', '-')} {m['name']}{score}"


def render_status(status: dict) -> None:
    msg = status["message"]
    body = f"<b>{status['title']}</b>" + (f" · {msg}" if msg else "")
    st.markdown(f'<div class="status {status["level"]}">{body}</div>', unsafe_allow_html=True)


def render_chips(counts: dict[str, int]) -> None:
    chips = "".join(
        f'<span class="chip {CLASS_META[c]["role"]}">{c} · {n}</span>'
        for c, n in counts.items()
        if n and c in CLASS_META
    )
    if chips:
        st.markdown(f'<div class="chips">{chips}</div>', unsafe_allow_html=True)


def image_input(key: str, samples: dict[str, list[str]]) -> tuple[Image.Image | None, str]:
    options = [g for g, v in samples.items() if v] + ["Tải lên"]
    mode = st.radio("Nguồn ảnh", options, horizontal=True, key=f"{key}_mode", label_visibility="collapsed")

    if mode == "Tải lên":
        up = st.file_uploader("Ảnh", type=["jpg", "jpeg", "png"], key=f"{key}_up", label_visibility="collapsed")
        return (Image.open(up).convert("RGB"), up.name) if up else (None, "")

    paths = samples[mode]
    sel_key = f"{key}_{mode}_sel"
    st.session_state.setdefault(sel_key, 0)

    def _random() -> None:
        st.session_state[sel_key] = random.randrange(len(paths))

    c1, c2 = st.columns([5, 1])
    c2.button("Ngẫu nhiên", key=f"{key}_{mode}_rand", on_click=_random, width="stretch")
    idx = c1.selectbox(
        "Ảnh",
        range(len(paths)),
        format_func=lambda i: Path(paths[i]).name,
        key=sel_key,
        label_visibility="collapsed",
    )
    return Image.open(paths[idx]).convert("RGB"), Path(paths[idx]).name


def main() -> None:
    st.title("PPE Detection")
    samples = get_samples()
    has_cuda = torch.cuda.is_available()

    all_models: dict[str, dict] = {}
    for group in WEIGHT_GROUPS:
        for m in get_available_models(group):
            if m["exists"]:
                m["label"] = f"{m['name']} · {group}"
                all_models[m["label"]] = m
    if not all_models:
        st.error("Không tìm thấy trọng số `best.pt` trong `runs/`.")
        return
    labels = list(all_models)

    # ---------------- Thanh chọn mô hình (trên cùng) ----------------
    groups = [g for g in WEIGHT_GROUPS if any(m["group"] == g for m in all_models.values())]
    top_a, top_b, top_c = st.columns([2, 2, 1])
    group = top_a.selectbox("Dữ liệu huấn luyện", groups)
    names = [m["name"] for m in all_models.values() if m["group"] == group]
    name = top_b.selectbox(
        "Mô hình (xếp theo mAP50-95, mạnh → yếu)",
        names,
        format_func=lambda n: model_caption(all_models[f"{n} · {group}"]),
    )
    active = all_models[f"{name} · {group}"]
    weight_path = str(active["weight_path"])
    top_c.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
    with top_c.popover("Tham số", width="stretch"):
        img_size = st.select_slider("Kích thước ảnh", [512, 640, 1024, 1280], value=512)
        conf = st.slider("Confidence", 0.05, 0.95, 0.35, 0.05)
        iou = st.slider("IoU", 0.10, 0.90, 0.45, 0.05)
        tta = st.checkbox("TTA", value=False)
        st.caption(f"{active['size_mb']:.1f} MB · {'GPU' if has_cuda else 'CPU'}")

    try:
        model, has_scale = get_cached_model(weight_path)
    except Exception as exc:
        st.error(f"Không nạp được mô hình: {exc}")
        return
    infer = dict(imgsz=img_size, conf=conf, iou=iou, use_tta=tta)

    tab_img, tab_cmp, tab_vid = st.tabs(["Ảnh", "So sánh", "Video"])

    # ---------------- Ảnh ----------------
    with tab_img:
        img, img_name = image_input("img", samples)
        if img is None:
            st.caption("Chọn ảnh mẫu hoặc tải ảnh lên.")
        else:
            with st.spinner("Đang xử lý..."):
                res = run_inference(model, img, **infer)
            render_chips(res["counts"])
            st.markdown(
                f'<p class="meta">{name} · {res["latency_ms"]:.0f} ms · {res["fps"]:.1f} FPS</p>',
                unsafe_allow_html=True,
            )
            big = st.toggle("Phóng to (chỉ hiện kết quả)", value=img.height > img.width)
            if big:
                st.image(res["annotated_rgb"], width="stretch")
            else:
                a, b = st.columns(2)
                a.image(img, caption="Gốc", width="stretch")
                b.image(res["annotated_rgb"], caption="Kết quả", width="stretch")
            buf = io.BytesIO()
            Image.fromarray(res["annotated_rgb"]).save(buf, format="PNG")
            st.download_button("Tải ảnh kết quả", buf.getvalue(), f"{Path(img_name).stem}_{name.replace(' ', '_')}.png", "image/png")

    # ---------------- So sánh ----------------
    with tab_cmp:
        def pick(pref: str, fallback: int) -> int:
            return labels.index(pref) if pref in labels else fallback

        ca, cb = st.columns(2)
        fmt = lambda lb: f"{model_caption(all_models[lb])} · {all_models[lb]['group']}"  # noqa: E731
        label_a = ca.selectbox("Mô hình A", labels, index=0, key="cmp_a", format_func=fmt)
        label_b = cb.selectbox("Mô hình B", labels, index=min(1, len(labels) - 1), key="cmp_b", format_func=fmt)

        cimg, cname = image_input("cmp", samples)
        if cimg is not None:
            with st.spinner("Đang xử lý..."):
                outs = []
                for lb in (label_a, label_b):
                    m, _ = get_cached_model(str(all_models[lb]["weight_path"]))
                    outs.append(run_inference(m, cimg, **infer))
            for col, lb, r in zip(st.columns(2), (label_a, label_b), outs):
                with col:
                    st.markdown(f"**{lb}**")
                    render_chips(r["counts"])
                    st.markdown(f'<p class="meta">{r["latency_ms"]:.0f} ms · {r["total_boxes"]} đối tượng</p>', unsafe_allow_html=True)
                    st.image(r["annotated_rgb"], width="stretch")
            ra, rb = outs
            rows = [
                {"Class": CLASS_META[c]["vi"], "A": ra["counts"].get(c, 0), "B": rb["counts"].get(c, 0)}
                for c in CLASS_ORDER
            ]
            with st.expander("Số lượng theo class"):
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    # ---------------- Video ----------------
    with tab_vid:
        video = st.file_uploader("Video", type=["mp4", "avi", "mov"], label_visibility="collapsed")
        c1, c2, c3 = st.columns(3)
        stride = c1.slider("Bước khung hình", 1, 10, 1 if has_cuda else 3)
        max_frames = c2.number_input("Số khung tối đa (0 = hết)", 0, 5000, 300, 50)
        save_mp4 = c3.checkbox("Xuất video kết quả", value=True)

        if video is not None and st.button("Chạy", type="primary"):
            in_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(video.name).suffix or ".mp4")
            out_path, writer, cap = None, None, None
            try:
                in_tmp.write(video.read())
                in_tmp.close()
                cap = cv2.VideoCapture(in_tmp.name)
                if not cap.isOpened():
                    st.error("Không mở được video.")
                else:
                    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
                    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
                    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    if save_mp4 and w > 0 and h > 0:
                        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                        out_path = tmp.name
                        tmp.close()
                        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), max(fps_in / stride, 1.0), (w, h))

                    bar, status, view = st.progress(0), st.empty(), st.empty()
                    idx = done = bad = 0
                    agg = {c: 0 for c in CLASS_ORDER}
                    t0 = time.perf_counter()
                    while cap.isOpened():
                        ok, frame = cap.read()
                        if not ok:
                            break
                        idx += 1
                        if (idx - 1) % stride:
                            continue
                        r = run_inference(model, frame, **infer)
                        done += 1
                        for c in CLASS_ORDER:
                            agg[c] += r["counts"].get(c, 0)
                        bad += r["ppe_status"]["level"] == "violation"
                        if writer is not None:
                            writer.write(cv2.cvtColor(r["annotated_rgb"], cv2.COLOR_RGB2BGR))
                        view.image(r["annotated_rgb"], width="stretch")
                        status.caption(
                            f"Khung {idx}{f'/{total}' if total else ''} · "
                            f"{done / max(time.perf_counter() - t0, 1e-6):.1f} FPS · vi phạm {bad}/{done}"
                        )
                        if max_frames:
                            bar.progress(min(done / max_frames, 1.0))
                            if done >= max_frames:
                                break
                        elif total:
                            bar.progress(min(idx / total, 1.0))
                    bar.progress(1.0)
                    st.success(f"Hoàn tất: {done} khung, {bad} khung có vi phạm.")
                    render_chips(agg)
                    if writer is not None:
                        writer.release()
                        writer = None
                    if out_path and os.path.exists(out_path):
                        with open(out_path, "rb") as f:
                            st.download_button("Tải video kết quả", f.read(), f"{Path(video.name).stem}_{name.replace(' ', '_')}.mp4", "video/mp4")
            finally:
                if cap is not None:
                    cap.release()
                if writer is not None:
                    writer.release()
                for p in (in_tmp.name, out_path):
                    if p and os.path.exists(p):
                        try:
                            os.remove(p)
                        except OSError:
                            pass


if __name__ == "__main__":
    main()
