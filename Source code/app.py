"""Streamlit Web Demo for PPE Detection across 7 YOLO models (+ SCALE)."""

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

import altair as alt
import cv2
import pandas as pd
import streamlit as st
import torch
from PIL import Image

from demo_utils import (
    CLASS_META,
    CLASS_ORDER,
    TABLE2_CLASS_COLS,
    counts_to_dataframe,
    enrich_benchmark_for_charts,
    evaluate_ppe_status,
    get_available_models,
    load_benchmark_table,
    load_val_sample_paths,
    load_yolo_model,
    run_inference,
)

st.set_page_config(
    page_title="PPE Detection Demo — 7 YOLO Models",
    page_icon="🦺",
    layout="wide",
)


@st.cache_resource(show_spinner="Đang nạp trọng số mô hình...")
def get_cached_model(weight_path: str):
    return load_yolo_model(weight_path)


@st.cache_data(show_spinner=False)
def get_val_samples() -> list[str]:
    return [str(p) for p in load_val_sample_paths()]


@st.cache_data(show_spinner=False)
def get_benchmark_df() -> pd.DataFrame:
    return load_benchmark_table()


def render_ppe_banner(status: dict) -> None:
    level = status.get("level", "empty")
    title = status.get("title", "")
    message = status.get("message", "")
    if level == "violation":
        st.error(f"**{title}** — {message}", icon="🚨")
    elif level == "safe":
        st.success(f"**{title}** — {message}", icon="✅")
    else:
        st.info(f"**{title}** — {message}", icon="ℹ️")


def image_input_selector(key_prefix: str, val_samples: list[str]) -> tuple[Image.Image | None, str]:
    """Render Val sample / Upload selector and return (PIL Image, caption/name)."""
    source_mode = st.radio(
        "Nguồn ảnh đầu vào:",
        options=["Ảnh mẫu tập Val (SFCHD)", "Tải ảnh lên (Upload)"],
        horizontal=True,
        key=f"{key_prefix}_source_mode",
    )

    if source_mode == "Ảnh mẫu tập Val (SFCHD)":
        if not val_samples:
            st.warning("Không tìm thấy ảnh mẫu trong `data/QY_final_dataset/val.txt`. Hãy dùng chế độ Upload.")
            return None, ""

        state_key = f"{key_prefix}_val_idx"
        if state_key not in st.session_state:
            st.session_state[state_key] = 0

        col_sel, col_btn = st.columns([4, 1])
        with col_btn:
            st.write("")
            if st.button("🎲 Lấy ảnh ngẫu nhiên", key=f"{key_prefix}_rand_btn", width="stretch"):
                st.session_state[state_key] = random.randint(0, len(val_samples) - 1)

        with col_sel:
            sample_labels = [Path(p).name for p in val_samples]
            selected_idx = st.selectbox(
                f"Chọn ảnh từ tập Val ({len(val_samples)} ảnh):",
                options=range(len(val_samples)),
                index=st.session_state[state_key],
                format_func=lambda i: f"[{i + 1}] {sample_labels[i]}",
                key=f"{key_prefix}_val_select",
            )
            st.session_state[state_key] = selected_idx

        img_path = Path(val_samples[selected_idx])
        return Image.open(img_path).convert("RGB"), img_path.name

    uploaded = st.file_uploader(
        "Tải ảnh công trường (.jpg, .jpeg, .png):",
        type=["jpg", "jpeg", "png"],
        key=f"{key_prefix}_uploader",
    )
    if uploaded is None:
        return None, ""
    return Image.open(uploaded).convert("RGB"), uploaded.name


def main() -> None:
    models_info = get_available_models()
    available_models = [m for m in models_info if m["exists"]]
    model_map = {m["name"]: m for m in models_info}
    bench_df = get_benchmark_df()
    bench_lookup = (
        bench_df.set_index("Method").to_dict(orient="index") if not bench_df.empty else {}
    )
    val_samples = get_val_samples()
    has_cuda = torch.cuda.is_available()

    # --- SIDEBAR ---
    st.sidebar.title("⚙️ Cấu hình Mô hình & Suy luận")

    if not available_models:
        st.error(
            "Không tìm thấy trọng số `best.pt` nào trong `runs/benchmark_runs/*/weights/best.pt`."
        )
        return

    available_names = [m["name"] for m in available_models]
    default_idx = (
        available_names.index("YOLOv12n + SCALE")
        if "YOLOv12n + SCALE" in available_names
        else 0
    )

    selected_model_name = st.sidebar.selectbox(
        "Chọn mô hình chính:",
        options=available_names,
        index=default_idx,
        help="Chuyển đổi trực tiếp giữa 7 mô hình đã huấn luyện trong runs/benchmark_runs/.",
    )

    active_model_info = model_map[selected_model_name]
    active_weight_path = str(active_model_info["weight_path"])
    active_display_name = selected_model_name

    # Compact info card for active model
    arch_badge = "🧩 + SCALE" if active_model_info["has_scale"] else "📦 Baseline"
    metrics_row = bench_lookup.get(selected_model_name)
    if metrics_row:
        st.sidebar.info(
            f"**{selected_model_name}** ({arch_badge})\n\n"
            f"- Kích thước: `{active_model_info['size_mb']:.2f} MB`\n"
            f"- mAP(0.5): `{metrics_row['mAP(0.5)']:.4f}`\n"
            f"- mAP(0.5:0.95): `{metrics_row['mAP(0.5:0.95)']:.4f}`"
        )
    else:
        st.sidebar.info(
            f"**{selected_model_name}** ({arch_badge}) — `{active_model_info['size_mb']:.2f} MB`"
        )

    with st.sidebar.expander("Đường dẫn .pt tùy chỉnh (nâng cao)"):
        use_custom_pt = st.checkbox("Dùng file .pt tùy chỉnh", value=False)
        custom_pt_path = st.text_input(
            "Đường dẫn file .pt:",
            value=active_weight_path,
            disabled=not use_custom_pt,
        )
        if use_custom_pt and custom_pt_path.strip():
            active_weight_path = custom_pt_path.strip()
            active_display_name = f"Custom ({Path(active_weight_path).name})"

    st.sidebar.divider()
    st.sidebar.subheader("Tham số suy luận")

    img_size = st.sidebar.selectbox(
        "Input Size (imgsz):",
        options=[512, 640, 1024, 1280],
        index=0,
        help="512 là kích thước lúc huấn luyện; size lớn hơn giúp thấy vật thể nhỏ rõ hơn nhưng chậm hơn.",
    )
    conf_threshold = st.sidebar.slider(
        "Confidence Threshold:",
        min_value=0.05,
        max_value=0.95,
        value=0.35,
        step=0.05,
    )
    iou_threshold = st.sidebar.slider(
        "IoU Threshold (NMS):",
        min_value=0.10,
        max_value=0.90,
        value=0.45,
        step=0.05,
    )
    use_tta = st.sidebar.checkbox("Bật TTA (Test-Time Augmentation)", value=False)

    st.sidebar.divider()
    device_label = (
        f"GPU CUDA ({torch.cuda.get_device_name(0)})" if has_cuda else "CPU (PyTorch)"
    )
    st.sidebar.caption(f"Thiết bị chạy: **{device_label}**")

    # Load primary model
    try:
        primary_model, primary_has_scale = get_cached_model(active_weight_path)
    except Exception as exc:
        st.error(f"Không thể nạp mô hình tại `{active_weight_path}`. Lỗi: {exc}")
        return

    # --- MAIN HEADER ---
    st.title("🦺 PPE Detection Demo — So sánh 7 Mô hình YOLO & Module SCALE")
    st.caption(
        "Hệ thống nhận diện trang bị bảo hộ lao động trên công trường (SFCHD — 7 class) "
        "hỗ trợ chuyển đổi tức thì giữa các mô hình Baseline và + SCALE."
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🖼️ Nhận diện Ảnh",
            "⚖️ So sánh 2 Mô hình",
            "🎬 Nhận diện Video",
            "📊 Bảng & Biểu đồ Benchmark (Table 2)",
        ]
    )

    # =========================================================================
    # TAB 1: SINGLE MODEL IMAGE DETECTION
    # =========================================================================
    with tab1:
        img, img_name = image_input_selector("tab1", val_samples)
        if img is not None:
            with st.spinner(f"Đang chạy {active_display_name} trên ảnh `{img_name}`..."):
                res = run_inference(
                    primary_model,
                    img,
                    imgsz=img_size,
                    conf=conf_threshold,
                    iou=iou_threshold,
                    use_tta=use_tta,
                )

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Mô hình", active_display_name, "SCALE" if primary_has_scale else "Baseline")
            k2.metric("Tổng đối tượng", res["total_boxes"])
            k3.metric("Thời gian suy luận", f"{res['latency_ms']:.1f} ms")
            k4.metric("Tốc độ ước tính", f"{res['fps']:.1f} FPS")

            render_ppe_banner(res["ppe_status"])

            col_orig, col_pred = st.columns(2)
            with col_orig:
                st.image(img, caption=f"Ảnh gốc — {img_name}", width="stretch")
            with col_pred:
                st.image(
                    res["annotated_rgb"],
                    caption=f"Kết quả ({active_display_name} | imgsz={img_size}, conf={conf_threshold:.2f})",
                    width="stretch",
                )

            col_tbl, col_dl = st.columns([3, 1])
            with col_tbl:
                st.subheader("Thống kê chi tiết 7 class")
                st.dataframe(
                    counts_to_dataframe(res["counts"]),
                    hide_index=True,
                    width="stretch",
                )
            with col_dl:
                st.write("")
                st.write("")
                buf = io.BytesIO()
                Image.fromarray(res["annotated_rgb"]).save(buf, format="PNG")
                st.download_button(
                    label="⬇️ Tải ảnh kết quả (.png)",
                    data=buf.getvalue(),
                    file_name=f"{Path(img_name).stem}_{active_display_name.replace(' ', '_')}.png",
                    mime="image/png",
                    width="stretch",
                )
        else:
            st.info("Hãy chọn một ảnh mẫu từ tập Val hoặc tải ảnh từ máy tính để bắt đầu.")

    # =========================================================================
    # TAB 2: SIDE-BY-SIDE 2-MODEL COMPARISON
    # =========================================================================
    with tab2:
        st.subheader("Đối chiếu trực quan 2 mô hình trên cùng 1 ảnh")

        if "cmp_model_a" not in st.session_state:
            st.session_state["cmp_model_a"] = (
                "YOLOv12n" if "YOLOv12n" in available_names else available_names[0]
            )
        if "cmp_model_b" not in st.session_state:
            st.session_state["cmp_model_b"] = (
                "YOLOv12n + SCALE" if "YOLOv12n + SCALE" in available_names else available_names[-1]
            )

        p1, p2, p3 = st.columns(3)
        if p1.button("⚡ YOLOv12n vs YOLOv12n + SCALE", width="stretch"):
            if "YOLOv12n" in available_names and "YOLOv12n + SCALE" in available_names:
                st.session_state["cmp_model_a"] = "YOLOv12n"
                st.session_state["cmp_model_b"] = "YOLOv12n + SCALE"
        if p2.button("⚡ YOLOv8 vs YOLOv8 + SCALE", width="stretch"):
            if "YOLOv8" in available_names and "YOLOv8 + SCALE" in available_names:
                st.session_state["cmp_model_a"] = "YOLOv8"
                st.session_state["cmp_model_b"] = "YOLOv8 + SCALE"
        if p3.button("⚡ YOLOv11n vs YOLOv11n + SCALE", width="stretch"):
            if "YOLOv11n" in available_names and "YOLOv11n + SCALE" in available_names:
                st.session_state["cmp_model_a"] = "YOLOv11n"
                st.session_state["cmp_model_b"] = "YOLOv11n + SCALE"

        sel_a_col, sel_b_col = st.columns(2)
        with sel_a_col:
            model_a_name = st.selectbox(
                "Mô hình A (Bên trái):",
                options=available_names,
                key="cmp_model_a",
            )
        with sel_b_col:
            model_b_name = st.selectbox(
                "Mô hình B (Bên phải):",
                options=available_names,
                key="cmp_model_b",
            )

        cmp_img, cmp_img_name = image_input_selector("tab2", val_samples)
        if cmp_img is not None:
            model_a, a_scale = get_cached_model(str(model_map[model_a_name]["weight_path"]))
            model_b, b_scale = get_cached_model(str(model_map[model_b_name]["weight_path"]))

            with st.spinner(f"Đang chạy so sánh {model_a_name} và {model_b_name}..."):
                res_a = run_inference(
                    model_a, cmp_img, imgsz=img_size, conf=conf_threshold, iou=iou_threshold, use_tta=use_tta
                )
                res_b = run_inference(
                    model_b, cmp_img, imgsz=img_size, conf=conf_threshold, iou=iou_threshold, use_tta=use_tta
                )

            map_a = bench_lookup.get(model_a_name, {}).get("mAP(0.5:0.95)")
            map_b = bench_lookup.get(model_b_name, {}).get("mAP(0.5:0.95)")

            col_a, col_b = st.columns(2)
            with col_a:
                badge_a = "+ SCALE" if a_scale else "Baseline"
                st.markdown(f"### A: {model_a_name} (`{badge_a}`)")
                m1, m2, m3 = st.columns(3)
                m1.metric("mAP(0.5:0.95)", f"{map_a:.4f}" if map_a is not None else "N/A")
                m2.metric("Độ trễ", f"{res_a['latency_ms']:.1f} ms")
                m3.metric("Tổng box", res_a["total_boxes"])
                render_ppe_banner(res_a["ppe_status"])
                st.image(res_a["annotated_rgb"], caption=f"{model_a_name} — {cmp_img_name}", width="stretch")

            with col_b:
                badge_b = "+ SCALE" if b_scale else "Baseline"
                st.markdown(f"### B: {model_b_name} (`{badge_b}`)")
                m1, m2, m3 = st.columns(3)
                delta_map = f"{map_b - map_a:+.4f}" if (map_a is not None and map_b is not None) else None
                m1.metric("mAP(0.5:0.95)", f"{map_b:.4f}" if map_b is not None else "N/A", delta=delta_map)
                m2.metric(
                    "Độ trễ",
                    f"{res_b['latency_ms']:.1f} ms",
                    delta=f"{res_b['latency_ms'] - res_a['latency_ms']:+.1f} ms",
                    delta_color="inverse",
                )
                m3.metric(
                    "Tổng box",
                    res_b["total_boxes"],
                    delta=f"{res_b['total_boxes'] - res_a['total_boxes']:+d}",
                )
                render_ppe_banner(res_b["ppe_status"])
                st.image(res_b["annotated_rgb"], caption=f"{model_b_name} — {cmp_img_name}", width="stretch")

            st.subheader("Bảng so sánh số lượng phát hiện theo từng class")
            cmp_rows = []
            for cls_name in CLASS_ORDER:
                cnt_a = res_a["counts"].get(cls_name, 0)
                cnt_b = res_b["counts"].get(cls_name, 0)
                cmp_rows.append(
                    {
                        "Class": cls_name,
                        "Nhãn tiếng Việt": CLASS_META[cls_name]["vi"],
                        model_a_name: cnt_a,
                        model_b_name: cnt_b,
                        "Chênh lệch (B - A)": cnt_b - cnt_a,
                    }
                )
            st.dataframe(pd.DataFrame(cmp_rows), hide_index=True, width="stretch")

    # =========================================================================
    # TAB 3: VIDEO DETECTION (CPU-OPTIMIZED)
    # =========================================================================
    with tab3:
        st.subheader(f"Nhận diện Video bằng mô hình: {active_display_name}")
        uploaded_video = st.file_uploader(
            "Tải video công trường (.mp4, .avi, .mov):",
            type=["mp4", "avi", "mov"],
            key="tab3_video_uploader",
        )

        v1, v2, v3 = st.columns(3)
        with v1:
            frame_stride = st.slider(
                "Frame Stride (xử lý mỗi N khung hình):",
                min_value=1,
                max_value=10,
                value=1 if has_cuda else 3,
                help="Trên CPU nên đặt 3–5 để chạy mượt mà hơn.",
            )
        with v2:
            max_frames = st.number_input(
                "Giới hạn số frame xử lý (0 = toàn bộ):",
                min_value=0,
                max_value=5000,
                value=300,
                step=50,
            )
        with v3:
            st.write("")
            save_mp4 = st.checkbox("Lưu video kết quả (.mp4) để tải về", value=True)

        if uploaded_video is not None:
            if st.button("▶️ Bắt đầu Detect Video", type="primary"):
                suffix = Path(uploaded_video.name).suffix or ".mp4"
                in_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
                out_tmp_path = None
                writer = None
                cap = None

                try:
                    in_tmp.write(uploaded_video.read())
                    in_tmp.close()

                    cap = cv2.VideoCapture(in_tmp.name)
                    if not cap.isOpened():
                        st.error("Không thể mở file video đã tải lên.")
                    else:
                        total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
                        orig_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

                        if save_mp4 and width > 0 and height > 0:
                            out_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                            out_tmp_path = out_tmp.name
                            out_tmp.close()
                            out_fps = max(orig_fps / frame_stride, 1.0)
                            writer = cv2.VideoWriter(
                                out_tmp_path,
                                cv2.VideoWriter_fourcc(*"mp4v"),
                                out_fps,
                                (width, height),
                            )

                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        frame_placeholder = st.empty()

                        frame_idx = 0
                        processed_count = 0
                        violation_frames = 0
                        agg_counts = {c: 0 for c in CLASS_ORDER}
                        t_start = time.perf_counter()

                        while cap.isOpened():
                            ret, frame = cap.read()
                            if not ret:
                                break
                            frame_idx += 1

                            if (frame_idx - 1) % frame_stride != 0:
                                continue

                            res = run_inference(
                                primary_model,
                                frame,
                                imgsz=img_size,
                                conf=conf_threshold,
                                iou=iou_threshold,
                                use_tta=use_tta,
                            )
                            processed_count += 1

                            for c in CLASS_ORDER:
                                agg_counts[c] += res["counts"].get(c, 0)
                            if res["ppe_status"]["level"] == "violation":
                                violation_frames += 1

                            annotated_rgb = res["annotated_rgb"]
                            if writer is not None:
                                writer.write(cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR))

                            frame_placeholder.image(
                                annotated_rgb,
                                caption=f"Frame {frame_idx} | {res['latency_ms']:.1f} ms ({res['fps']:.1f} FPS)",
                                width="stretch",
                            )

                            elapsed_total = max(time.perf_counter() - t_start, 1e-6)
                            avg_fps = processed_count / elapsed_total
                            status_text.info(
                                f"Đã xử lý **{processed_count}** frame (khung hình #{frame_idx}"
                                + (f" / {total_video_frames}" if total_video_frames > 0 else "")
                                + f") — Tốc độ trung bình: **{avg_fps:.1f} FPS** | "
                                f"Khung hình có vi phạm PPE: **{violation_frames}**"
                            )

                            if max_frames > 0:
                                progress_bar.progress(min(processed_count / max_frames, 1.0))
                                if processed_count >= max_frames:
                                    break
                            elif total_video_frames > 0:
                                progress_bar.progress(min(frame_idx / total_video_frames, 1.0))

                        progress_bar.progress(1.0)
                        st.success(
                            f"Hoàn tất! Đã xử lý {processed_count} khung hình "
                            f"(phát hiện vi phạm PPE ở {violation_frames}/{processed_count} khung hình)."
                        )
                        st.dataframe(
                            counts_to_dataframe(agg_counts),
                            hide_index=True,
                            width="stretch",
                        )

                        if writer is not None:
                            writer.release()
                            writer = None
                        if out_tmp_path and os.path.exists(out_tmp_path):
                            with open(out_tmp_path, "rb") as vf:
                                video_bytes = vf.read()
                            st.download_button(
                                label="⬇️ Tải video kết quả (.mp4)",
                                data=video_bytes,
                                file_name=f"{Path(uploaded_video.name).stem}_{active_display_name.replace(' ', '_')}.mp4",
                                mime="video/mp4",
                            )
                finally:
                    if cap is not None:
                        cap.release()
                    if writer is not None:
                        writer.release()
                    for p in (in_tmp.name, out_tmp_path):
                        if p and os.path.exists(p):
                            try:
                                os.remove(p)
                            except OSError:
                                pass

    # =========================================================================
    # TAB 4: BENCHMARK TABLE 2 & CHARTS
    # =========================================================================
    with tab4:
        st.subheader("Table 2: Hiệu năng của 7 mô hình trên tập SFCHD (Val)")
        if bench_df.empty:
            st.warning("Chưa tìm thấy file `runs/benchmark_runs/table2_results.csv`.")
        else:
            numeric_cols = [c for c in bench_df.columns if c != "Method"]

            # Dynamic KPI callouts from CSV
            best_map95_row = bench_df.loc[bench_df["mAP(0.5:0.95)"].idxmax()]
            best_map50_row = bench_df.loc[bench_df["mAP(0.5)"].idxmax()]
            best_blur_row = bench_df.loc[bench_df["Blurred Clothing"].idxmax()]

            c1, c2, c3 = st.columns(3)
            c1.metric(
                "Cao nhất mAP(0.5:0.95)",
                f"{best_map95_row['mAP(0.5:0.95)']:.4f}",
                best_map95_row["Method"],
            )
            c2.metric(
                "Cao nhất mAP(0.5)",
                f"{best_map50_row['mAP(0.5)']:.4f}",
                best_map50_row["Method"],
            )
            c3.metric(
                "Cao nhất Blurred Clothing",
                f"{best_blur_row['Blurred Clothing']:.4f}",
                best_blur_row["Method"],
            )

            styled_df = (
                bench_df.style.highlight_max(subset=numeric_cols, axis=0, color="#d4edda")
                .format({col: "{:.4f}" for col in numeric_cols})
            )
            st.dataframe(styled_df, hide_index=True, width="stretch")

            chart_df = enrich_benchmark_for_charts(bench_df)

            st.subheader("So sánh mAP(0.5:0.95) và mAP(0.5) giữa Baseline và + SCALE")
            map_melt = chart_df.melt(
                id_vars=["Method", "Architecture", "Family"],
                value_vars=["mAP(0.5)", "mAP(0.5:0.95)"],
                var_name="Metric",
                value_name="Score",
            )
            map_chart = (
                alt.Chart(map_melt)
                .mark_bar()
                .encode(
                    x=alt.X("Method:N", sort=list(bench_df["Method"]), title="Mô hình"),
                    y=alt.Y("Score:Q", title="Điểm mAP", scale=alt.Scale(zero=False)),
                    color=alt.Color(
                        "Architecture:N",
                        scale=alt.Scale(domain=["Baseline", "+ SCALE"], range=["#6c757d", "#1f77b4"]),
                        title="Kiến trúc",
                    ),
                    column=alt.Column("Metric:N", title=None),
                    tooltip=["Method", "Architecture", "Metric", alt.Tooltip("Score:Q", format=".4f")],
                )
                .properties(height=320)
            )
            st.altair_chart(map_chart, width="stretch")

            st.subheader("So sánh AP(0.50:0.95) theo từng Class")
            selected_classes = st.multiselect(
                "Chọn các class muốn hiển thị:",
                options=TABLE2_CLASS_COLS,
                default=["Safety Helmet", "Head", "Blurred Clothing", "Blurred Head"],
            )
            if selected_classes:
                cls_melt = chart_df.melt(
                    id_vars=["Method", "Architecture"],
                    value_vars=selected_classes,
                    var_name="Category",
                    value_name="AP",
                )
                cls_chart = (
                    alt.Chart(cls_melt)
                    .mark_bar()
                    .encode(
                        x=alt.X("Category:N", title="Class"),
                        xOffset="Method:N",
                        y=alt.Y("AP:Q", title="AP(0.50:0.95)"),
                        color=alt.Color("Method:N", sort=list(bench_df["Method"]), title="Mô hình"),
                        tooltip=["Method", "Category", alt.Tooltip("AP:Q", format=".4f")],
                    )
                    .properties(height=360)
                )
                st.altair_chart(cls_chart, width="stretch")


if __name__ == "__main__":
    main()
