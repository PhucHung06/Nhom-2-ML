import streamlit as st
from ultralytics import YOLO
import cv2
import tempfile
from PIL import Image
import numpy as np

st.set_page_config(page_title="YOLOv12 Detection App", layout="wide")

st.sidebar.title("Cấu hình Model")

model_path = st.sidebar.text_input("Đường dẫn Model (.pt):", "yolov12n_best.pt")

img_size = st.sidebar.selectbox(
    "Input Scale (imgsz):",
    options=[640, 1024, 1280, 1920],
    index=0,
    help="Size lớn giúp phát hiện vật thể nhỏ tốt hơn nhưng chậm hơn."
)

conf_threshold = 0.4

use_tta = st.sidebar.checkbox("Bật TTA", value=False)

@st.cache_resource
def load_model(path):
    try:
        return YOLO(path)
    except Exception as e:
        st.error(f"Không thể load model tại '{path}'. Lỗi: {e}")
        return None

model = load_model(model_path)

st.title("YOLOv12 + Scale Detection")

if model:
    tab1, tab2 = st.tabs(["Ảnh", "Video"])

    with tab1:
        uploaded_file = st.file_uploader("Upload ảnh", type=['jpg', 'png', 'jpeg'])
        if uploaded_file:
            image = Image.open(uploaded_file)
            col1, col2 = st.columns(2)
            
            with col1:
                st.image(image, caption="Ảnh gốc", use_container_width=True)
                if st.button("Detect Ảnh"):
                    with st.spinner("Đang xử lý..."):
                        results = model.predict(
                            image, 
                            imgsz=img_size, 
                            conf=conf_threshold, 
                            augment=use_tta
                        )
                        
                        res_plotted = results[0].plot()
                        with col2:
                            st.image(res_plotted, caption=f"Kết quả (Scale: {img_size})", use_container_width=True)

    with tab2:
        uploaded_video = st.file_uploader("Upload video", type=['mp4', 'avi'])
        if uploaded_video:
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(uploaded_video.read())
            
            if st.button("Detect Video"):
                st_frame = st.empty()
                cap = cv2.VideoCapture(tfile.name)
                
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    results = model.predict(
                        frame, 
                        imgsz=img_size, 
                        conf=conf_threshold, 
                        augment=use_tta,
                        verbose=False
                    )
                    
                    res_plotted = results[0].plot()
                    res_plotted = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)
                    
                    st_frame.image(res_plotted, channels="RGB", use_container_width=True)
                
                cap.release()
else:
    st.warning("Vui lòng kiểm tra đường dẫn file model .pt")