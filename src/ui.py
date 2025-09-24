import streamlit as st
from pathlib import Path
import subprocess
import os 
from folder_state import save_folder, load_folder

# 設置頁面配置
st.set_page_config(
    page_title="PhotoCluster",
    page_icon="📸",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# 自定義 CSS 實現 Apple 風格
def set_apple_style():
    st.markdown("""
    <style>
        /* 整體風格 */
        .main {
            max-width: 800px;
            padding: 2rem;
        }
        
        /* 標題 */
        h1 {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            font-weight: 600;
            color: #1d1d1f;
            margin-bottom: 1.5rem;
        }
        
        /* 按鈕 */
        .stButton>button {
            background-color: #0071e3;
            color: white;
            border: none;
            border-radius: 12px;
            padding: 0.5rem 1.5rem;
            font-size: 14px;
            font-weight: 500;
            transition: all 0.2s;
            width: 100%;
            margin: 0.5rem 0;
        }
        
        .stButton>button:hover {
            background-color: #0077ed;
            transform: translateY(-1px);
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
        }
        
        /* 選擇框 */
        .stMultiSelect [data-baseweb=select] {
            border-radius: 12px;
            padding: 0.5rem;
            border: 1px solid #d2d2d7;
        }
        
        /* 滑桿 */
        .stSlider .stSliderThumb {
            background-color: #0071e3 !important;
        }
        
        .stSlider .stSliderTrack {
            background-color: #d2d2d7 !important;
        }
        
        /* 卡片效果 */
        .block-container {
            background: white;
            border-radius: 18px;
            padding: 2rem;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.05);
            margin-bottom: 1.5rem;
        }
        
        /* 響應式設計 */
        @media (max-width: 768px) {
            .main {
                padding: 1rem;
            }
        }
    </style>
    """, unsafe_allow_html=True)

# 應用樣式
set_apple_style()

# 主界面
st.title("📸 PhotoCluster")

# 步驟 1: 選擇照片資料夾
with st.container():
    st.markdown("### 1. 選擇照片資料夾")
    input_state_file = "input_folder.txt"
    def_input_dir = str(Path.cwd() / "photos")
    input_dir = load_folder(input_state_file, def_input_dir)
    
    col1, col2 = st.columns([3, 1])
    with col1:
        input_dir = st.text_input("資料夾路徑", value=input_dir, label_visibility="collapsed")
    with col2:
        if st.button("瀏覽..."):
            folder = subprocess.run(["python", "src/folder_picker.py", "請選擇照片資料夾"], 
                                 capture_output=True, text=True)
            if folder.stdout.strip():
                input_dir = folder.stdout.strip()
                save_folder(input_dir, input_state_file)
                st.experimental_rerun()

# 步驟 2: 選擇輸出資料夾
with st.container():
    st.markdown("### 2. 選擇輸出資料夾")
    output_state_file = "output_folder.txt"
    def_output_dir = str(Path.cwd() / "output")
    output_dir = load_folder(output_state_file, def_output_dir)
    
    col1, col2 = st.columns([3, 1])
    with col1:
        output_dir = st.text_input("輸出資料夾路徑", value=output_dir, label_visibility="collapsed", key="output_dir")
    with col2:
        if st.button("瀏覽...", key="browse_output"):
            folder = subprocess.run(["python", "src/folder_picker.py", "請選擇輸出資料夾"], 
                                 capture_output=True, text=True)
            if folder.stdout.strip():
                output_dir = folder.stdout.strip()
                save_folder(output_dir, output_state_file)
                st.experimental_rerun()

# 步驟 3: 選擇過濾類型
with st.container():
    st.markdown("### 3. 選擇過濾類型")
    filter_types = st.multiselect(
        "選擇要應用的過濾器",
        ["場景 (Scene)", "重複照片 (Duplicate)", "人臉 (Face)"],
        default=["場景 (Scene)", "重複照片 (Duplicate)", "人臉 (Face)"],
        label_visibility="collapsed"
    )

# 步驟 4: 進階設置
with st.expander("進階設置"):
    st.markdown("#### 人臉特徵權重")
    face_alpha = st.slider(
        "臉部特徵與外觀特徵融合權重",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        help="0 = 僅使用外觀特徵, 1 = 僅使用臉部特徵"
    )

# 開始按鈕
if st.button("🚀 開始處理", type="primary", use_container_width=True):
    if not input_dir or not output_dir:
        st.warning("請選擇輸入和輸出資料夾")
    else:
        with st.spinner("正在處理照片，請稍候..."):
            # 這裡添加你的處理邏輯
            cmds = []
            # Set environment variables for input/output
            os.environ["PHOTOCLUSTER_PHOTOS"] = input_dir
            os.environ["PHOTOCLUSTER_OUTPUT"] = output_dir
            os.environ["FACE_CLUSTER_ALPHA"] = str(face_alpha)

            if "人臉 (Face)" in filter_types:
                cmds.append(["python", "src/faces_index.py"])
                cmds.append(["python", "src/cluster_faces.py"])
            if "場景 (Scene)" in filter_types:
                cmds.append(["python", "src/clip_index.py"])
                cmds.append(["python", "src/cluster_themes.py"])
            if "重複照片 (Duplicate)" in filter_types:
                cmds.append(["python", "src/detect_duplicates.py"])

            for cmd in cmds:
                st.write(f"Running: {' '.join(cmd)}")
                try:
                    result = subprocess.run(cmd, cwd=Path.cwd(), capture_output=True, text=True)
                    if result.returncode == 0:
                        st.success(f"{' '.join(cmd)} completed successfully!")
                    else:
                        st.error(f"Error in {' '.join(cmd)}:\n{result.stderr}")
                except Exception as e:
                    st.error(f"Failed to run {' '.join(cmd)}: {e}")

            st.success("All selected filtering steps are complete!")
            st.balloons()
