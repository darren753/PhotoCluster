import streamlit as st
from pathlib import Path
import subprocess
import os

st.set_page_config(page_title="PhotoCluster UI", layout="centered")
st.title("📸 PhotoCluster - Photo Filtering UI")

st.markdown("""
- **Step 1:** Select the folder containing your photos
- **Step 2:** Select the output folder for results
- **Step 3:** Choose filter type(s) (scene, duplicate, face)
- **Step 4:** Click 'Start' to run the process
""")

import subprocess
from folder_state import save_folder, load_folder

# Step 1: Input folder selection
st.markdown("**1️⃣ 選擇照片資料夾：**")
input_state_file = "input_folder.txt"
def_input_dir = str(Path.cwd() / "photos")
input_dir = load_folder(input_state_file, def_input_dir)
if st.button("選擇照片資料夾（本地彈窗）"):
    folder = subprocess.run(["python", "src/folder_picker.py", "請選擇照片資料夾"], capture_output=True, text=True)
    selected = folder.stdout.strip()
    if selected:
        input_dir = selected
        save_folder(input_dir, input_state_file)
        st.success(f"已選擇：{input_dir}")
    else:
        st.warning("未選擇任何資料夾")
st.write(f"目前選擇：{input_dir}")

# Step 2: Output folder selection
st.markdown("**2️⃣ 選擇輸出資料夾：**")
output_state_file = "output_folder.txt"
def_output_dir = str(Path.cwd() / "output")
output_dir = load_folder(output_state_file, def_output_dir)
if st.button("選擇輸出資料夾（本地彈窗）"):
    folder = subprocess.run(["python", "src/folder_picker.py", "請選擇輸出資料夾"], capture_output=True, text=True)
    selected = folder.stdout.strip()
    if selected:
        output_dir = selected
        save_folder(output_dir, output_state_file)
        st.success(f"已選擇：{output_dir}")
    else:
        st.warning("未選擇任何資料夾")
st.write(f"目前選擇：{output_dir}")

# Step 3: Filter type selection
filter_types = st.multiselect(
    "3️⃣ Filter types:",
    ["Scene", "Duplicate", "Face"],
    default=["Scene", "Duplicate", "Face"]
)

# Step 3.5: Face/CLIP embedding fusion weight
face_alpha = st.slider(
    "臉部特徵與外觀特徵融合權重 (alpha, 1=只看五官, 0=只看外觀)",
    min_value=0.0, max_value=1.0, value=0.5, step=0.05
)

# Step 4: Start button
if st.button("🚀 Start Filtering"):
    st.info("Starting filtering process...")
    cmds = []
    # Set environment variables for input/output
    os.environ["PHOTOCLUSTER_PHOTOS"] = input_dir
    os.environ["PHOTOCLUSTER_OUTPUT"] = output_dir
    os.environ["FACE_CLUSTER_ALPHA"] = str(face_alpha)

    if "Face" in filter_types:
        cmds.append(["python", "src/faces_index.py"])
        cmds.append(["python", "src/cluster_faces.py"])
    if "Scene" in filter_types:
        cmds.append(["python", "src/clip_index.py"])
        cmds.append(["python", "src/cluster_themes.py"])
    if "Duplicate" in filter_types:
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
