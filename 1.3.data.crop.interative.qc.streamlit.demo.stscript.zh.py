import streamlit as st
from PIL import Image, ImageDraw
import json
import pandas as pd
from pathlib import Path
import os

# --- 页面配置 ---
st.set_page_config(layout="wide")
st.title("🖼️ 医学影像标注工具")

# --- 文件路径定义 ---
OUTPUT_DIR = Path("./1.3.data.crop.interative.qc.streamlit.demo.output")
DATA_JSON_PATH = OUTPUT_DIR / "data.json"
LABELS_CSV_PATH = OUTPUT_DIR / "labels.csv"

# --- 辅助函数 ---
def highlight_image_row(image, active_row_index):
    """在当前标注行上绘制高亮框"""
    if not isinstance(image, Image.Image):
        return image
    
    highlight_color = "yellow"
    img_with_box = image.copy().convert("RGB")
    draw = ImageDraw.Draw(img_with_box)
    
    row_height = 512 
    width = img_with_box.width
    top = active_row_index * row_height
    bottom = top + row_height
    
    draw.rectangle([0, top, width - 1, bottom - 1], outline=highlight_color, width=10)
    
    return img_with_box

def save_labels_to_csv():
    """将当前标注状态保存至 CSV 文件"""
    if not st.session_state.get('labels'):
        return

    final_labels = []
    sorted_subj = sorted(st.session_state.labels.keys())
    for subj_idx in sorted_subj:
        sorted_img = sorted(st.session_state.labels[subj_idx].keys())
        for img_idx in sorted_img:
            labels = st.session_state.labels[subj_idx][img_idx]
            subj_record = st.session_state.data[subj_idx]
            img_record = subj_record["images"][img_idx]
            final_labels.append({
                "pid": subj_record["pid"],
                "image_id": img_record["image_id"],
                "modality": labels.get("modality", "N/A"),
                "body_part_start": labels.get("body_part_start", "N/A"),
                "body_part_end": labels.get("body_part_end", "N/A")
            })
    
    if final_labels:
        df = pd.DataFrame(final_labels)
        df.to_csv(LABELS_CSV_PATH, index=False)

# --- 状态管理与自动加载 ---
def load_data_and_progress():
    st.session_state.data = []
    st.session_state.labels = {}
    st.session_state.current_subject_index = 0
    st.session_state.current_image_index = 0
    st.session_state.file_loaded = False
    st.session_state.confirm_delete = False
    st.session_state.hu_window = 'soft_tissue'

    if DATA_JSON_PATH.exists():
        with open(DATA_JSON_PATH, 'r') as f:
            st.session_state.data = json.load(f)
        st.session_state.file_loaded = True
        
        if LABELS_CSV_PATH.exists():
            df_labels = pd.read_csv(LABELS_CSV_PATH)
            pid_map = {str(subj['pid']): i for i, subj in enumerate(st.session_state.data)}
            img_map = {(subj_idx, img['image_id']): i for subj_idx, subj in enumerate(st.session_state.data) for i, img in enumerate(subj.get('images', []))}

            last_subj_idx, last_img_idx = 0, 0
            for _, row in df_labels.iterrows():
                subj_idx = pid_map.get(str(row['pid']))
                if subj_idx is None: continue
                
                img_idx = img_map.get((subj_idx, row['image_id']))
                if img_idx is None: continue

                if subj_idx not in st.session_state.labels:
                    st.session_state.labels[subj_idx] = {}
                st.session_state.labels[subj_idx][img_idx] = {
                    "modality": row["modality"],
                    "body_part_start": row["body_part_start"],
                    "body_part_end": row["body_part_end"]
                }
                last_subj_idx, last_img_idx = subj_idx, img_idx
            
            num_images_in_last_subject = len(st.session_state.data[last_subj_idx].get('images', []))
            if last_img_idx < num_images_in_last_subject - 1:
                st.session_state.current_subject_index = last_subj_idx
                st.session_state.current_image_index = last_img_idx + 1
            elif last_subj_idx < len(st.session_state.data) - 1:
                st.session_state.current_subject_index = last_subj_idx + 1
                st.session_state.current_image_index = 0
            else:
                 st.session_state.current_subject_index = last_subj_idx
                 st.session_state.current_image_index = last_img_idx

def clean_history():
    if LABELS_CSV_PATH.exists():
        os.remove(LABELS_CSV_PATH)
    st.session_state.labels = {}
    st.session_state.current_subject_index = 0
    st.session_state.current_image_index = 0
    st.session_state.confirm_delete = False
    st.success("标注历史已清除。")

if 'file_loaded' not in st.session_state:
    load_data_and_progress()

# --- 回调函数 ---
def advance_to_next_image():
    subj_idx = st.session_state.current_subject_index
    num_images_in_subject = len(st.session_state.data[subj_idx]["images"])
    if st.session_state.current_image_index < num_images_in_subject - 1:
        st.session_state.current_image_index += 1
    else:
        next_subject()

def go_to_previous_image():
    if st.session_state.current_image_index > 0:
        st.session_state.current_image_index -= 1
    elif st.session_state.current_subject_index > 0:
        prev_subject_idx = st.session_state.current_subject_index - 1
        num_images = len(st.session_state.data[prev_subject_idx]["images"])
        st.session_state.current_subject_index = prev_subject_idx
        st.session_state.current_image_index = num_images - 1 if num_images > 0 else 0

def next_subject():
    if st.session_state.current_subject_index < len(st.session_state.data) - 1:
        st.session_state.current_subject_index += 1
        st.session_state.current_image_index = 0

def prev_subject():
    if st.session_state.current_subject_index > 0:
        st.session_state.current_subject_index -= 1
        st.session_state.current_image_index = 0
        
def set_label(label_type, value):
    subj_idx, img_idx = st.session_state.current_subject_index, st.session_state.current_image_index
    
    if subj_idx not in st.session_state.labels: st.session_state.labels[subj_idx] = {}
    if img_idx not in st.session_state.labels[subj_idx]: st.session_state.labels[subj_idx][img_idx] = {}
    
    st.session_state.labels[subj_idx][img_idx][label_type] = value
    save_labels_to_csv()
    
    if all(k in st.session_state.labels[subj_idx][img_idx] for k in ["modality", "body_part_start", "body_part_end"]):
        advance_to_next_image()

def set_hu_window(window_name):
    st.session_state.hu_window = window_name

# --- 侧边栏 ---
with st.sidebar:
    st.header("标注进度")
    if st.session_state.file_loaded:
        pass 

    st.divider()
    st.header("显示选项")
    st.button("软组织窗", on_click=set_hu_window, args=('soft_tissue',), use_container_width=True, type="primary" if st.session_state.hu_window == 'soft_tissue' else 'secondary')
    st.button("宽窗", on_click=set_hu_window, args=('wide',), use_container_width=True, type="primary" if st.session_state.hu_window == 'wide' else 'secondary')
    st.button("骨窗", on_click=set_hu_window, args=('bone',), use_container_width=True, type="primary" if st.session_state.hu_window == 'bone' else 'secondary')

    st.divider()
    st.header("历史记录管理")
    st.button("重新加载进度", on_click=load_data_and_progress, use_container_width=True)
    if st.button("清除历史记录", use_container_width=True, type="secondary"):
        st.session_state.confirm_delete = True
    if st.session_state.get('confirm_delete'):
        st.warning("⚠️ 您确定要删除所有标注吗？此操作无法撤销。")
        col1, col2 = st.columns(2)
        col1.button("确认，全部删除", on_click=clean_history, use_container_width=True, type="primary")
        if col2.button("取消", use_container_width=True):
            st.session_state.confirm_delete = False
            st.rerun()

# --- 主页面 ---
if not st.session_state.file_loaded or not st.session_state.data:
    st.error("错误：无法找到或加载 `data.json`。请先运行数据生成脚本。")
else:
    subj_idx = st.session_state.current_subject_index
    subject_record = st.session_state.data[subj_idx]
    
    img_idx = st.session_state.current_image_index
    image_record = subject_record["images"][img_idx]
    
    IMAGES_PER_PAGE = 3
    current_page_num = img_idx // IMAGES_PER_PAGE
    current_row_on_page = img_idx % IMAGES_PER_PAGE
    
    image_path = Path(subject_record["page_png_paths"][current_page_num][st.session_state.hu_window])
    
    st.subheader(f"受试者: {subject_record['pid']} | 图像: {image_record['image_id']} (第 {img_idx + 1} / {len(subject_record['images'])} 张)")
    
    col1, col2 = st.columns([3, 1])
    with col1:
        if image_path.exists():
            image = Image.open(image_path)
            highlighted_image = highlight_image_row(image, current_row_on_page)
            st.image(highlighted_image, use_container_width=True)
        else:
            st.error(f"图像路径不存在: {image_path}。")

    with col2:
        st.subheader("图像导航")
        img_nav_cols = st.columns(2)
        img_nav_cols[0].button("⬅️ 上一张图", on_click=go_to_previous_image, use_container_width=True)
        img_nav_cols[1].button("下一张图 ➡️", on_click=advance_to_next_image, use_container_width=True)
        
        st.subheader("受试者导航")
        subj_nav_cols = st.columns(2)
        subj_nav_cols[0].button("⬅️ 上一个受试者", on_click=prev_subject, use_container_width=True)
        subj_nav_cols[1].button("下一个受试者 ➡️", on_click=next_subject, use_container_width=True)
        
        st.divider()

        st.subheader("标注操作")
        
        current_labels = st.session_state.labels.get(subj_idx, {}).get(img_idx, {}).copy()
        if img_idx > 0 and not current_labels:
            prev_labels = st.session_state.labels.get(subj_idx, {}).get(img_idx - 1, {})
            if "body_part_start" in prev_labels and "body_part_end" in prev_labels:
                current_labels["body_part_start"] = prev_labels["body_part_start"]
                current_labels["body_part_end"] = prev_labels["body_part_end"]
                if subj_idx not in st.session_state.labels: st.session_state.labels[subj_idx] = {}
                st.session_state.labels[subj_idx][img_idx] = current_labels.copy()

        def get_button_type(label_type, value):
            return "primary" if current_labels.get(label_type) == value else "secondary"

        st.write("**模态**")
        mod_cols = st.columns(4)
        modalities = ["CTA", "CTV", "CTN", "CT 其他"]
        for i, mod in enumerate(modalities):
            mod_cols[i].button(mod, on_click=set_label, args=("modality", mod), use_container_width=True, type=get_button_type("modality", mod))

        st.write("**身体部位 (起)**")
        start_cols = st.columns(3)
        body_parts = ["头部", "颈部", "胸部", "腿部", "足部", "其他"]
        for i, part in enumerate(body_parts):
            start_cols[i % 3].button(part, key=f"start_{part}", on_click=set_label, args=("body_part_start", part), use_container_width=True, type=get_button_type("body_part_start", part))

        st.write("**身体部位 (止)**")
        end_cols = st.columns(3)
        for i, part in enumerate(body_parts):
            end_cols[i % 3].button(part, key=f"end_{part}", on_click=set_label, args=("body_part_end", part), use_container_width=True, type=get_button_type("body_part_end", part))
