import streamlit as st
from PIL import Image, ImageDraw
import json
import pandas as pd
from pathlib import Path
import os

# --- PAGE CONFIGURATION ---
st.set_page_config(layout="wide")
st.title("🖼️ Medical Image Labeling Tool")

# --- FILE PATHS ---
OUTPUT_DIR = Path("./1.3.data.crop.interative.qc.streamlit.demo.output")
DATA_JSON_PATH = OUTPUT_DIR / "data.json"
LABELS_CSV_PATH = OUTPUT_DIR / "labels.csv"

# --- HELPER FUNCTIONS ---
def highlight_image_row(image, active_row_index):
    """Draws a highlight box on the active row of the composite image."""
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
    """Saves the current state of labels to a CSV file."""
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

# --- STATE MANAGEMENT & AUTO-LOADING ---
def load_data_and_progress():
    st.session_state.data = []
    st.session_state.labels = {}
    st.session_state.current_subject_index = 0
    st.session_state.current_image_index = 0
    st.session_state.file_loaded = False
    st.session_state.confirm_delete = False
    st.session_state.hu_window = 'soft_tissue' # Default HU window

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
    st.success("Labeling history has been cleared.")

if 'file_loaded' not in st.session_state:
    load_data_and_progress()

# --- CALLBACK FUNCTIONS ---
def advance_to_next_image():
    """Logic to move to the next available image or subject."""
    subj_idx = st.session_state.current_subject_index
    num_images_in_subject = len(st.session_state.data[subj_idx]["images"])
    if st.session_state.current_image_index < num_images_in_subject - 1:
        st.session_state.current_image_index += 1
    else:
        next_subject()

def go_to_previous_image():
    if st.session_state.current_image_index > 0:
        st.session_state.current_image_index -= 1
    else: # If at the first image of a subject, go to the previous subject's last image
        if st.session_state.current_subject_index > 0:
            prev_subject_idx = st.session_state.current_subject_index - 1
            num_images = len(st.session_state.data[prev_subject_idx]["images"])
            st.session_state.current_subject_index = prev_subject_idx
            st.session_state.current_image_index = num_images -1 if num_images > 0 else 0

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
    
    # NEW: Check if all labels are now present and auto-advance
    if all(k in st.session_state.labels[subj_idx][img_idx] for k in ["modality", "body_part_start", "body_part_end"]):
        advance_to_next_image()

def set_hu_window(window_name):
    st.session_state.hu_window = window_name

# --- SIDEBAR ---
with st.sidebar:
    st.header("Progress")
    if st.session_state.file_loaded:
        # ... (progress bar code remains the same)
        pass # Placeholder for brevity

    st.divider()
    # --- NEW: HU Window Selection ---
    st.header("Display Options")
    st.button("Soft Tissue", on_click=set_hu_window, args=('soft_tissue',), use_container_width=True, type="primary" if st.session_state.hu_window == 'soft_tissue' else 'secondary')
    st.button("Wide Window", on_click=set_hu_window, args=('wide',), use_container_width=True, type="primary" if st.session_state.hu_window == 'wide' else 'secondary')
    st.button("Bone", on_click=set_hu_window, args=('bone',), use_container_width=True, type="primary" if st.session_state.hu_window == 'bone' else 'secondary')

    st.divider()
    st.header("History Management")
    st.button("Reload Progress", on_click=load_data_and_progress, use_container_width=True)
    if st.button("Clean History", use_container_width=True, type="secondary"):
        st.session_state.confirm_delete = True
    if st.session_state.get('confirm_delete'):
        # ... (confirmation logic remains the same)
        pass # Placeholder for brevity


# --- MAIN PAGE ---
if not st.session_state.file_loaded or not st.session_state.data:
    st.error("Error: Could not find or load `data.json`. Please run the data generation scripts.")
else:
    subj_idx = st.session_state.current_subject_index
    subject_record = st.session_state.data[subj_idx]
    
    img_idx = st.session_state.current_image_index
    image_record = subject_record["images"][img_idx]
    
    IMAGES_PER_PAGE = 3
    current_page_num = img_idx // IMAGES_PER_PAGE
    current_row_on_page = img_idx % IMAGES_PER_PAGE
    
    # NEW: Select image path based on chosen HU window
    image_path = Path(subject_record["page_png_paths"][current_page_num][st.session_state.hu_window])
    
    st.subheader(f"Subject: {subject_record['pid']} | Image: {image_record['image_id']} ({img_idx + 1} of {len(subject_record['images'])})")
    
    col1, col2 = st.columns([3, 1])
    with col1:
        if image_path.exists():
            image = Image.open(image_path)
            highlighted_image = highlight_image_row(image, current_row_on_page)
            st.image(highlighted_image, use_container_width=True)
        else:
            st.error(f"Image not found at path: {image_path}.")

    with col2:
        st.subheader("Navigation")
        # --- NEW: Last Image / Next Image buttons ---
        img_nav_cols = st.columns(2)
        img_nav_cols[0].button("⬅️ Last Image", on_click=go_to_previous_image, use_container_width=True)
        img_nav_cols[1].button("Next Image ➡️", on_click=advance_to_next_image, use_container_width=True)

        subj_nav_cols = st.columns(2)
        subj_nav_cols[0].button("⬅️ Last Subject", on_click=prev_subject, use_container_width=True)
        subj_nav_cols[1].button("Next Subject ➡️", on_click=next_subject, use_container_width=True)
        
        st.divider()

        st.subheader("Labeling Controls")
        
        # --- NEW: Logic for default body part labels ---
        current_labels = st.session_state.labels.get(subj_idx, {}).get(img_idx, {}).copy()
        if img_idx > 0 and not current_labels: # Only apply default if current image is unlabeled
            prev_labels = st.session_state.labels.get(subj_idx, {}).get(img_idx - 1, {})
            if "body_part_start" in prev_labels and "body_part_end" in prev_labels:
                # Pre-fill labels for the current image
                current_labels["body_part_start"] = prev_labels["body_part_start"]
                current_labels["body_part_end"] = prev_labels["body_part_end"]
                # Officially set them in the state so they get saved and trigger auto-advance
                if subj_idx not in st.session_state.labels: st.session_state.labels[subj_idx] = {}
                st.session_state.labels[subj_idx][img_idx] = current_labels.copy()

        def get_button_type(label_type, value):
            return "primary" if current_labels.get(label_type) == value else "secondary"

        st.write("**Modality**")
        mod_cols = st.columns(4)
        modalities = ["CTA", "CTV", "CTN", "CT other"]
        for i, mod in enumerate(modalities):
            mod_cols[i].button(mod, on_click=set_label, args=("modality", mod), use_container_width=True, type=get_button_type("modality", mod))

        st.write("**Body Part Start**")
        start_cols = st.columns(6)
        body_parts = ["head", "neck", "chest", "legs", "foot", "others"]
        for i, part in enumerate(body_parts):
            start_cols[i].button(part, key=f"start_{part}", on_click=set_label, args=("body_part_start", part), use_container_width=True, type=get_button_type("body_part_start", part))

        st.write("**Body Part End**")
        end_cols = st.columns(6)
        for i, part in enumerate(body_parts):
            end_cols[i].button(part, key=f"end_{part}", on_click=set_label, args=("body_part_end", part), use_container_width=True, type=get_button_type("body_part_end", part))

