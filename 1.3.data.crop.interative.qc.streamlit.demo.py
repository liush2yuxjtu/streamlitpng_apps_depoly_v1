# %%
import numpy as np
import nibabel as nib
import os
import json
import random
from pathlib import Path

def create_geometric_nifti(filepath, size=(64, 64, 64), shape='sphere'):
    """Creates and saves a NIfTI file with a randomly positioned geometric shape."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    
    data = np.zeros(size, dtype=np.int16)
    
    # --- MODIFICATION START ---
    # Introduce a random offset to the center
    center = np.array(size) // 2
    radius = size[0] // 4
    
    # Define a maximum offset to keep the shape mostly within the volume
    max_offset = radius // 2
    
    # Generate random offsets for each axis
    offset = np.array([
        random.randint(-max_offset, max_offset),
        random.randint(-max_offset, max_offset),
        random.randint(-max_offset, max_offset)
    ])
    
    # Calculate the new, non-centered position
    off_center = center + offset
    # --- MODIFICATION END ---

    # Create the shape using the new off_center coordinates
    for i in range(size[0]):
        for j in range(size[1]):
            for k in range(size[2]):
                if shape == 'sphere':
                    if (i - off_center[0])**2 + (j - off_center[1])**2 + (k - off_center[2])**2 < radius**2:
                        data[i, j, k] = 1000
                elif shape == 'cube':
                    if abs(i - off_center[0]) < radius and abs(j - off_center[1]) < radius and abs(k - off_center[2]) < radius:
                        data[i, j, k] = 1000
    
    affine = np.eye(4)
    nifti_img = nib.Nifti1Image(data, affine)
    nib.save(nifti_img, filepath)
    print(f"Saved NIfTI file to {filepath} with center at {off_center}")

def generate_fake_data(num_subjects=10):
    """Generates a dataset of fake NIfTI images and a corresponding JSON file."""
    output_dir = Path('./1.3.data.crop.interative.qc.streamlit.demo.output')
    nifti_dir = output_dir / "fake_data" / "nifti"
    
    nifti_dir.mkdir(parents=True, exist_ok=True)
    
    dataset = []
    
    for i in range(num_subjects):
        pid = f"SUBJECT_{i+1:03d}"
        subject_images = []
        num_images_for_subject = random.randint(1, 7)

        for j in range(num_images_for_subject):
            image_id = f"IMG_{i+1:03d}_{j+1:02d}"
            shape_type = 'sphere' if j % 2 == 0 else 'cube'
            nifti_filename = f"{image_id}.nii.gz"
            nifti_filepath = nifti_dir / nifti_filename
            
            create_geometric_nifti(str(nifti_filepath), shape=shape_type)
            
            subject_images.append({
                "image_id": image_id,
                "image_nifti_path": str(nifti_filepath.resolve()),
            })
        
        dataset.append({
            "pid": pid,
            "images": subject_images,
            "page_png_paths": [] # To be filled by preprocessing script
        })
        
    json_path = output_dir / "data.json"
    with open(json_path, 'w') as f:
        json.dump(dataset, f, indent=4)
        
    print(f"\nSuccessfully generated {num_subjects} fake subjects.")
    print(f"Created master JSON file at: {json_path}")

if __name__ == "__main__":
    generate_fake_data()



# %%
import numpy as np
import nibabel as nib
import json
from PIL import Image, ImageDraw
from pathlib import Path
from tqdm import tqdm
import math

def normalize_to_uint8(data):
    """Normalizes a numpy array to the 0-255 range for image display."""
    if data.max() == data.min():
        return np.zeros_like(data, dtype=np.uint8)
    data = (data - data.min()) / (data.max() - data.min()) * 255
    return data.astype(np.uint8)

def get_middle_slices(nifti_path):
    """Extracts the three middle slices from a NIfTI file."""
    img = nib.load(nifti_path)
    data = img.get_fdata()
    mid_x, mid_y, mid_z = np.array(data.shape) // 2
    
    slice_axial = normalize_to_uint8(data[:, :, mid_z])
    slice_coronal = normalize_to_uint8(data[:, mid_y, :])
    slice_sagittal = normalize_to_uint8(data[mid_x, :, :])
    
    img_axial = Image.fromarray(np.rot90(slice_axial)).convert("L")
    img_coronal = Image.fromarray(np.rot90(slice_coronal)).convert("L")
    img_sagittal = Image.fromarray(np.rot90(slice_sagittal)).convert("L")
    
    return [img_axial, img_coronal, img_sagittal]

def preprocess_data():
    """
    Processes NIfTI files into composite, paginated PNGs for each subject.
    Each page contains up to 3 images in a 3x3 grid.
    """
    output_dir = Path('./1.3.data.crop.interative.qc.streamlit.demo.output')
    json_path = output_dir / "data.json"
    png_dir = output_dir / "fake_data" / "pngs"
    png_dir.mkdir(parents=True, exist_ok=True)
    
    if not json_path.exists():
        print(f"Error: {json_path} not found. Run the data generation script first.")
        return
        
    with open(json_path, 'r') as f:
        data = json.load(f)
        
    print(f"Found {len(data)} subjects to preprocess.")
    
    IMAGES_PER_PAGE = 3 # Changed from 5 to 3
    
    for subject in tqdm(data, desc="Preprocessing Subjects"):
        subject['page_png_paths'] = []
        images_in_subject = subject['images']
        num_pages = math.ceil(len(images_in_subject) / IMAGES_PER_PAGE)
        
        for page_num in range(num_pages):
            start_idx = page_num * IMAGES_PER_PAGE
            end_idx = start_idx + IMAGES_PER_PAGE
            page_images_info = images_in_subject[start_idx:end_idx]
            
            # Create a large canvas for the page
            page_width = 64 * 3 
            page_height = 64 * len(page_images_info)
            page_canvas = Image.new('L', (page_width, page_height))
            
            y_offset = 0
            for image_info in page_images_info:
                try:
                    slices = get_middle_slices(image_info['image_nifti_path'])
                    x_offset = 0
                    for slice_img in slices:
                        # Resize slice to a standard 64x64
                        slice_img = slice_img.resize((64, 64))
                        page_canvas.paste(slice_img, (x_offset, y_offset))
                        x_offset += slice_img.width
                    y_offset += 64
                except Exception as e:
                    print(f"Skipping {image_info['image_id']} due to error: {e}")

            # Save the composite page image
            page_filename = f"{subject['pid']}_page_{page_num + 1}.png"
            page_filepath = png_dir / page_filename
            page_canvas.save(page_filepath)
            subject['page_png_paths'].append(str(page_filepath.resolve()))

    with open(json_path, 'w') as f:
        json.dump(data, f, indent=4)
        
    print("\nPreprocessing complete!")
    print(f"Updated JSON file saved to: {json_path}")
    print(f"Composite PNG files saved in: {png_dir}")

if __name__ == "__main__":
    preprocess_data()



# %% [markdown]
# 当然，没有问题。为了方便您复制，我将文档内容直接粘贴在下面。
# 
# -----
# 
# # 医学专家数据准备指南 (中文版) - 多中心/多目录版
# 
# 本文档旨在指导您如何准备和组织您的 NIfTI 图像数据，以便我们的标注软件能够正确读取和处理。核心任务是创建一个名为 `metadata.csv` 的清单文件，该文件详细记录了每个受试者及其对应的影像文件。
# 
# ### **核心思路**
# 
# 我们理解，真实的医学影像数据通常很复杂，可能分散存储在**不同的服务器或挂载目录**中 (例如 `/mnt/center_A/`, `/mnt/archive_B/` 等)。
# 
# **好消息是：您完全不需要移动或复制任何 NIfTI 文件。**
# 
# 关键步骤是创建一个 `metadata.csv` 文件，它就像一个\*\*“主索引”或“地图”**，精确地告诉程序去哪里找到每一个影像文件。为此，我们将在 CSV 文件中使用文件的**完整绝对路径\*\*。
# 
# ### **第一步：创建 `metadata.csv` 清单文件**
# 
# 您可以使用 Python 的 Pandas 库来轻松创建这个文件。`metadata.csv` 至少需要包含以下两列：
# 
# 1.  `subject_id`: 受试者或患者的唯一标识符。
# 2.  `nifti_filepath`: 与该受试者关联的 NIfTI 文件的**完整绝对路径**。
# 
# **处理多中心数据的建议：**
# 为了更好地管理来自不同来源的数据，强烈建议您增加第三列：
# 3\.  `center_id`: 医疗中心的唯一标识符 (例如: "CenterA", "HospitalB")。
# 
# #### **CSV 文件示例**
# 
# 您的 `metadata.csv` 文件内容应该看起来像这样，请注意 `nifti_filepath` 列中的内容是完整的路径：
# 
# ```csv
# subject_id,nifti_filepath,center_id
# PATIENT-001,/mnt/data_center_A/scans/p001_scan1.nii.gz,CenterA
# PATIENT-001,/mnt/data_center_A/scans/p001_scan2.nii.gz,CenterA
# PATIENT-002,/mnt/archive_B/study_123/patient002/ct_scan.nii.gz,CenterB
# PATIENT-003,/mnt/data_center_A/scans/p003_ct.nii.gz,CenterA
# PATIENT-003,/mnt/other_drive/hospital_C/data/p003_cta.nii.gz,CenterC
# ```
# 
# **提示**：一个受试者可以对应多个影像文件。您只需为每个文件创建新的一行，并重复填写相同的 `subject_id` 即可。
# 
# ### **第二步：验证您的 `metadata.csv` 文件**
# 
# 在将数据投入使用前，进行验证是至关重要的一步。这可以确保文件格式正确，且所有影像文件的绝对路径都真实有效。
# 
# 您可以将以下 Python 代码保存为一个脚本（例如 `validate_csv.py`），并与您的 `metadata.csv` 文件放在同一个目录下，然后运行它来进行检查。
# 
# #### **验证脚本 (`validate_csv.py`)**
# 
# ```python
# import pandas as pd
# from pathlib import Path
# 
# def validate_metadata_csv():
#     """
#     该脚本用于验证 metadata.csv 文件的格式和内容的有效性，
#     特别是检查文件路径是否真实存在。
#     """
#     # --- 配置 ---
#     # CSV 文件的路径
#     csv_path = Path("metadata.csv")
#     
#     print("--- 开始验证 metadata.csv 文件 ---")
# 
#     # 1. 检查 CSV 文件是否存在
#     if not csv_path.exists():
#         print(f"[错误] 文件未找到: {csv_path}")
#         return
#     print(f"[成功] 找到文件: {csv_path}")
# 
#     try:
#         df = pd.read_csv(csv_path)
#     except Exception as e:
#         print(f"[错误] 读取 CSV 文件时出错: {e}")
#         return
# 
#     # 2. 检查是否包含必需的列
#     required_columns = ["subject_id", "nifti_filepath"]
#     missing_columns = [col for col in required_columns if col not in df.columns]
#     if missing_columns:
#         print(f"[错误] CSV 文件缺少以下必需列: {', '.join(missing_columns)}")
#         return
#     print("[成功] 必需列 ('subject_id', 'nifti_filepath') 均存在。")
# 
#     # 3. 检查必需列中是否存在空值 (NaN)
#     if df[required_columns].isnull().values.any():
#         print("[错误] 'subject_id' 或 'nifti_filepath' 列中存在空值，请检查您的数据。")
#         # 打印出有空值的行以方便调试
#         print("存在空值的行:")
#         print(df[df[required_columns].isnull().any(axis=1)])
#         return
#     print("[成功] 必需列中没有空值。")
# 
#     # 4. 检查每一个 nifti_filepath 是否真实存在
#     all_files_found = True
#     print("正在检查文件路径的有效性...")
#     for filepath_str in df['nifti_filepath']:
#         file_path = Path(filepath_str)
#         if not file_path.is_file():
#             print(f"[错误] 未找到文件，或该路径不是一个文件: {filepath_str}")
#             all_files_found = False
#     
#     if all_files_found:
#         print("[成功] CSV 中列出的所有 NIfTI 文件路径均有效且文件存在。")
# 
#     print("\n--- 验证完成 ---")
#     if all_files_found and not df[required_columns].isnull().values.any() and not missing_columns:
#         print("您的 metadata.csv 文件看起来非常棒，可以进行下一步操作了！")
#     else:
#         print("验证过程中发现了一些问题，请根据上面的错误提示进行修改。")
# 
# 
# if __name__ == "__main__":
#     validate_metadata_csv()
# ```
# 
# ### **如何运行验证脚本**
# 
# 1.  将您的 `metadata.csv` 文件和上面提供的 `validate_csv.py` 脚本放在同一个文件夹中。
# 2.  打开终端（或命令行工具）。
# 3.  导航到该文件夹目录。
# 4.  运行命令: `python validate_csv.py`
# 
# 脚本将会逐项检查并告诉您 `metadata.csv` 文件是否存在问题。根据提示修复问题后，您的数据就准备好了。

# %%
import glob
import pandas as pd
from pathlib import Path

# --- CONFIGURATION ---
# IMPORTANT: Change this path to match the location of your real NIfTI files.
# The '*' acts as a wildcard to find all files ending in .nii or .nii.gz.
SEARCH_PATH = '/mnt/gptdata/gongping/data/yhd/fc_san/data10/CTA/CTA20250326002/batch3/image_int16/*.nii*'

# The intermediate CSV file will be saved here.
OUTPUT_CSV_PATH = "temp/metadata.csv"
# ---

def find_files_and_create_csv():
    """
    Searches a directory for NIfTI files, extracts a subject ID from the filename,
    and saves the results to a structured CSV file.
    """
    print(f"Searching for NIfTI files in: {SEARCH_PATH}")
    # Use glob to find all files matching the pattern.
    files = sorted(glob.glob(SEARCH_PATH))

    if not files:
        print(f"--- WARNING: No NIfTI files found at the specified path. ---")
        print("Please check that the SEARCH_PATH is correct.")
        return

    print(f"Found {len(files)} NIfTI files. Processing...")
    
    file_records = []
    for file_path in files[:50]:
        # --- FILENAME LOGIC ---
        # This logic assumes the subject ID is the first part of the filename
        # before the first underscore '_'.
        # Example: 'SUBJECT123_T1.nii.gz' -> 'SUBJECT123'
        # If your naming convention is different, you must modify this line.
        try:
            subject_id = Path(file_path).name.split('_')[0]
        except IndexError:
            print(f"  - Warning: Could not extract subject_id from '{Path(file_path).name}'. Skipping file.")
            continue
        
        file_records.append({
            'subject_id': subject_id,
            'nifti_filepath': file_path  # Store the full, absolute path
        })

    if not file_records:
        print("--- ERROR: Could not process any files successfully. ---")
        return

    # Create a Pandas DataFrame from the collected records.
    files_df = pd.DataFrame(file_records)

    # Ensure the output directory exists.
    Path(OUTPUT_CSV_PATH).parent.mkdir(parents=True, exist_ok=True)
    
    # Save the DataFrame to a CSV file.
    files_df.to_csv(OUTPUT_CSV_PATH, index=False)
    
    print(f"\nSuccessfully created metadata manifest at: {OUTPUT_CSV_PATH}")
    print(f"Processed {len(files_df)} files for {files_df['subject_id'].nunique()} unique subjects.")

if __name__ == "__main__":
    find_files_and_create_csv()


# %%
import pandas as pd
import json
from pathlib import Path

# --- CONFIGURATION ---
# This script reads the CSV file generated by the first script.
INPUT_CSV_PATH = "temp/metadata.csv"

# This is the final output folder for all generated data.
OUTPUT_FOLDER = Path("./1.3.data.crop.interative.qc.streamlit.demo.output")
# The final JSON file that the preprocessing and Streamlit scripts will use.
OUTPUT_JSON_PATH = OUTPUT_FOLDER / "data.json"
# ---

def convert_csv_to_grouped_json():
    """
    Reads the metadata.csv file, groups images by subject_id, and generates
    the final data.json file required by the application toolchain.
    """
    input_path = Path(INPUT_CSV_PATH)
    if not input_path.exists():
        print(f"--- ERROR: Input file not found at '{INPUT_CSV_PATH}'. ---")
        print("Please run '1_create_metadata_csv.py' first.")
        return

    print(f"Reading manifest file: {INPUT_CSV_PATH}")
    df = pd.read_csv(input_path)

    dataset = []
    # Group the DataFrame by 'subject_id' to process each subject's files together.
    for subject_pid, group in df.groupby('subject_id'):
        subject_images = []
        for index, row in group.iterrows():
            nifti_filepath = row['nifti_filepath']
            
            # Create a clean image_id from the filename (e.g., 'SUBJECT123_T1').
            image_id = Path(nifti_filepath).stem.replace(".nii", "")
            
            subject_images.append({
                "image_id": image_id,
                "image_nifti_path": nifti_filepath,
            })
        
        # Add the complete subject record to our final dataset.
        if subject_images:
            dataset.append({
                "pid": str(subject_pid),
                "images": subject_images,
                # This list is intentionally left empty; it will be populated
                # by the preprocessing script (Script 3).
                "page_png_paths": []
            })
    
    # Ensure the main output directory exists.
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    
    # Write the structured data to the final JSON file.
    with open(OUTPUT_JSON_PATH, 'w') as f:
        json.dump(dataset, f, indent=4)
        
    print(f"\nSuccessfully generated final data file at: {OUTPUT_JSON_PATH}")
    print(f"Formatted data for {len(dataset)} subjects.")

if __name__ == "__main__":
    convert_csv_to_grouped_json()


# %%
import numpy as np
import nibabel as nib
import json
from PIL import Image
from pathlib import Path
from tqdm import tqdm
import math
import multiprocessing

# --- CONFIGURATION ---
HU_WINDOWS = {
    "soft_tissue": (-100, 1000),
    "wide": (-1000, 1000),
    "bone": (100, 400)
}
IMAGES_PER_PAGE = 3
TARGET_SIZE = 512
OUTPUT_DIR = Path('./1.3.data.crop.interative.qc.streamlit.demo.output')
PNG_DIR = OUTPUT_DIR / "fake_data" / "pngs"

# --- HELPER FUNCTIONS ---
def apply_hu_window_and_normalize(data, window_min, window_max):
    """Applies a HU window and normalizes data to 0-255."""
    data_clipped = np.clip(data, window_min, window_max)
    if data_clipped.max() == data_clipped.min():
        return np.zeros_like(data_clipped, dtype=np.uint8)
    normalized_data = (data_clipped - data_clipped.min()) / (data_clipped.max() - data_clipped.min()) * 255
    return normalized_data.astype(np.uint8)

def get_middle_slices(nifti_path):
    """Extracts middle slices from a NIfTI file for each HU window."""
    try:
        img = nib.load(nifti_path)
        data = img.get_fdata()
        mid_x, mid_y, mid_z = np.array(data.shape) // 2
        
        windowed_slices = {}
        for window_name, (w_min, w_max) in HU_WINDOWS.items():
            slice_axial = apply_hu_window_and_normalize(data[:, :, mid_z], w_min, w_max)
            slice_coronal = apply_hu_window_and_normalize(data[:, mid_y, :], w_min, w_max)
            slice_sagittal = apply_hu_window_and_normalize(data[mid_x, :, :], w_min, w_max)
            
            img_axial = Image.fromarray(np.rot90(slice_axial)).convert("L")
            img_coronal = Image.fromarray(np.rot90(slice_coronal)).convert("L")
            img_sagittal = Image.fromarray(np.rot90(slice_sagittal)).convert("L")
            
            windowed_slices[window_name] = [img_axial, img_coronal, img_sagittal]
            
        return windowed_slices
    except Exception as e:
        print(f"Warning: Could not process file {nifti_path}. Error: {e}")
        return None

# --- NEW: Worker function for multiprocessing ---
def process_subject(subject):
    """
    This function processes a single subject. It's designed to be called by a
    multiprocessing pool.
    """
    subject['page_png_paths'] = []
    images_in_subject = subject['images']
    num_pages = math.ceil(len(images_in_subject) / IMAGES_PER_PAGE)
    
    for page_num in range(num_pages):
        start_idx = page_num * IMAGES_PER_PAGE
        end_idx = start_idx + IMAGES_PER_PAGE
        page_images_info = images_in_subject[start_idx:end_idx]
        
        page_paths_for_windows = {}

        for window_name in HU_WINDOWS.keys():
            page_width = TARGET_SIZE * 3 
            page_height = TARGET_SIZE * len(page_images_info)
            page_canvas = Image.new('L', (page_width, page_height))
            
            y_offset = 0
            for image_info in page_images_info:
                all_window_slices = get_middle_slices(image_info['image_nifti_path'])
                if all_window_slices is None: continue # Skip if file failed to load
                
                slices = all_window_slices[window_name]
                
                x_offset = 0
                for slice_img in slices:
                    slice_img = slice_img.resize((TARGET_SIZE, TARGET_SIZE), Image.Resampling.LANCZOS)
                    page_canvas.paste(slice_img, (x_offset, y_offset))
                    x_offset += slice_img.width
                y_offset += TARGET_SIZE

            page_filename = f"{subject['pid']}_page_{page_num + 1}_{window_name}.png"
            page_filepath = PNG_DIR / page_filename
            page_canvas.save(page_filepath)
            page_paths_for_windows[window_name] = str(page_filepath.resolve())
        
        subject['page_png_paths'].append(page_paths_for_windows)

    return subject

# --- Main Preprocessing Function ---
def preprocess_data_multiprocess():
    """
    Processes NIfTI files into paginated PNGs using multiple processes.
    """
    json_path = OUTPUT_DIR / "data.json"
    PNG_DIR.mkdir(parents=True, exist_ok=True)
    
    if not json_path.exists():
        print(f"Error: {json_path} not found. Run the data generation/conversion script first.")
        return
        
    with open(json_path, 'r') as f:
        data = json.load(f)
        
    print(f"Found {len(data)} subjects to preprocess using multiprocessing.")
    
    # --- NEW: Multiprocessing Pool ---
    # Use one less than the total number of CPUs to leave resources for the system
    num_processes = 8 # max(1, multiprocessing.cpu_count() - 1)
    print(f"Starting preprocessing with {num_processes} processes...")

    with multiprocessing.Pool(processes=num_processes) as pool:
        # Use pool.imap to get an iterator that we can track with tqdm
        processed_data = list(tqdm(pool.imap(process_subject, data), total=len(data), desc="Processing Subjects"))

    # Save the updated data with PNG paths back to the JSON file
    with open(json_path, 'w') as f:
        json.dump(processed_data, f, indent=4)
        
    print("\nPreprocessing complete!")
    print(f"Updated JSON file saved to: {json_path}")
    print(f"Composite PNG files saved in: {PNG_DIR}")

if __name__ == "__main__":
    # Ensure the script runs correctly when executed from the command line
    preprocess_data_multiprocess()




