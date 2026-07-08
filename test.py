# import torch

# device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# print(device)

# import pyarrow as pa
# import pyarrow.dataset as ds

# # 1. Load the Arrow file (IPC / Feather format) as a dataset
# dataset = ds.dataset(r"C:\Users\tejad\Downloads\ind_pass.arrow", format="arrow")

# # 2. Convert it into a table to prepare for writing
# table = dataset.to_table()

# # 3. Save the table into a specific folder
# # You can choose "parquet" or "arrow" as the format
# ds.write_dataset(
#     table, 
#     base_dir="path/to/output_folder", 
#     format="parquet"
# )


import os
from datasets import Dataset, load_dataset

# Load dataset
# dataset = load_from_disk(r"C:\Users\tejad\Downloads\ind_pass.arrow")
# dataset =  Dataset.from_file(r"C:\Users\tejad\Downloads\train-00000-of-00001.parquet")

dataset = load_dataset("parquet", data_files={"train": r"C:\Users\tejad\Downloads\train-00000-of-00001.parquet"})


# Create output folder
output_folder = "kaggel"
os.makedirs(output_folder, exist_ok=True)

# Save images
for idx, item in enumerate(dataset['train']):  # Adjust split name if needed
    # Hugging Face usually stores images as PIL objects directly under 'image' column
    img = item["image"] 
    img.save(os.path.join(output_folder, f"image_{idx}.png"))

print("done -> ")