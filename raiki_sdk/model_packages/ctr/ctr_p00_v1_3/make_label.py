
from pathlib import Path
import pandas as pd
import pprint

# =========================================================
# 1. CẤU HÌNH ĐƯỜNG DẪN
# =========================================================

FOLDER_ROOT = Path(
    r"\\192.168.10.19\DataHandle\PERSONAL_DATA\4\CLASSIFY\CARTIER\P00_ctr_107"
)

# Đường dẫn file Excel có sheet tên label_ctr.
# Sửa tên file nếu file thực tế khác tên này.
LABEL_FILE = Path(
    r"\\192.168.10.19\DataHandle\PERSONAL_DATA\QPhuoc\label_ctr.xlsx"
)

SHEET_NAME = "label_ctr"

# File labels.py được tạo cùng cấp với script đang chạy
OUTPUT_FILE = Path(__file__).resolve().parent / "labels.py"


# =========================================================
# 2. LẤY DANH SÁCH FOLDER
# =========================================================

if not FOLDER_ROOT.is_dir():
    raise FileNotFoundError(f"Không tìm thấy thư mục: {FOLDER_ROOT}")

folder_list = sorted(
    [p.name for p in FOLDER_ROOT.iterdir() if p.is_dir()],
    key=str.lower
)

print("\n" + "=" * 70)
print("DANH SÁCH FOLDER CARTIER")
print("=" * 70)

pprint.pprint(folder_list, width=120, sort_dicts=False)
print(f"\nTổng số folder: {len(folder_list)}")



# =========================================================
# 3. ĐỌC LABEL TỪ FILE EXCEL
# =========================================================

df = pd.read_excel(
    LABEL_FILE,
    sheet_name=SHEET_NAME,
    header=None,
    dtype=object
)

label_list = []

for row in df.itertuples(index=False, name=None):
    for value in row:
        if pd.isna(value):
            continue

        value = str(value).strip()

        if not value:
            continue

        if value.casefold() == "model":
            continue

        # Cho phép label trùng nhau
        label_list.append(value)

print("\nDANH SÁCH LABEL:")
pprint.pprint(label_list, width=120, sort_dicts=False)
print(f"Tổng số label: {len(label_list)}")



import pprint

# =========================================================
# 4. KIỂM TRA 100% TRƯỚC KHI TẠO FILE
# =========================================================

print(f"Số folder: {len(folder_list)}")
print(f"Số label : {len(label_list)}")

# Điều kiện 1: số lượng phải bằng nhau
if len(folder_list) != len(label_list):
    raise ValueError(
        "KHÔNG TẠO FILE: Số lượng folder và label không bằng nhau.\n"
        f"Folder: {len(folder_list)}\n"
        f"Label : {len(label_list)}"
    )

# Điều kiện 2: tên folder không được trùng
if len(folder_list) != len(set(folder_list)):
    raise ValueError(
        "KHÔNG TẠO FILE: Danh sách folder có tên trùng nhau."
    )

# Điều kiện 3: không được có folder hoặc label rỗng
if any(not str(x).strip() for x in folder_list):
    raise ValueError("KHÔNG TẠO FILE: Có tên folder rỗng.")

if any(not str(x).strip() for x in label_list):
    raise ValueError("KHÔNG TẠO FILE: Có label rỗng.")

# =========================================================
# 5. TẠO MAPPING
# =========================================================

cartier_mapping = dict(zip(folder_list, label_list))

# Xác nhận số mapping bằng số folder
if len(cartier_mapping) != len(folder_list):
    raise ValueError(
        "KHÔNG TẠO FILE: Mapping không khớp 100% với danh sách folder."
    )

# =========================================================
# 6. GHI FILE - GIỮ NGUYÊN UNICODE
# =========================================================

content = (
    "# -*- coding: utf-8 -*-\n"
    "# Auto-generated CARTIER label mapping\n\n"
    "CARTIER_CODE_NAME_MAP = "
    + pprint.pformat(
        cartier_mapping,
        width=100,
        sort_dicts=False,
        compact=False
    )
    + "\n"
)

# Nếu file đã tồn tại, chỉ ghi đè sau khi tất cả kiểm tra thành công
OUTPUT_FILE.write_text(content, encoding="utf-8")

print("\nĐÃ KIỂM TRA VÀ TẠO FILE THÀNH CÔNG")
print(f"File: {OUTPUT_FILE}")
print(f"Tổng mapping: {len(cartier_mapping)}")
print("\nVí dụ kiểm tra Unicode:")

for code, name in cartier_mapping.items():
    if "型番不明" in name:
        print(repr(name), "=>", name)