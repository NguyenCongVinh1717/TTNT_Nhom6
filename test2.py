import pandas as pd
import numpy as np
import tkinter as tk
from tkinter import messagebox
from sklearn.model_selection import train_test_split, KFold, GridSearchCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# TẮT scientific notation
# np.set_printoptions(suppress=True)

# ================================================
# 1. LOAD + CLEAN + FEATURE ENGINEERING
# ================================================
csv_path = "house_data.csv"
df = pd.read_csv(csv_path)

# tìm cột price
price_col = None
for c in df.columns:
    if c.lower() == "price":
        price_col = c
        break
if price_col is None:
    for c in df.columns:
        if "price" in c.lower():
            price_col = c
            break
if price_col is None:
    raise SystemExit("Không tìm thấy cột giá.")

# chọn features mạnh
preferred = [
    "sqft_living", "bedrooms", "bathrooms", "floors",
    "grade", "condition", "yr_built",
    "lat", "long",
]

features = [c for c in preferred if c in df.columns]
df = df[features + [price_col]].copy()

df = df[df[price_col] > 0]

# Outlier IQR
for col in features:
    if pd.api.types.is_numeric_dtype(df[col]):
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        low = Q1 - 1.5 * IQR
        high = Q3 + 1.5 * IQR
        df = df[(df[col] >= low) & (df[col] <= high)]
# Fill NA
for col in features:
    if pd.api.types.is_numeric_dtype(df[col]):
        df[col] = df[col].fillna(df[col].median())
    else:
        df[col] = pd.Categorical(df[col]).codes
# Tách X, y
X = df[features].values
y = df[price_col].values

# Train/Test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# SCALE
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# ================================================
# 2. GRIDSEARCH + KFOLD
# ================================================
kf = KFold(n_splits=5, shuffle=True, random_state=42)

param_grid = {
    "n_neighbors": list(range(1, 51, 2)),
    "weights": ["uniform", "distance"],
    "p": [1, 2]
}
grid = GridSearchCV(
    KNeighborsRegressor(),
    param_grid,
    cv=kf,
    scoring="r2",
    n_jobs=-1
)
print("Đang chạy GridSearch...")
grid.fit(X_train_s, y_train)
print("\n===== GRIDSEARCH RESULT =====")
print("Best params:", grid.best_params_)
print("Best CV R2:", grid.best_score_)
best_model = grid.best_estimator_

# ================================================
# 3. EVALUATE TEST
# ================================================
y_pred = best_model.predict(X_test_s)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n===== TEST METRICS =====")
print(f"MAE  = {mae:,.0f} USD")
print(f"RMSE = {rmse:,.0f} USD")
print(f"R2   = {r2:.4f}")

# ================================================
# 4. PRINT K NEIGHBORS
# ================================================
# def print_neighbors(input_scaled):
#     dists = np.linalg.norm(X_train_s - input_scaled, axis=1)

#     k = best_model.n_neighbors
#     idx = np.argsort(dists)[:k]

#     print(f"\n===== {k} HÀNG XÓM GẦN NHẤT =====")
#     for i, ix in enumerate(idx):
#         row_dict = {features[j]: X_train[ix][j] for j in range(len(features))}
#         print(
#             f"#{i+1}: Giá = {y_train[ix]:,.0f} USD | dist={dists[ix]:.5f}\n"
#             f"     data = {row_dict}"
#         )

# ================================================
# 5. GUI
# ================================================
root = tk.Tk()
root.title("Dự báo giá nhà KNN")
root.configure(bg="#eef2f3")

ten_tv = {
    "sqft_living": "Diện tích sử dụng",
    "bedrooms": "Số phòng ngủ",
    "bathrooms": "Số phòng tắm",
    "floors": "Số tầng",
    "grade": "Chất lượng xây dựng (1-13)",
    "condition": "Tình trạng (1-5)",
    "yr_built": "Năm xây dựng",
    "lat": "Vĩ độ",
    "long": "Kinh độ"
}

entries = {}
frame = tk.Frame(root, bg="#eef2f3", padx=12, pady=12)
frame.pack(fill="both", expand=True)

row = 0
for f in features:
    tk.Label(frame, text=ten_tv[f] + ":", bg="#eef2f3", font=("Arial", 11)).grid(row=row, column=0, sticky="w")

    e = tk.Entry(frame, font=("Arial", 11), width=22)
    e.grid(row=row, column=1)
    e.insert(0, str(df[f].median()))
    entries[f] = e
    row += 1

result_var = tk.StringVar(value="Kết quả: -")
tk.Label(frame, textvariable=result_var, bg="#eef2f3",
         font=("Arial", 14, "bold"), fg="#0a4d8c").grid(row=row+1, column=0, columnspan=2, pady=10)

def parse_num(s):
    return float(s.replace(",", "").strip())

def predict():
    try:
        vals = []
        for f in features:
            raw = entries[f].get().strip()

            # không cho để trống
            if raw == "":
                messagebox.showerror("Lỗi", f"Trường '{ten_tv[f]}' không được để trống.")
                return

            # phải là số
            try:
                v = float(raw.replace(",", ""))
            except:
                messagebox.showerror("Lỗi", f"Trường '{ten_tv[f]}' phải là số.")
                return
            
            if f in ["sqft_living", "bedrooms", "bathrooms", "floors",
                     "grade", "condition", "yr_built"]:
                if v < 0:
                    messagebox.showerror("Lỗi", f"Trường '{ten_tv[f]}' không được < 0.")
                    return

            if f == "sqft_living":
                if not (100 <= v <= 20000):
                    messagebox.showerror("Lỗi", "Diện tích sử dụng phải trong khoảng 100 – 20.000 sqft.")
                    return

            elif f == "bedrooms":
                if not (0 <= v <= 15):
                    messagebox.showerror("Lỗi", "Số phòng ngủ phải trong khoảng 0 – 15.")
                    return

            elif f == "bathrooms":
                if not (0 <= v <= 10):
                    messagebox.showerror("Lỗi", "Số phòng tắm phải trong khoảng 0 – 10.")
                    return

            elif f == "floors":
                if not (1 <= v <= 5):
                    messagebox.showerror("Lỗi", "Số tầng phải trong khoảng 1 – 5.")
                    return

            elif f == "grade":
                if not (1 <= v <= 13):
                    messagebox.showerror("Lỗi", "Grade phải từ 1 đến 13.")
                    return
            elif f == "condition":
                if not (1 <= v <= 5):
                    messagebox.showerror("Lỗi", "Condition phải từ 1 đến 5.")
                    return
            elif f == "yr_built":
                if not (1800 <= v <= 2025):
                    messagebox.showerror("Lỗi", "Năm xây dựng phải trong khoảng 1800 – 2025.")
                    return
            elif f == "lat":
                if not (45 <= v <= 49):
                    messagebox.showerror("Lỗi", "Vĩ độ Seattle nằm khoảng 47.x — nhập từ 45–49.")
                    return
            elif f == "long":
                if not (-123 <= v <= -121):
                    messagebox.showerror("Lỗi", "Kinh độ Seattle nằm khoảng -122.x — nhập -123 đến -121.")
                    return

            vals.append(v)

        # Nếu qua tất cả validation -> dự đoán
        arr = np.array(vals).reshape(1, -1)
        arr_s = scaler.transform(arr)

        pred = best_model.predict(arr_s)[0]
        result_var.set(f"Kết quả: {pred:,.0f} USD")

        # print_neighbors(arr_s[0])

    except Exception as e:
        messagebox.showerror("Lỗi", str(e))


tk.Button(frame, text="Dự báo giá nhà", bg="#28a745", fg="white",
          font=("Arial", 12, "bold"), command=predict).grid(row=row, column=0, columnspan=2, pady=10)

root.mainloop()
