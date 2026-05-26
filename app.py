from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import openpyxl
import numpy as np
import os

app = Flask(__name__)
CORS(app)

def computational_graph_train(X, Y, lr=0.01, epochs=1000):
    n = len(X)
    w = 0.0
    b = 0.0
    
    # Bước chuẩn hóa (Scaling) để LR 0.01 không bị nổ (NaN)
    X_s = X / 10.0
    Y_s = Y / 10.0
    
    history = []

    for epoch in range(epochs):
        # --- FORWARD PASS ---
        z = w * X_s             # Node nhân
        y_hat = z + b           # Node cộng
        error = y_hat - Y_s     # Node trừ
        loss_sq = error ** 2    # Node bình phương
        loss = np.mean(loss_sq) # Node trung bình
        
        # --- BACKWARD PASS (Chain Rule) ---
        d_loss_sq = 1.0 / n
        d_error = d_loss_sq * (2 * error)
        d_yhat = d_error * 1.0
        
        dw = np.dot(d_yhat, X_s)
        db = np.sum(d_yhat)
        
        # Cập nhật tham số
        w -= lr * dw
        b -= lr * db

        if np.isnan(w) or np.isnan(b): break

        if epoch % 100 == 0 or epoch == epochs - 1:
            history.append({
                "epoch": epoch,
                "loss": float(loss),
                "w": float(w),
                "b": float(b)
            })

    # Đưa tham số về thang điểm 10 ban đầu
    # Công thức: y = w*x + (10*b)
    return float(w), float(b * 10), history

def read_xlsx(filepath):
    wb = openpyxl.load_workbook(filepath)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    header = [str(c).strip().lower() for c in rows[0]]
    f_idx, m_idx = (header.index("final"), header.index("midterm"))
    
    X, Y = [], []
    for row in rows[1:]:
        if row[m_idx] is not None:
            X.append(float(row[m_idx]))
            Y.append(float(row[f_idx]))
    return np.array(X), np.array(Y)

@app.route("/")
def home():
    return send_from_directory(os.path.dirname(__file__), "index.html")

@app.route("/api/train", methods=["POST"])
def train():
    path = os.path.join(os.path.dirname(__file__), "TRAIN2.xlsx")
    if not os.path.exists(path):
        return jsonify({"error": "Không tìm thấy file TRAIN2.xlsx"}), 404
        
    X, Y = read_xlsx(path)
    w, b, history = computational_graph_train(X, Y, lr=0.01, epochs=2000)
    
    # Lấy loss của epoch cuối cùng
    final_loss = history[-1]["loss"] if history else 0
    
    return jsonify({
        "w": round(w, 6),
        "b": round(b, 6),
        "final_loss": round(final_loss, 6), # <--- Thêm key này
        "history": history,
        "dataset": [{"x": x, "y": y} for x, y in zip(X, Y)]
    })
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050, debug=True)