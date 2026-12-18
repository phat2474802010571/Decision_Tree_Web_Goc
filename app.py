
from flask import Flask, render_template, jsonify, send_file, request
from pathlib import Path
from threading import Thread, Lock
from werkzeug.exceptions import RequestEntityTooLarge

import urllib.request
import time
import io
import uuid
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.tree import DecisionTreeClassifier, plot_tree

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 220 * 1024 * 1024

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "creditcard.csv"
OUT = ROOT / "ket_qua"

OUT.mkdir(exist_ok=True)

DATA_URL = (
    "https://storage.googleapis.com/"
    "download.tensorflow.org/data/creditcard.csv"
)

lock = Lock()

dataset = {
    "df": None,
    "name": None
}

state = {
    "status": "idle",
    "progress": 0,
    "message": "Hãy nạp dữ liệu để bắt đầu.",
    "runs": [],
    "result": None,
    "error": None,
    "total": 10,
    "elapsed": 0
}

IMAGES = [
    "phan_bo_du_lieu.png",
    "duong_hoi_tu.png",
    "ma_tran_nham_lan.png",
    "cay_quyet_dinh.png"
]


def put(**kwargs):
    with lock:
        state.update(kwargs)


def tree(config):
    return DecisionTreeClassifier(
        criterion="gini",
        max_depth=config[0],
        min_samples_split=config[1],
        min_samples_leaf=config[2],
        random_state=42
    )


def evaluate(model, X, y):
    predictions = model.predict(X)

    matrix = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    return {
        "accuracy": round(
            float(accuracy_score(y, predictions)), 5
        ),
        "precision": round(
            float(precision_score(
                y, predictions, zero_division=0
            )), 5
        ),
        "recall": round(
            float(recall_score(
                y, predictions, zero_division=0
            )), 5
        ),
        "f1": round(
            float(f1_score(
                y, predictions, zero_division=0
            )), 5
        ),
        "confusion": matrix.tolist(),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }


def save_chart(fig, filename):
    fig.savefig(
        OUT / filename,
        dpi=160,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)


def read_csv(raw):
    try:
        return pd.read_csv(
            io.BytesIO(raw),
            sep=None,
            engine="python"
        )
    except UnicodeDecodeError:
        return pd.read_csv(
            io.BytesIO(raw),
            sep=None,
            engine="python",
            encoding="latin-1"
        )


def prepare_data(df):
    if df.empty:
        raise ValueError("Dữ liệu đang trống.")

    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    if len(df.columns) != len(set(df.columns)):
        raise ValueError("Tên cột không được trùng nhau.")

    if "Class" not in df.columns:
        raise ValueError(
            "Dữ liệu phải có cột Class."
        )

    if df["Class"].isna().any():
        raise ValueError(
            "Cột Class không được để trống."
        )

    df["Class"] = pd.to_numeric(
        df["Class"],
        errors="coerce"
    )

    if (
        df["Class"].isna().any()
        or not df["Class"].isin([0, 1]).all()
    ):
        raise ValueError(
            "Class chỉ nhận giá trị 0 hoặc 1."
        )

    features = [
        c for c in df.columns if c != "Class"
    ]

    if not features:
        raise ValueError(
            "Dữ liệu cần ít nhất một đặc trưng."
        )

    for col in features:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    before = len(df)
    df = df.dropna().reset_index(drop=True)
    removed = before - len(df)

    if len(df) < 20:
        raise ValueError(
            "Dữ liệu cần ít nhất 20 dòng hợp lệ."
        )

    counts = df["Class"].value_counts()

    if len(counts) != 2 or counts.min() < 6:
        raise ValueError(
            "Cần cả hai lớp 0 và 1, "
            "mỗi lớp ít nhất 6 giao dịch."
        )

    return df, removed


def config_generator():
    rng = np.random.default_rng(77)

    yield (3, 2, 1)

    while True:
        depth = int(
            rng.choice([
                2, 3, 4, 5, 6, 7, 8,
                10, 12, 15, 20, 25, 30,
                40, 50, 75, 100
            ])
        )

        split = int(
            rng.choice([
                2, 4, 6, 8, 10, 12,
                16, 20, 30, 40, 50,
                75, 100, 150, 200
            ])
        )

        leaf = int(
            rng.choice([
                1, 2, 3, 4, 5, 8,
                10, 12, 16, 20,
                30, 50, 75, 100
            ])
        )

        yield (depth, split, leaf)


def run(df, data_name, n):
    started = time.perf_counter()

    try:
        put(
            status="running",
            progress=2,
            message="Đang chuẩn bị dữ liệu..."
        )

        X = df.drop(columns=["Class"])
        y = df["Class"].astype(int)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        if y_train.value_counts().min() < 3:
            raise ValueError(
                "Không đủ mẫu cho kiểm định chéo 3-fold."
            )

        cv = StratifiedKFold(
            n_splits=3,
            shuffle=True,
            random_state=42
        )

        baseline_config = (None, 2, 1)

        put(
            progress=8,
            message="Đang đánh giá Baseline..."
        )

        baseline_scores = cross_val_score(
            tree(baseline_config),
            X_train,
            y_train,
            cv=cv,
            scoring="f1",
            n_jobs=1
        )

        baseline_cv = float(
            baseline_scores.mean()
        )

        put(
            progress=12,
            message="Bắt đầu tìm kiếm cấu hình tối ưu..."
        )

        runs = []

        best_f1 = -1.0
        best_config = None
        best_trial = 0

        generator = config_generator()

        for i in range(1, n + 1):
            config = next(generator)

            start_time = time.perf_counter()

            scores = cross_val_score(
                tree(config),
                X_train,
                y_train,
                cv=cv,
                scoring="f1",
                n_jobs=1
            )

            current_f1 = float(scores.mean())
            loss = 1 - current_f1

            if current_f1 > best_f1:
                best_f1 = current_f1
                best_config = config
                best_trial = i

            item = {
                "trial": i,
                "depth": config[0],
                "split": config[1],
                "leaf": config[2],
                "folds": [
                    round(float(s), 5)
                    for s in scores
                ],
                "f1": round(current_f1, 5),
                "loss": round(loss, 5),
                "best_so_far": round(best_f1, 5),
                "seconds": round(
                    time.perf_counter() - start_time,
                    2
                )
            }

            runs.append(item)

            elapsed = time.perf_counter() - started

            progress = 12 + int(
                70 * i / n
            )

            put(
                runs=list(runs),
                progress=progress,
                elapsed=round(elapsed, 2),
                message=(
                    f"Đã tối ưu {i}/{n} cấu hình. "
                    f"F1 tốt nhất = {best_f1:.5f}"
                )
            )

        put(
            progress=85,
            message="Đang huấn luyện mô hình tốt nhất..."
        )

        baseline_model = tree(baseline_config)
        baseline_model.fit(
            X_train,
            y_train
        )

        optimal_model = tree(best_config)
        optimal_model.fit(
            X_train,
            y_train
        )

        baseline_test = evaluate(
            baseline_model,
            X_test,
            y_test
        )

        optimal_test = evaluate(
            optimal_model,
            X_test,
            y_test
        )

        put(
            progress=90,
            message="Đang tạo biểu đồ và ma trận..."
        )

        counts = y.value_counts().reindex(
            [0, 1],
            fill_value=0
        )

        fig, ax = plt.subplots(
            figsize=(7, 4)
        )

        ax.bar(
            ["Binh thuong", "Gian lan"],
            counts.values,
            color=["#90a6da", "#efb46e"]
        )

        ax.set_title(
            "Phan bo giao dich"
        )

        for index, value in enumerate(counts.values):
            ax.text(
                index,
                value,
                f"{value:,}",
                ha="center",
                va="bottom"
            )

        save_chart(
            fig,
            "phan_bo_du_lieu.png"
        )

        xs = [
            row["trial"] for row in runs
        ]

        losses = [
            row["loss"] for row in runs
        ]

        best_losses = np.minimum.accumulate(
            losses
        )

        fig, ax = plt.subplots(
            figsize=(10, 5)
        )

        ax.plot(
            xs,
            losses,
            color="#6684c8",
            linewidth=1.5,
            label="Loss tung lan thu"
        )

        ax.plot(
            xs,
            best_losses,
            color="#c07c42",
            linewidth=2.5,
            label="Loss tot nhat"
        )

        ax.axhline(
            1 - baseline_cv,
            linestyle="--",
            color="#879195",
            label="Baseline"
        )

        ax.set_xlabel(
            "So lan toi uu"
        )

        ax.set_ylabel(
            "Loss = 1 - F1 CV"
        )

        ax.set_title(
            "Duong hoi tu toi uu hoa"
        )

        ax.grid(alpha=0.2)
        ax.legend()

        save_chart(
            fig,
            "duong_hoi_tu.png"
        )

        fig, axes = plt.subplots(
            1, 2,
            figsize=(11, 4.5)
        )

        matrices = [
            (
                "Baseline",
                baseline_test["confusion"]
            ),
            (
                "Toi uu",
                optimal_test["confusion"]
            )
        ]

        for ax, (name, matrix) in zip(
            axes, matrices
        ):
            display = ConfusionMatrixDisplay(
                confusion_matrix=np.array(matrix),
                display_labels=[
                    "Binh thuong",
                    "Gian lan"
                ]
            )

            display.plot(
                ax=ax,
                cmap="Blues",
                colorbar=False,
                values_format="d"
            )

            ax.set_title(name)

        fig.tight_layout()

        save_chart(
            fig,
            "ma_tran_nham_lan.png"
        )

        fig, ax = plt.subplots(
            figsize=(16, 7)
        )

        plot_tree(
            optimal_model,
            max_depth=3,
            feature_names=list(X.columns),
            class_names=[
                "Binh thuong",
                "Gian lan"
            ],
            filled=True,
            rounded=True,
            fontsize=7,
            ax=ax
        )

        ax.set_title(
            "Cay quyet dinh toi uu"
        )

        save_chart(
            fig,
            "cay_quyet_dinh.png"
        )

        pd.DataFrame(runs).to_csv(
            OUT / "bang_cau_hinh.csv",
            index=False,
            encoding="utf-8-sig"
        )

        importance = sorted(
            [
                {
                    "name": col,
                    "value": round(
                        float(value), 5
                    )
                }
                for col, value in zip(
                    X.columns,
                    optimal_model.feature_importances_
                )
            ],
            key=lambda item: item["value"],
            reverse=True
        )[:10]

        total_seconds = round(
            time.perf_counter() - started,
            2
        )

        result = {
            "dataset": data_name,
            "rows": int(len(df)),
            "normal": int((y == 0).sum()),
            "fraud": int((y == 1).sum()),
            "train": int(len(X_train)),
            "test": int(len(X_test)),
            "iterations": n,
            "baseline_cv": round(
                baseline_cv, 5
            ),
            "best_trial": best_trial,
            "best_config": {
                "depth": best_config[0],
                "split": best_config[1],
                "leaf": best_config[2]
            },
            "best_cv": round(
                best_f1, 5
            ),
            "best_loss": round(
                1 - best_f1, 5
            ),
            "baseline_test": baseline_test,
            "optimal_test": optimal_test,
            "importance": importance,
            "seconds": total_seconds,
            "run_id": str(uuid.uuid4())
        }

        put(
            status="done",
            progress=100,
            elapsed=total_seconds,
            message=(
                f"Đã hoàn thành {n} cấu hình."
            ),
            result=result
        )

    except Exception as e:
        put(
            status="error",
            error=(
                f"{type(e).__name__}: {e}"
            ),
            message="Quá trình tối ưu gặp lỗi."
        )


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/load-data")
def load_data():
    with lock:
        if state["status"] == "running":
            return jsonify(
                error="Đang tối ưu, không thể đổi dữ liệu."
            ), 409

    try:
        source = request.form.get(
            "source", "public"
        )

        if source == "public":
            if not DATA.exists():
                tmp = DATA.with_suffix(".part")

                try:
                    urllib.request.urlretrieve(
                        DATA_URL, tmp
                    )
                    tmp.replace(DATA)
                finally:
                    if tmp.exists():
                        tmp.unlink()

            df = pd.read_csv(DATA)
            name = "Credit Card Fraud Detection ULB"

        elif source == "upload":
            file = request.files.get("file")

            if file is None or not file.filename:
                raise ValueError(
                    "Hãy chọn file CSV."
                )

            df = read_csv(file.read())
            name = Path(file.filename).name

        elif source == "paste":
            pasted = request.form.get(
                "pasted", ""
            )

            if not pasted.strip():
                raise ValueError(
                    "Chưa có dữ liệu được dán."
                )

            df = pd.read_csv(
                io.StringIO(pasted.strip()),
                sep=None,
                engine="python"
            )

            name = "Dữ liệu dán trực tiếp"

        else:
            raise ValueError(
                "Nguồn dữ liệu không hợp lệ."
            )

        df, removed = prepare_data(df)

        preview = df.head(8).round(4)

        with lock:
            dataset["df"] = df
            dataset["name"] = name

            state.update(
                status="idle",
                progress=0,
                message="Dữ liệu đã sẵn sàng.",
                runs=[],
                result=None,
                error=None
            )

        return jsonify({
            "ok": True,
            "name": name,
            "rows": int(len(df)),
            "normal": int(
                (df["Class"] == 0).sum()
            ),
            "fraud": int(
                (df["Class"] == 1).sum()
            ),
            "features": len(df.columns) - 1,
            "removed": removed,
            "columns": list(
                preview.columns
            ),
            "preview": preview.to_dict(
                orient="records"
            )
        })

    except Exception as e:
        return jsonify(
            error=str(e)
        ), 400


@app.post("/api/start")
def start():
    data = request.get_json(silent=True) or {}

    try:
        raw = data.get("iterations", 10)

        if (
            isinstance(raw, bool)
            or not str(raw).isdigit()
        ):
            raise ValueError()

        n = int(raw)

    except (ValueError, TypeError):
        return jsonify(
            error="Số cấu hình phải là số nguyên dương."
        ), 400

    if n < 1:
        return jsonify(
            error="Số cấu hình phải lớn hơn 0."
        ), 400

    with lock:
        if state["status"] == "running":
            return jsonify(
                error="Một quá trình đang chạy."
            ), 409

        if dataset["df"] is None:
            return jsonify(
                error="Hãy nạp dữ liệu trước."
            ), 400

        df = dataset["df"]
        name = dataset["name"]

        state.update(
            status="running",
            progress=0,
            message="Đang khởi chạy...",
            runs=[],
            result=None,
            error=None,
            total=n,
            elapsed=0
        )

    thread = Thread(
        target=run,
        args=(df, name, n),
        daemon=True
    )

    thread.start()

    return jsonify(
        ok=True,
        total=n
    )


@app.get("/api/status")
def status():
    with lock:
        return jsonify(state.copy())


@app.get("/api/image/<name>")
def image(name):
    if name not in IMAGES:
        return jsonify(
            error="Không tìm thấy hình."
        ), 404

    path = OUT / name

    if not path.exists():
        return jsonify(
            error="Chưa có biểu đồ."
        ), 404

    return send_file(
        path,
        mimetype="image/png",
        max_age=0
    )


@app.get("/api/download")
def download():
    path = OUT / "bang_cau_hinh.csv"

    if not path.exists():
        return jsonify(
            error="Chưa có kết quả."
        ), 404

    return send_file(
        path,
        as_attachment=True,
        download_name="ket_qua_toi_uu.csv"
    )


@app.errorhandler(RequestEntityTooLarge)
def file_too_large(e):
    return jsonify(
        error="File vượt quá 220 MB."
    ), 413


if __name__ == "__main__":
    print(
        "MO WEBSITE: http://127.0.0.1:5000"
    )

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False
    )
