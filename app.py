from __future__ import annotations

import io
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st
import ultralytics
from PIL import Image, ImageOps
from streamlit_option_menu import option_menu
from ultralytics import YOLO

st.set_page_config(
    page_title="SafeVision — Deteksi APD Konstruksi",
    page_icon="🦺",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "best_model.pt"
INFO_PATH = BASE_DIR / "model_info.json"
MAX_UPLOAD_MB = 20
DETECTION_COLUMNS = ["no", "kelas", "label", "confidence", "x1", "y1", "x2", "y2"]

DISPLAY_META = {
    "Hardhat": {"label": "Helm Keselamatan", "emoji": "🪖"},
    "Mask": {"label": "Masker", "emoji": "😷"},
    "NO-Hardhat": {"label": "Tanpa Helm", "emoji": "⚠️"},
    "NO-Mask": {"label": "Tanpa Masker", "emoji": "⚠️"},
    "NO-Safety Vest": {"label": "Tanpa Rompi Keselamatan", "emoji": "⚠️"},
    "Person": {"label": "Orang", "emoji": "👤"},
    "Safety Cone": {"label": "Kerucut Keselamatan", "emoji": "🚧"},
    "Safety Vest": {"label": "Rompi Keselamatan", "emoji": "🦺"},
    "machinery": {"label": "Mesin/Alat Berat", "emoji": "🏗️"},
    "vehicle": {"label": "Kendaraan", "emoji": "🚚"},
}

RISK_CLASSES = {"NO-Hardhat", "NO-Mask", "NO-Safety Vest"}

st.markdown(
    """
    <style>
    .block-container {max-width: 1250px; padding-top: 1.4rem;}
    .hero {padding:1.35rem 1.55rem; border-radius: 20px; background: linear-gradient(120deg, #0f766e, #0369a1 55%, #1d4ed8); color: white; margin-bottom:1rem;}
    .hero h1 {margin:0;color:white; font-size:2rem;}
    .hero p {margin:.35rem 0 0; color:rgba(255,255,255,.9);}
    .foot {opacity:.65; text-align:center; font-size:.82rem; margin-top:2rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


def meta(name: str) -> dict:
    return DISPLAY_META.get(name, {"label": name, "emoji": "📦"})


@st.cache_resource(show_spinner="Memuat model deteksi...")
def load_model(path: str, mtime: float):
    return YOLO(path)


@st.cache_data
def load_info(path: str, mtime: float):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


if not MODEL_PATH.exists() or not INFO_PATH.exists():
    st.error("File model belum lengkap.")
    st.markdown("Letakkan **best_model.pt** dan **model_info.json** di folder yang sama dengan `app.py`.")
    st.stop()

info = load_info(str(INFO_PATH), INFO_PATH.stat().st_mtime)
model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
raw_names = model.names

if isinstance(raw_names, dict):
    CLASS_ID_TO_NAME = {int(k): str(v) for k, v in raw_names.items()}
else:
    CLASS_ID_TO_NAME = {i: str(v) for i, v in enumerate(raw_names)}
CLASS_IDS = sorted(CLASS_ID_TO_NAME)
CLASS_NAMES = [CLASS_ID_TO_NAME[i] for i in CLASS_IDS]
NAME_TO_CLASS_ID = {name: cls_id for cls_id, name in CLASS_ID_TO_NAME.items()}

expected_names = info.get("class_names")
if expected_names and list(expected_names) != CLASS_NAMES:
    st.error("Urutan kelas pada model tidak sama dengan metadata eksperimen. Gunakan file ekspor dari run yang sama.")
    st.stop()

trained_ultralytics = str(info.get("ultralytics_version", ""))
if trained_ultralytics and trained_ultralytics != ultralytics.__version__:
    st.warning(
        f"Versi Ultralytics saat ini {ultralytics.__version__}, sedangkan model diekspor dengan "
        f"{trained_ultralytics}. Gunakan `requirements.txt` agar hasil konsisten."
    )


def open_image(data: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(data))
    image.load()
    return ImageOps.exif_transpose(image).convert("RGB")


def analyze_image(image: Image.Image, conf: float, iou: float, selected_ids: list[int]):
    if not selected_ids:
        return image.copy(), pd.DataFrame(columns=DETECTION_COLUMNS)

    results = model.predict(
        source=image,
        conf=conf,
        iou=iou,
        imgsz=int(info.get("imgsz", 640)),
        classes=selected_ids,
        verbose=False,
    )
    if not results:
        return image.copy(), pd.DataFrame(columns=DETECTION_COLUMNS)

    result = results[0]
    plotted_bgr = result.plot()
    annotated = Image.fromarray(plotted_bgr[..., ::-1])

    rows = []
    boxes = result.boxes
    if boxes is not None and len(boxes) > 0:
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        for i, (box, score, cls_id) in enumerate(zip(xyxy, confs, clss), start=1):
            name = CLASS_ID_TO_NAME[int(cls_id)]
            m = meta(name)
            rows.append({
                "no": i,
                "kelas": name,
                "label": m["label"],
                "confidence": float(score),
                "x1": int(round(box[0])),
                "y1": int(round(box[1])),
                "x2": int(round(box[2])),
                "y2": int(round(box[3])),
            })
    return annotated, pd.DataFrame(rows, columns=DETECTION_COLUMNS)


def image_to_png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


DEFAULT_CONF = float(info.get("recommended_conf", 0.35))
DEFAULT_CONF = min(0.90, max(0.10, round(DEFAULT_CONF / 0.05) * 0.05))

with st.sidebar:
    st.markdown("## 🦺 SafeVision")
    st.caption("Deteksi APD dan objek keselamatan konstruksi")

    selected_menu = option_menu(
        menu_title="Menu Utama",
        options=["Deteksi", "Kelas", "Tentang Model"],
        icons=["search", "grid", "bar-chart-line"],
        menu_icon="compass",
        default_index=0,
        styles={
            "container": {"padding": "0.25rem", "background-color": "rgba(255,255,255,0.03)"},
            "icon": {"font-size": "0.95rem"},
            "nav-link": {
                "font-size": "0.9rem",
                "text-align": "left",
                "margin": "0.15rem 0",
                "border-radius": "8px",
            },
            "nav-link-selected": {"background-color": "#0369a1", "font-weight": "600"},
        },
    )

    st.markdown("### Pengaturan deteksi")
    conf = st.slider(
        "Batas keyakinan minimum",
        min_value=0.10,
        max_value=0.90,
        value=DEFAULT_CONF,
        step=0.05,
        help="Nilai awal berasal dari kurva F1 pada validation set. Anda tetap dapat mengubahnya untuk eksplorasi.",
    )
    iou = st.slider(
        "IoU untuk NMS",
        min_value=0.20,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Mengatur penyaringan kotak prediksi yang saling tumpang tindih; ini berbeda dari IoU evaluasi mAP.",
    )

    with st.expander("Pilih kelas yang ditampilkan"):
        selected_names = st.multiselect(
            "Kelas",
            options=CLASS_NAMES,
            default=CLASS_NAMES,
            format_func=lambda x: f"{meta(x)['emoji']} {meta(x)['label']}",
        )
    selected_ids = [NAME_TO_CLASS_ID[name] for name in selected_names]
    if not selected_ids:
        st.warning("Pilih minimal satu kelas agar deteksi dijalankan.")

    st.markdown("### Model")
    st.write(f"**{info.get('model_name', MODEL_PATH.stem)}**")
    st.metric("Validation mAP50-95", f"{info.get('val_map50_95', float('nan')):.3f}")
    st.metric("Test mAP50-95", f"{info.get('test_map50_95', float('nan')):.3f}")
    if "val_risk_recall" in info:
        st.metric("Val recall kelas NO-*", f"{info['val_risk_recall']:.3f}")
    st.caption(f"Input {info.get('imgsz', 640)} px · {len(CLASS_NAMES)} kelas")

    st.markdown("### Cara pakai")
    st.markdown(
        "1. Unggah satu atau beberapa foto, atau gunakan kamera.\n"
        "2. Periksa kotak deteksi dan skor keyakinan.\n"
        "3. Lihat ringkasan objek dan indikator APD.\n"
        "4. Unduh gambar beranotasi atau CSV bila diperlukan."
    )

st.markdown(
    """
    <div class="hero">
        <h1>🦺 SafeVision</h1>
        <p>Deteksi perlengkapan keselamatan, pekerja, kendaraan, dan objek terkait pada area konstruksi.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.caption(
    "Aplikasi ini adalah alat bantu deteksi visual. Tidak adanya label pelanggaran tidak membuktikan bahwa kondisi lapangan sepenuhnya aman."
)

if selected_menu == "Deteksi":
    source = st.radio("Sumber gambar", ["📁 Upload file", "📷 Kamera"], horizontal=True, label_visibility="collapsed")
    items: list[tuple[str, bytes]] = []
    if source.startswith("📁"):
        uploaded = st.file_uploader(
            f"Seret atau pilih foto (JPG/PNG/WEBP, maksimum {MAX_UPLOAD_MB} MB per file). Boleh lebih dari satu.",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
        )
        for file in uploaded or []:
            data = file.getvalue()
            if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
                st.warning(f"File `{file.name}` lebih besar dari {MAX_UPLOAD_MB} MB dan dilewati.")
                continue
            items.append((file.name, data))
    else:
        shot = st.camera_input("Ambil foto area kerja")
        if shot:
            items.append(("foto_kamera.jpg", shot.getvalue()))

    if not items:
        st.info("Unggah foto area konstruksi untuk memulai deteksi.")
    elif not selected_ids:
        st.info("Pilih minimal satu kelas pada sidebar.")
    else:
        all_rows = []
        total_counts = Counter()
        total_risks = Counter()
        processed_count = 0

        for idx, (name, data) in enumerate(items, start=1):
            try:
                image = open_image(data)
            except Exception:
                st.warning(f"File `{name}` tidak dapat dibaca sebagai gambar dan dilewati.")
                continue

            with st.spinner(f"Menganalisis {name}..."):
                try:
                    annotated, df = analyze_image(image, conf, iou, selected_ids)
                except Exception as exc:
                    st.error(f"Deteksi untuk `{name}` gagal: {exc}")
                    continue

            processed_count += 1
            if not df.empty:
                counts = Counter(df["kelas"].tolist())
                total_counts.update(counts)
                for risk in RISK_CLASSES:
                    total_risks[risk] += counts.get(risk, 0)
                df.insert(0, "file", name)
                all_rows.append(df)
            else:
                counts = Counter()

            st.markdown(f"### {idx}. {name}")
            left, right = st.columns([1.35, 1], gap="large")
            with left:
                st.image(annotated, width="stretch", alt=f"Hasil deteksi untuk {name}")
                st.download_button(
                    "⬇️ Unduh gambar beranotasi",
                    data=image_to_png_bytes(annotated),
                    file_name=f"deteksi_{Path(name).stem}.png",
                    mime="image/png",
                    key=f"img_{idx}_{name}",
                    width="stretch",
                )
            with right:
                st.metric("Jumlah objek terdeteksi", int(sum(counts.values())))
                if counts:
                    for cls_name, count in counts.most_common():
                        m = meta(cls_name)
                        st.markdown(f"- {m['emoji']} **{m['label']}**: {count}")
                else:
                    st.info("Tidak ada objek yang melewati batas keyakinan saat ini.")

            image_risks = {r: counts.get(r, 0) for r in RISK_CLASSES if counts.get(r, 0) > 0}
            if image_risks:
                labels = ", ".join(f"{meta(k)['label']} ({v})" for k, v in sorted(image_risks.items()))
                st.warning(f"**Indikator yang perlu diperiksa:** {labels}")
            else:
                st.info("Tidak ada label `NO-*` yang terdeteksi pada threshold saat ini. Ini bukan bukti bahwa kondisi pasti aman.")

            if not df.empty:
                show_df = df[["label", "confidence", "x1", "y1", "x2", "y2"]].copy()
                show_df["confidence"] = (show_df["confidence"] * 100).round(1).astype(str) + "%"
                with st.expander("Lihat detail setiap deteksi"):
                    st.dataframe(show_df, width="stretch", hide_index=True)
            st.divider()

        if len(items) > 1:
            st.markdown("## Ringkasan seluruh gambar")
            m1, m2, m3 = st.columns(3)
            m1.metric("Gambar berhasil dianalisis", processed_count)
            m2.metric("Total objek terdeteksi", sum(total_counts.values()))
            m3.metric("Indikator NO-*", sum(total_risks.values()))
            if all_rows:
                combined = pd.concat(all_rows, ignore_index=True)
                st.download_button(
                    "⬇️ Unduh seluruh hasil (CSV)",
                    combined.to_csv(index=False).encode("utf-8"),
                    file_name="hasil_deteksi_ppe.csv",
                    mime="text/csv",
                    width="stretch",
                )

elif selected_menu == "Kelas":
    st.markdown("### Kelas yang dikenali model")
    st.write("Model dilatih pada 10 kelas asli dataset. Nama Indonesia hanya memudahkan pembacaan antarmuka.")
    rows = []
    for name in CLASS_NAMES:
        m = meta(name)
        rows.append({
            "Kelas dataset": name,
            "Tampilan": f"{m['emoji']} {m['label']}",
            "Indikator risiko": "Ya" if name in RISK_CLASSES else "Tidak",
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

elif selected_menu == "Tentang Model":
    st.markdown("### Tentang eksperimen")
    st.write(
        "Model dipilih dari perbandingan YOLOv8n dan YOLOv8s dengan protokol yang sama. "
        "Model terbaik dikunci berdasarkan **validation mAP50-95**, kemudian baru dievaluasi pada test set."
    )
    cols = st.columns(4)
    cols[0].metric("Val Precision", f"{info.get('val_precision', float('nan')):.3f}")
    cols[1].metric("Val Recall", f"{info.get('val_recall', float('nan')):.3f}")
    cols[2].metric("Val mAP50", f"{info.get('val_map50', float('nan')):.3f}")
    cols[3].metric("Val mAP50-95", f"{info.get('val_map50_95', float('nan')):.3f}")
    st.markdown(
        "**Batasan:** hasil bergantung pada data, sudut pengambilan gambar, kualitas anotasi, dan threshold inferensi. "
        "Aplikasi tidak menggantikan inspeksi keselamatan manusia."
    )
    st.caption("Dataset: Construction Site Safety Image Dataset Roboflow, lisensi CC BY 4.0.")
    with st.expander("Metadata eksperimen"):
        st.json(info, expanded=False)

st.markdown('<div class="foot">SafeVision · YOLOv8 + Streamlit · Deteksi APD konstruksi</div>', unsafe_allow_html=True)