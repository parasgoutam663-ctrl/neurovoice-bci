import io
import os
import tempfile
import joblib
import numpy as np
import mne
from scipy.signal import welch
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="NeuroVoice Real-EEG BCI System", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = "model.joblib"
artifact = None

def load_artifact():
    global artifact
    if os.path.exists(MODEL_PATH):
        artifact = joblib.load(MODEL_PATH)
    else:
        artifact = None

load_artifact()

def extract_features_and_bands(eeg_2d, sfreq=160.0):
    bands = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}
    feats = []
    band_summary = {"delta": [], "theta": [], "alpha": [], "beta": []}

    if eeg_2d.shape[0] > 8:
        eeg_2d = eeg_2d[:8, :]
    elif eeg_2d.shape[0] < 8:
        pad = np.zeros((8 - eeg_2d.shape[0], eeg_2d.shape[1]))
        eeg_2d = np.vstack([eeg_2d, pad])

    for ch_signal in eeg_2d:
        freqs, psd = welch(ch_signal, fs=sfreq, nperseg=min(256, len(ch_signal)))
        total_power = np.sum(psd) + 1e-8
        for b_name, (low, high) in bands.items():
            idx = np.logical_and(freqs >= low, freqs <= high)
            rel_pow = float(np.sum(psd[idx]) / total_power)
            feats.append(rel_pow)
            band_summary[b_name].append(rel_pow)

    avg_bands = {k: round(float(np.mean(v)) * 100, 2) for k, v in band_summary.items()}
    return np.array(feats).reshape(1, -1), avg_bands, eeg_2d

def parse_uploaded_eeg(filename: str, content: bytes):
    ext = filename.lower().split(".")[-1]
    if ext == "csv":
        try:
            data = np.loadtxt(io.BytesIO(content), delimiter=",")
        except Exception:
            data = np.genfromtxt(io.BytesIO(content), delimiter=",", skip_header=1)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        if data.shape[0] > data.shape[1]:
            data = data.T
        return data, 160.0
    elif ext == "npy":
        data = np.load(io.BytesIO(content))
        if data.ndim == 1:
            data = data.reshape(1, -1)
        if data.shape[0] > data.shape[1]:
            data = data.T
        return data, 160.0
    elif ext == "edf":
        with tempfile.NamedTemporaryFile(delete=False, suffix=".edf") as tmp:
            tmp.write(content)
            tmp_path = tmp.name
        try:
            raw = mne.io.read_raw_edf(tmp_path, preload=True, verbose=False)
            target = ['C3..', 'Cz..', 'C4..', 'Fc3.', 'Fcz.', 'Fc4.', 'Cp3.', 'Cp4.']
            picks = [ch for ch in target if ch in raw.ch_names]
            if picks:
                raw.pick(picks)
            raw.filter(7., 30., verbose=False)
            sfreq = float(raw.info["sfreq"])
            max_samples = int(sfreq * 2)
            data = raw.get_data()[:, :max_samples]
            return data, sfreq
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    else:
        raise HTTPException(status_code=400, detail="Unsupported file format. Please upload .edf, .csv, or .npy")

@app.get("/api/health")
def health():
    return {
        "status": "online",
        "model_loaded": artifact is not None,
        "training_source": artifact.get("training_source", "Unknown") if artifact else None,
        "classes": artifact["classes"] if artifact else {}
    }

@app.post("/api/predict-eeg")
async def predict_eeg(file: UploadFile = File(...)):
    if artifact is None:
        raise HTTPException(status_code=500, detail="model.joblib not found. Run train_real_eeg.py first.")

    content = await file.read()
    eeg_data, sfreq = parse_uploaded_eeg(file.filename, content)
    features, avg_bands, clean_eeg = extract_features_and_bands(eeg_data, sfreq=sfreq)

    model = artifact["model"]
    pred_class = int(model.predict(features)[0])
    probs = model.predict_proba(features)[0]
    confidence = float(np.max(probs)) * 100

    # Send downsampled C3 (ch 0) and C4 (ch 2) waveform points for live browser chart
    c3_wave = np.round(clean_eeg[0, ::2], 4).tolist()
    c4_wave = np.round(clean_eeg[2, ::2], 4).tolist()

    return {
        "filename": file.filename,
        "channels_detected": int(eeg_data.shape[0]),
        "samples_analyzed": int(eeg_data.shape[1]),
        "sfreq": sfreq,
        "prediction_id": pred_class,
        "prediction_label": artifact["classes"][pred_class],
        "confidence_percent": round(confidence, 2),
        "probabilities": {
            artifact["classes"][0]: round(float(probs[0]) * 100, 2),
            artifact["classes"][1]: round(float(probs[1]) * 100, 2)
        },
        "band_powers_percent": avg_bands,
        "waveforms": {
            "C3": c3_wave,
            "C4": c4_wave
        }
    }

@app.post("/api/retrain-eeg")
async def retrain_eeg(file: UploadFile = File(...), label: int = 0):
    if artifact is None:
        raise HTTPException(status_code=500, detail="Base model.joblib not loaded.")
    if label not in [0, 1]:
        raise HTTPException(status_code=400, detail="Label must be 0 or 1.")

    content = await file.read()
    eeg_data, sfreq = parse_uploaded_eeg(file.filename, content)
    new_X, _, _ = extract_features_and_bands(eeg_data, sfreq=sfreq)
    new_y = np.array([label])

    pipeline = artifact["model"]
    scaler = pipeline.named_steps["scaler"]
    clf = pipeline.named_steps["clf"]

    X_scaled = scaler.transform(new_X)
    clf.n_estimators += 10
    clf.warm_start = True
    clf.fit(X_scaled, new_y)

    joblib.dump(artifact, MODEL_PATH)
    return {
        "status": "retrained",
        "message": f"Model adapted with new EEG file for: {artifact['classes'][label]}",
        "total_trees": int(clf.n_estimators)
    }

os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def serve_ui():
    return FileResponse("static/index.html")
