import os
import joblib
import numpy as np
import mne
from mne.datasets import eegbci
from mne.io import concatenate_raws, read_raw_edf
from scipy.signal import welch
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

mne.set_log_level("WARNING")

TARGET_CHANNELS = ['C3..', 'Cz..', 'C4..', 'Fc3.', 'Fcz.', 'Fc4.', 'Cp3.', 'Cp4.']
CLEAN_NAMES = ["C3", "Cz", "C4", "FC3", "FCz", "FC4", "CP3", "CP4"]

def extract_band_powers(epochs_data, sfreq=160.0):
    bands = {
        "delta": (1, 4),
        "theta": (4, 8),
        "alpha": (8, 13),   # Mu rhythm (Motor Imagery)
        "beta": (13, 30)    # Beta rhythm (Motor Imagery)
    }
    features = []
    for epoch in epochs_data:
        epoch_feats = []
        for ch_signal in epoch:
            freqs, psd = welch(ch_signal, fs=sfreq, nperseg=min(256, len(ch_signal)))
            total_power = np.sum(psd) + 1e-8
            for low, high in bands.values():
                idx = np.logical_and(freqs >= low, freqs <= high)
                epoch_feats.append(np.sum(psd[idx]) / total_power)
        features.append(epoch_feats)
    return np.array(features)

def load_physionet_subjects(subjects, runs=[4, 8, 12]):
    X_all, y_all = [], []
    for subj in subjects:
        print(f"[INFO] Downloading & preprocessing Real PhysioNet EEG for Subject {subj}...")
        raw_fnames = eegbci.load_data(subj, runs, update_path=True)
        raws = [read_raw_edf(f, preload=True) for f in raw_fnames]
        raw = concatenate_raws(raws)

        picks = [ch for ch in TARGET_CHANNELS if ch in raw.ch_names]
        raw.pick(picks)
        raw.filter(7., 30., fir_design='firwin', skip_by_annotation='edge')

        events, event_id = mne.events_from_annotations(raw)
        selected_events = {k: v for k, v in event_id.items() if k in ['T1', 'T2']}
        epochs = mne.Epochs(raw, events, selected_events, tmin=0.5, tmax=2.5, baseline=None, preload=True)

        data = epochs.get_data()
        labels = np.where(epochs.events[:, -1] == selected_events['T1'], 0, 1)

        feats = extract_band_powers(data, sfreq=raw.info['sfreq'])
        X_all.append(feats)
        y_all.append(labels)

    return np.vstack(X_all), np.concatenate(y_all)

if __name__ == "__main__":
    train_subjects = [1, 2, 3, 4, 5, 6]
    unseen_subjects = [7, 8]

    print("=== STEP 1: Training on Real PhysioNet Brain Data (Subjects 1-6) ===")
    X_train, y_train = load_physionet_subjects(train_subjects)

    print("\n=== STEP 2: Evaluating on Unseen Subjects (Subjects 7-8) ===")
    X_test, y_test = load_physionet_subjects(unseen_subjects)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=250, max_depth=12, random_state=42))
    ])
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n[RESULT] Unseen Subjects Accuracy: {acc * 100:.2f}%")
    print(classification_report(y_test, y_pred, target_names=["Left Motor Intent (0)", "Right Motor Intent (1)"]))

    artifact = {
        "model": model,
        "sfreq": 160.0,
        "n_channels": 8,
        "channel_names": CLEAN_NAMES,
        "classes": {
            0: "Left Motor Intent (Command: YES / LEFT)",
            1: "Right Motor Intent (Command: NO / RIGHT)"
        },
        "training_source": f"Real PhysioNet EEGBCI Dataset (Subjects 1-6, Unseen Acc: {acc*100:.1f}%)"
    }
    joblib.dump(artifact, "model.joblib")
    print("[SAVED] Updated 'model.joblib' with real PhysioNet weights!")

    # Export real unseen Subject 9 sample files (.csv and .edf)
    os.makedirs("sample_eeg_files", exist_ok=True)
    raw_path = eegbci.load_data(9, [4])[0]
    raw_s9 = read_raw_edf(raw_path, preload=True)
    raw_s9.pick([ch for ch in TARGET_CHANNELS if ch in raw_s9.ch_names])
    events, event_id = mne.events_from_annotations(raw_s9)
    
    for idx, ev in enumerate(events):
        if ev[2] == event_id.get('T1', -1):
            start = ev[0] + 80
            seg = raw_s9.get_data()[:, start:start+320]
            np.savetxt("sample_eeg_files/physionet_sub9_REAL_LEFT.csv", seg, delimiter=",")
            break
    for idx, ev in enumerate(events):
        if ev[2] == event_id.get('T2', -1):
            start = ev[0] + 80
            seg = raw_s9.get_data()[:, start:start+320]
            np.savetxt("sample_eeg_files/physionet_sub9_REAL_RIGHT.csv", seg, delimiter=",")
            break
    print("[SAVED] Exported real Subject 9 EEG CSV files into 'sample_eeg_files/'!")
