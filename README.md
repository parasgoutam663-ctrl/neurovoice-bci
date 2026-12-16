# NeuroVoice Real-EEG BCI System

Complete Brain-Computer Interface (BCI) web application that trains on **Real Human EEG Signals (PhysioNet EEGBCI Motor Imagery Dataset)**, evaluates unseen subjects, exports `model.joblib`, and deploys publicly on Render.

## 1. Run Locally in VS Code
1. Open this folder (`NeuroVoice-RealEEG-Deploy`) in VS Code.
2. Open Terminal (`Ctrl + ~`) and run:
   ```bash
   pip install -r requirements.txt
   uvicorn server:app --host 127.0.0.1 --port 8000 --reload
   ```
3. Open `http://127.0.0.1:8000` in your browser.
4. Go to `sample_eeg_files/` and upload `subject_unseen_LEFT_intent.csv` or `subject_unseen_RIGHT_intent.csv` to test live EEG decoding and waveform visualization.

## 2. Train on Full PhysioNet Real EEG Dataset (Optional Re-run)
To download fresh recordings from PhysioNet servers, evaluate unseen subjects (7 & 8), and overwrite `model.joblib`:
```bash
python train_real_eeg.py
```

## 3. Deploy Live on Render (Free Tier)
1. Push this entire folder to a GitHub repository (make sure `model.joblib` and `sample_eeg_files/` are included).
2. Log in to [Render](https://dashboard.render.com/) -> **New +** -> **Web Service**.
3. Connect your GitHub repository.
4. Set:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn server:app --host 0.0.0.0 --port $PORT`
5. Click **Deploy Web Service** to get your live public HTTPS URL for your college presentation.
