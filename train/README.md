# Training Custom Satsangi AI Forensic Models

Satsangi AI ships with calibrated baseline priors (`models/calibrated_priors.json`) and pretrained zero-shot/Hugging Face neural detectors. You can also train **custom calibrated classifiers** tailored to your own data!

Once trained, `backend/forensics/trained_heads.py` automatically loads `models/*_clf.joblib` (or call `POST /api/models/reload`).

## 1. Text Forensic Model
Prepare a `.jsonl` or `.csv` file with `text` and `label` (`1` = AI, `0` = Human) — e.g., from **RAID**, **HC3**, or your own samples:

```powershell
python -m train.train_text_detector --dataset data/text_dataset.jsonl
```

Or run the built-in synthetic benchmark smoke test:

```powershell
python -m train.train_text_detector --demo-synthetic
```

## 2. Image Forensic Model
Organize images into `data/image/real/` and `data/image/ai/` (e.g., from **CIFAKE** or **GenImage**):

```powershell
python -m train.train_image_detector --data-dir data/image
```

## 3. Audio Spoofing Model
Organize voice clips into `data/audio/real/` and `data/audio/fake/` (e.g., from **ASVspoof** or **WaveFake**):

```powershell
python -m train.train_audio_detector --data-dir data/audio
```
