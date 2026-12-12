# Spoken English Grammar Scoring

PyTorch pipeline for predicting a spoken-English grammar score from audio and an ASR transcript. The project includes exploratory data analysis, audio cleaning and transcription, model training, and test inference.

## Repository contents

- `notebooks/01_eda.ipynb` — dataset checks, label and audio summaries, plots, and example waveform review.
- `data-cleaning-and-preprocessing.ipynb` — validates source files, converts audio to mono 16 kHz, truncates clips, creates transcripts and reproducible train/validation splits, and writes a cleaned dataset.
- `train.py` — frozen wav2vec 2.0 and BERT encoders, trainable sequence layers, cross-modal attention, gated fusion, and the score head.
- `test.py` — loads a checkpoint, evaluates labeled splits, and saves ordered test predictions to `preds.csv`.
- `requirements.txt` — Python package dependencies.

The raw dataset and generated audio are not stored in this repository. Add the assessment dataset as a Kaggle input. The cleaning notebook writes its output under `/kaggle/working/cleaned_dataset`; preserve that output as a Kaggle dataset or attach it to the training notebook before running training separately.

## Dataset and EDA summary

The supplied data has 68 labeled training examples and 32 unlabeled test examples. Training labels range from 1.0 to 5.0 in half-point steps, with 3.0 the most common score (25 samples). Labels are imbalanced, so validation results on this small set should be interpreted cautiously.

Audio has inconsistent native sample rates and some files with MP4/M4A containers despite their `.wav` extension. The cleaning notebook uses `ffmpeg` as a fallback, converts all clips to mono 16 kHz, and truncates to 30 seconds. The EDA found no exact duplicate for the `audio_160` train/test filename overlap; the recordings differ.

In this sample, basic acoustic statistics overlap across scores. Spearman correlations with the score were modest for peak amplitude (0.321), duration (0.274), and RMS loudness (0.246). They are descriptive only and do not establish predictive value. Grammar scoring needs linguistic information, which motivates the transcript stream. Whisper can normalize or omit disfluencies, so review transcripts before treating them as verbatim speech.

## Run on Kaggle

1. Add the raw dataset to a Kaggle notebook and enable Internet for the initial pretrained model download. Enable a GPU for Whisper and model training when available; CPU remains supported. Audio conversion uses the system `ffmpeg` and `ffprobe` commands (available in Kaggle images).
2. Run `data-cleaning-and-preprocessing.ipynb` top to bottom. Audio review is optional and limited to manually uncommenting one playback example.
3. Preserve or attach the generated `cleaned_dataset` output to the training notebook.
4. Train and evaluate:

```bash
python train.py --clean_dir /kaggle/input/YOUR-CLEANED-DATASET/cleaned_dataset --out_dir /kaggle/working/outputs
python test.py --clean_dir /kaggle/input/YOUR-CLEANED-DATASET/cleaned_dataset --checkpoint /kaggle/working/outputs/best.pt --out /kaggle/working/preds.csv
```

Replace `YOUR-CLEANED-DATASET` with the folder shown in Kaggle's Input panel. If the cleaned data is in the same notebook's working folder, use `/kaggle/working/cleaned_dataset` instead. The training script saves `best.pt`, `last.pt`, and `train_log.csv`. The test script preserves the test CSV row order and writes `sample_id`, `true_score`, and `pred_score` columns.

## Model and training notes

The pretrained wav2vec 2.0 and BERT encoders are frozen. Added layers combine encoder hidden states, model each sequence, apply text-to-audio attention, fuse audio/text/cross-modal vectors, and predict a score constrained to 1–5. Training uses weighted L1 and MSE losses, AdamW parameter groups, warmup plus cosine decay, and validation Pearson correlation and RMSE. Audio gain/noise augmentation is applied only in the training dataset.

## Reproducibility and limitations

The scripts expose seeds, clip length, model IDs, optimizer settings, and batch size as command-line arguments. The dataset is very small and score-imbalanced; a held-out validation set of this size gives noisy metrics. Generated transcripts are ASR output rather than gold transcripts. Model downloads require Internet unless cached locally.

## AI assistance disclosure

Add a public share link to the AI assistance session or an exported session transcript here, as required by the assessment.

