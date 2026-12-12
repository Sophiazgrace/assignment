import argparse
import math
import os
import random
import sys
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
from scipy.signal import resample_poly
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, BertModel, Wav2Vec2Model

sys.path.insert(0, ".")
sys.path.insert(0, "/kaggle/working")

SR = 16000
SCORE_MIN = 1.0
SCORE_MAX = 5.0
N_HEADS = 4

try:
    from train_scorer import (
        FeatureProvider,
        FrozenEncoders,
        GrammarScorer,
        SpeechDataset,
        collate,
        pearson,
        predict,
        rmse,
        set_seed,
    )
except ImportError:
    try:
        from train import (
            FeatureProvider,
            FrozenEncoders,
            GrammarScorer,
            SpeechDataset,
            collate,
            pearson,
            predict,
            rmse,
            set_seed,
        )
    except ImportError:
        def set_seed(seed):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        def _resolve_audio(clean_dir, recorded_value):
            raw = Path(str(recorded_value))
            candidates = []
            if raw.is_absolute():
                candidates.append(raw)
            else:
                candidates.append(Path(clean_dir) / raw)
                candidates.append(Path(clean_dir) / "audio" / raw.name)
                candidates.append(Path(clean_dir) / "audio_16k_mono_30s" / raw.name)
            for c in candidates:
                if c.is_file():
                    return str(c)
            raise FileNotFoundError(f"Audio file not found for '{recorded_value}' in {clean_dir}")

        def _load_audio(path, max_sec):
            y, sr = sf.read(path, dtype="float32", always_2d=True)
            y = y.mean(axis=1)
            if sr != SR and len(y) > 0:
                g = gcd(int(sr), int(SR))
                y = resample_poly(y, SR // g, int(sr) // g).astype(np.float32)
            y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            if max_sec is not None:
                y = y[: int(max_sec * SR)]
            return y

        class SpeechDataset(Dataset):
            def __init__(self, df, clean_dir, tokenizer, max_audio_sec, text_max_tokens, train, seed, input_norm):
                self.rows = df.reset_index(drop=True)
                self.paths = [_resolve_audio(clean_dir, p) for p in self.rows["audio_path"]]
                self.uids = self.rows["uid"].tolist()
                texts = self.rows["transcript"].fillna("").astype(str).tolist()
                self.input_ids = tokenizer(texts, truncation=True, max_length=text_max_tokens)["input_ids"]
                if "label" in self.rows.columns:
                    self.labels = pd.to_numeric(self.rows["label"], errors="coerce").to_numpy(dtype=np.float32)
                else:
                    self.labels = np.full(len(self.rows), np.nan, dtype=np.float32)
                self.max_audio_sec = max_audio_sec
                self.train = train
                self.seed = seed
                self.input_norm = input_norm

            def __len__(self):
                return len(self.rows)

            def __getitem__(self, i):
                y = _load_audio(self.paths[i], self.max_audio_sec)
                if self.input_norm and len(y) > 0:
                    y = ((y - y.mean()) / (y.std() + 1e-7)).astype(np.float32)
                return {
                    "uid": self.uids[i],
                    "wave": torch.from_numpy(y),
                    "input_ids": torch.tensor(self.input_ids[i], dtype=torch.long),
                    "label": float(self.labels[i]),
                }

        def collate(batch):
            n = max(len(b["input_ids"]) for b in batch)
            ids = torch.zeros(len(batch), n, dtype=torch.long)
            mask = torch.zeros(len(batch), n, dtype=torch.bool)
            for k, b in enumerate(batch):
                m = len(b["input_ids"])
                ids[k, :m] = b["input_ids"]
                mask[k, :m] = True
            return {
                "uid": [b["uid"] for b in batch],
                "wave": [b["wave"] for b in batch],
                "input_ids": ids,
                "text_mask": mask,
                "label": torch.tensor([b["label"] for b in batch], dtype=torch.float32),
            }

        def _load_hf_model(cls, model_id):
            local_only = os.environ.get("HF_HUB_OFFLINE") == "1" or Path(model_id).exists()
            try:
                return cls.from_pretrained(model_id, local_files_only=local_only)
            except Exception:
                if not local_only:
                    raise
                return cls.from_pretrained(model_id)

        class FrozenEncoders:
            def __init__(self, audio_model, text_model, device):
                self.device = device
                self.audio = _load_hf_model(Wav2Vec2Model, audio_model).to(device).eval()
                self.text = _load_hf_model(BertModel, text_model).to(device).eval()
                for p in list(self.audio.parameters()) + list(self.text.parameters()):
                    p.requires_grad_(False)
                self.n_audio_layers = self.audio.config.num_hidden_layers + 1
                self.n_text_layers = self.text.config.num_hidden_layers + 1
                self.audio_dim = self.audio.config.hidden_size
                self.text_dim = self.text.config.hidden_size

            @torch.no_grad()
            def encode_audio(self, wave):
                out = self.audio(wave[None].to(self.device), output_hidden_states=True)
                return torch.stack(out.hidden_states, dim=0)[:, 0]

            @torch.no_grad()
            def encode_text(self, ids):
                out = self.text(input_ids=ids[None].to(self.device), output_hidden_states=True)
                return torch.stack(out.hidden_states, dim=0)[:, 0]

        def _pad_stack(items, device):
            n_layers, _, dim = items[0].shape
            t_max = max(x.shape[1] for x in items)
            out = torch.zeros(len(items), n_layers, t_max, dim, device=device)
            mask = torch.zeros(len(items), t_max, dtype=torch.bool, device=device)
            for k, x in enumerate(items):
                out[k, :, : x.shape[1]] = x.to(device=device, dtype=torch.float32)
                mask[k, : x.shape[1]] = True
            return out, mask

        class FeatureProvider:
            def __init__(self, encoders, use_cache):
                self.enc = encoders
                self.use_cache = use_cache
                self.audio_cache = {}
                self.text_cache = {}

            def audio(self, uid, wave, cacheable):
                if self.use_cache and cacheable:
                    if uid not in self.audio_cache:
                        self.audio_cache[uid] = self.enc.encode_audio(wave).half().cpu()
                    return self.audio_cache[uid]
                return self.enc.encode_audio(wave)

            def text(self, uid, ids):
                if self.use_cache:
                    if uid not in self.text_cache:
                        self.text_cache[uid] = self.enc.encode_text(ids).half().cpu()
                    return self.text_cache[uid]
                return self.enc.encode_text(ids)

            def batch(self, batch, audio_cacheable):
                device = self.enc.device
                a_list = [self.audio(u, w, audio_cacheable) for u, w in zip(batch["uid"], batch["wave"])]
                t_list = []
                for k, u in enumerate(batch["uid"]):
                    n = int(batch["text_mask"][k].sum())
                    t_list.append(self.text(u, batch["input_ids"][k, :n]))
                audio_h, audio_mask = _pad_stack(a_list, device)
                text_h, text_mask = _pad_stack(t_list, device)
                return {"audio_h": audio_h, "audio_mask": audio_mask, "text_h": text_h, "text_mask": text_mask}

        def _masked_mean(x, mask):
            m = mask.unsqueeze(-1).to(x.dtype)
            return (x * m).sum(1) / m.sum(1).clamp(min=1.0)

        def _masked_max(x, mask):
            return x.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(dim=1).values

        class LayerWeightedSum(nn.Module):
            def __init__(self, n_layers):
                super().__init__()
                self.layer_logits = nn.Parameter(torch.zeros(n_layers))

            def forward(self, h):
                w = torch.softmax(self.layer_logits, dim=0)
                return torch.einsum("l,bltd->btd", w, h)

        class MaskedAttentionPool(nn.Module):
            def __init__(self, d):
                super().__init__()
                self.score = nn.Linear(d, 1)

            def forward(self, x, mask):
                s = self.score(x).squeeze(-1).masked_fill(~mask, float("-inf"))
                w = torch.softmax(s, dim=1)
                return torch.einsum("bt,btd->bd", w, x)

        class AudioStream(nn.Module):
            def __init__(self, n_layers, in_dim, d, dropout):
                super().__init__()
                self.layer_sum = LayerWeightedSum(n_layers)
                self.proj = nn.Linear(in_dim, d)
                self.drop = nn.Dropout(dropout)
                self.encoder = nn.TransformerEncoderLayer(
                    d_model=d, nhead=N_HEADS, dim_feedforward=4 * d, dropout=dropout, batch_first=True
                )
                self.pool = MaskedAttentionPool(d)

            def forward(self, h, mask):
                x = self.drop(self.proj(self.layer_sum(h)))
                x = self.encoder(x, src_key_padding_mask=~mask)
                return self.pool(x, mask), x

        class TextStream(nn.Module):
            def __init__(self, n_layers, in_dim, d, dropout):
                super().__init__()
                self.layer_sum = LayerWeightedSum(n_layers)
                self.proj = nn.Linear(in_dim, d)
                self.drop = nn.Dropout(dropout)
                self.gru = nn.GRU(d, d // 2, batch_first=True, bidirectional=True)
                self.pool_proj = nn.Linear(2 * d, d)

            def forward(self, h, mask):
                x = self.drop(self.proj(self.layer_sum(h)))
                lengths = mask.sum(1).clamp(min=1).cpu()
                packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
                out, _ = self.gru(packed)
                seq, _ = pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
                pooled = torch.cat([_masked_mean(seq, mask), _masked_max(seq, mask)], dim=-1)
                return self.pool_proj(self.drop(pooled)), seq

        class CrossModalAttention(nn.Module):
            def __init__(self, d, dropout):
                super().__init__()
                self.attn = nn.MultiheadAttention(d, N_HEADS, dropout=dropout, batch_first=True)
                self.norm = nn.LayerNorm(d)
                self.drop = nn.Dropout(dropout)

            def forward(self, text_seq, text_mask, audio_seq, audio_mask):
                out, _ = self.attn(text_seq, audio_seq, audio_seq, key_padding_mask=~audio_mask, need_weights=False)
                x = self.norm(text_seq + self.drop(out))
                return _masked_mean(x, text_mask)

        class GatedFusion(nn.Module):
            def __init__(self, d):
                super().__init__()
                self.gate = nn.Linear(3 * d, 3 * d)

            def forward(self, a, t, c):
                b, d = a.shape
                logits = self.gate(torch.cat([a, t, c], dim=-1)).view(b, 3, d)
                w = torch.softmax(logits, dim=1)
                return (w * torch.stack([a, t, c], dim=1)).sum(dim=1), w

        class GrammarScorer(nn.Module):
            def __init__(self, n_audio_layers, n_text_layers, audio_dim, text_dim, d_model, dropout, label_mean=None):
                super().__init__()
                assert d_model % 4 == 0
                self.audio = AudioStream(n_audio_layers, audio_dim, d_model, dropout)
                self.text = TextStream(n_text_layers, text_dim, d_model, dropout)
                self.cross = CrossModalAttention(d_model, dropout)
                self.fusion = GatedFusion(d_model)
                self.head = nn.Sequential(
                    nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 1)
                )
                if label_mean is not None and not np.isnan(label_mean):
                    frac = min(max((label_mean - SCORE_MIN) / (SCORE_MAX - SCORE_MIN), 0.05), 0.95)
                    nn.init.constant_(self.head[-1].bias, math.log(frac / (1.0 - frac)))

            def forward(self, audio_h, audio_mask, text_h, text_mask):
                a, audio_seq = self.audio(audio_h, audio_mask)
                t, text_seq = self.text(text_h, text_mask)
                c = self.cross(text_seq, text_mask, audio_seq, audio_mask)
                fused, _ = self.fusion(a, t, c)
                z = self.head(fused).squeeze(-1)
                return SCORE_MIN + (SCORE_MAX - SCORE_MIN) * torch.sigmoid(z)

        def pearson(p, y):
            if len(p) < 2 or np.std(p) == 0 or np.std(y) == 0:
                return float("nan")
            return float(np.corrcoef(p, y)[0, 1])

        def rmse(p, y):
            return float(np.sqrt(np.mean((p - y) ** 2)))

        @torch.no_grad()
        def predict(scorer, loader, feats, audio_cacheable):
            scorer.eval()
            uids, preds, labels = [], [], []
            for batch in loader:
                inputs = feats.batch(batch, audio_cacheable)
                p = scorer(**inputs)
                uids.extend(batch["uid"])
                preds.append(p.cpu().numpy())
                labels.append(batch["label"].numpy())
            return uids, np.concatenate(preds), np.concatenate(labels)


def find_cleaned_dir(explicit_dir=None):
    if explicit_dir:
        p = Path(explicit_dir)
        if (p / "manifest.csv").exists():
            return p
    candidates = [
        Path("/kaggle/working/cleaned_dataset"),
        Path("./cleaned_dataset"),
    ]
    for base in ("/kaggle/input", "/content"):
        b = Path(base)
        if b.exists():
            for m in sorted(b.rglob("manifest.csv")):
                candidates.append(m.parent)
    for c in candidates:
        if c.exists() and (c / "manifest.csv").exists():
            return c
    raise FileNotFoundError(
        "Could not find manifest.csv. Attach cleaned_dataset or pass --clean_dir."
    )


def find_checkpoint(explicit_ckpt=None):
    if explicit_ckpt:
        p = Path(explicit_ckpt)
        if p.exists():
            return p
        raise FileNotFoundError(f"Checkpoint not found: {explicit_ckpt}")
    candidates = [
        Path("/kaggle/working/outputs/best.pt"),
        Path("outputs/best.pt"),
        Path("/kaggle/working/outputs/last.pt"),
        Path("outputs/last.pt"),
    ]
    for base in ("/kaggle/input", "/content"):
        b = Path(base)
        if b.exists():
            for pt in sorted(b.rglob("best.pt")):
                candidates.append(pt)
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError("Could not find best.pt checkpoint. Pass --checkpoint explicitly.")


def default_out_path():
    return "/kaggle/working/preds.csv" if Path("/kaggle/working").exists() else "preds.csv"


def load_tokenizer(model_id):
    local_only = os.environ.get("HF_HUB_OFFLINE") == "1" or Path(model_id).exists()
    try:
        return AutoTokenizer.from_pretrained(model_id, local_files_only=local_only)
    except Exception:
        if not local_only:
            raise
        return AutoTokenizer.from_pretrained(model_id)


def get_args(argv=None):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("-h", "--help", action="help", default=argparse.SUPPRESS)
    p.add_argument("--clean_dir", default=None)
    p.add_argument("--manifest", default=None)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--split", choices=["test", "val", "train"], default="test")
    p.add_argument("--out", default=default_out_path())
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    args, _ = p.parse_known_args(argv)
    return args


def main(argv=None):
    args = get_args(argv)
    set_seed(args.seed)
    device = torch.device(
        "cuda"
        if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )

    clean_dir = find_cleaned_dir(args.clean_dir)
    manifest_path = Path(args.manifest) if args.manifest else (clean_dir / "manifest.csv")
    ckpt_path = find_checkpoint(args.checkpoint)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    print("loaded", ckpt_path, "| epoch", ckpt.get("epoch", "?"), "| device", device)
    print("config:", cfg)

    manifest = pd.read_csv(
        manifest_path, keep_default_na=False, na_values=[""], dtype={"transcript": str}
    )
    manifest["transcript"] = manifest["transcript"].fillna("")
    df = manifest[manifest["fold"] == args.split]
    if args.split == "test" and "row_order" in df.columns:
        df = df.sort_values("row_order")
    df = df.reset_index(drop=True)
    assert len(df) > 0, f"No rows found for split '{args.split}' in {manifest_path}"
    print("split:", args.split, "| samples:", len(df))

    tokenizer = load_tokenizer(cfg["text_model"])
    ds = SpeechDataset(
        df,
        clean_dir,
        tokenizer,
        cfg["max_audio_sec"],
        cfg["text_max_tokens"],
        train=False,
        seed=args.seed,
        input_norm=cfg["input_norm"],
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate,
    )

    encoders = FrozenEncoders(cfg["audio_model"], cfg["text_model"], device)
    feats = FeatureProvider(encoders, use_cache=False)
    scorer = GrammarScorer(
        cfg["n_audio_layers"],
        cfg["n_text_layers"],
        cfg["audio_dim"],
        cfg["text_dim"],
        cfg["d_model"],
        cfg["dropout"],
        None,
    ).to(device)
    scorer.load_state_dict(ckpt["model_state"])
    scorer.eval()

    uids, preds, labels = predict(scorer, loader, feats, False)
    assert uids == df["uid"].tolist(), "prediction order differs from file order"

    has_labels = not np.isnan(labels).any()
    if has_labels:
        print(
            f"Pearson {pearson(preds, labels):.4f} | RMSE {rmse(preds, labels):.4f} | "
            f"L1 {float(np.mean(np.abs(preds - labels))):.4f} | MSE {float(np.mean((preds - labels) ** 2)):.4f}"
        )
    else:
        print("no labels available for this split: metrics skipped (try --split val for metrics)")

    out = pd.DataFrame({
        "sample_id": df["filename"],
        "true_score": labels if has_labels else np.nan,
        "pred_score": preds,
    })
    out.to_csv(out_path, index=False)
    print("wrote", out_path, "|", len(out), "rows | pred range", float(preds.min()), "-", float(preds.max()))


if __name__ == "__main__":
    main()
