import argparse
import json
import math
import os
import random
import time
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import resample_poly
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, BertModel, Wav2Vec2Model

SR = 16000
SCORE_MIN = 1.0
SCORE_MAX = 5.0
N_HEADS = 4


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
            for m in b.rglob("manifest.csv"):
                candidates.append(m.parent)
    for c in candidates:
        if c.exists() and (c / "manifest.csv").exists():
            return c
    raise FileNotFoundError(
        "Could not find manifest.csv. Attach your cleaned_dataset input or set --clean_dir."
    )


def default_out_dir():
    return "/kaggle/working/outputs" if Path("/kaggle/working").exists() else "outputs"


def load_audio(path, max_sec):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != SR and len(y) > 0:
        g = gcd(int(sr), int(SR))
        y = resample_poly(y, SR // g, int(sr) // g).astype(np.float32)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if max_sec is not None:
        y = y[: int(max_sec * SR)]
    return y


def augment(y, rng):
    if len(y) == 0:
        return y
    gain_db = rng.uniform(-6.0, 6.0)
    y = y * (10.0 ** (gain_db / 20.0))
    snr_db = rng.uniform(15.0, 30.0)
    power = float(np.mean(np.square(y, dtype=np.float64))) + 1e-12
    noise_std = math.sqrt(power / (10.0 ** (snr_db / 10.0)))
    noise = rng.standard_normal(len(y)).astype(np.float32) * noise_std
    return (y + noise).astype(np.float32)


class SpeechDataset(Dataset):
    def __init__(self, df, clean_dir, tokenizer, max_audio_sec, text_max_tokens, train, seed, input_norm):
        self.rows = df.reset_index(drop=True)
        self.paths = [str(Path(clean_dir) / p) for p in self.rows["audio_path"]]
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
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        y = load_audio(self.paths[i], self.max_audio_sec)
        if self.train:
            y = augment(y, np.random.default_rng([self.seed, self.epoch, i]))
        if self.input_norm:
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


def _load_hf(cls, model_id):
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
        self.audio = _load_hf(Wav2Vec2Model, audio_model).to(device).eval()
        self.text = _load_hf(BertModel, text_model).to(device).eval()
        for p in list(self.audio.parameters()) + list(self.text.parameters()):
            p.requires_grad_(False)
        self.n_audio_layers = self.audio.config.num_hidden_layers + 1
        self.n_text_layers = self.text.config.num_hidden_layers + 1
        self.audio_dim = self.audio.config.hidden_size
        self.text_dim = self.text.config.hidden_size

    def num_params(self):
        return sum(p.numel() for p in self.audio.parameters()) + sum(p.numel() for p in self.text.parameters())

    @torch.no_grad()
    def encode_audio(self, wave):
        out = self.audio(wave[None].to(self.device), output_hidden_states=True)
        return torch.stack(out.hidden_states, dim=0)[:, 0]

    @torch.no_grad()
    def encode_text(self, ids):
        out = self.text(input_ids=ids[None].to(self.device), output_hidden_states=True)
        return torch.stack(out.hidden_states, dim=0)[:, 0]


def pad_stack(items, device):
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
        audio_h, audio_mask = pad_stack(a_list, device)
        text_h, text_mask = pad_stack(t_list, device)
        return {"audio_h": audio_h, "audio_mask": audio_mask, "text_h": text_h, "text_mask": text_mask}


def masked_mean(x, mask):
    m = mask.unsqueeze(-1).to(x.dtype)
    return (x * m).sum(1) / m.sum(1).clamp(min=1.0)


def masked_max(x, mask):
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
        pooled = torch.cat([masked_mean(seq, mask), masked_max(seq, mask)], dim=-1)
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
        return masked_mean(x, text_mask)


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
        if label_mean is not None:
            frac = min(max((label_mean - SCORE_MIN) / (SCORE_MAX - SCORE_MIN), 0.05), 0.95)
            nn.init.constant_(self.head[-1].bias, math.log(frac / (1.0 - frac)))

    def forward(self, audio_h, audio_mask, text_h, text_mask):
        a, audio_seq = self.audio(audio_h, audio_mask)
        t, text_seq = self.text(text_h, text_mask)
        c = self.cross(text_seq, text_mask, audio_seq, audio_mask)
        fused, _ = self.fusion(a, t, c)
        z = self.head(fused).squeeze(-1)
        return SCORE_MIN + (SCORE_MAX - SCORE_MIN) * torch.sigmoid(z)


def build_param_groups(model, lr_seq, lr_head, weight_decay):
    buckets = {"seq_decay": [], "seq_no_decay": [], "head_decay": [], "head_no_decay": []}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = name.startswith("fusion.") or name.startswith("head.") or "layer_logits" in name
        is_decay = p.ndim >= 2 and "layer_logits" not in name
        key = ("head" if is_head else "seq") + ("_decay" if is_decay else "_no_decay")
        buckets[key].append(p)
    spec = {
        "seq_decay": (lr_seq, weight_decay),
        "seq_no_decay": (lr_seq, 0.0),
        "head_decay": (lr_head, weight_decay),
        "head_no_decay": (lr_head, 0.0),
    }
    groups = [{"name": k, "params": v, "lr": spec[k][0], "weight_decay": spec[k][1]} for k, v in buckets.items()]
    assert all(len(g["params"]) > 0 for g in groups)
    return groups


def make_scheduler(optimizer, total_steps, warmup_steps):
    def fn(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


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


def sanity_check(scorer, feats, loader, audio_cacheable):
    batch = next(iter(loader))
    inputs = feats.batch(batch, audio_cacheable)
    print("sanity check shapes:")
    print("  waves:", [tuple(w.shape) for w in batch["wave"]])
    print(
        "  audio_h:", tuple(inputs["audio_h"].shape),
        "audio_mask:", tuple(inputs["audio_mask"].shape),
        "valid frames:", inputs["audio_mask"].sum(1).tolist(),
    )
    print(
        "  text_h:", tuple(inputs["text_h"].shape),
        "text_mask:", tuple(inputs["text_mask"].shape),
        "valid tokens:", inputs["text_mask"].sum(1).tolist(),
    )
    print("  labels:", batch["label"].tolist())
    scorer.eval()
    with torch.no_grad():
        p = scorer(**inputs)
    assert torch.isfinite(p).all(), "non-finite predictions"
    assert (p >= SCORE_MIN).all() and (p <= SCORE_MAX).all(), "predictions outside 1-5"
    print("  predictions:", [round(v, 3) for v in p.tolist()], "(finite, within 1-5)")


def build_config(args, encoders, label_mean):
    return {
        "audio_model": args.audio_model,
        "text_model": args.text_model,
        "d_model": args.d_model,
        "dropout": args.dropout,
        "max_audio_sec": args.max_audio_sec,
        "text_max_tokens": args.text_max_tokens,
        "input_norm": not args.no_input_norm,
        "sample_rate": SR,
        "score_min": SCORE_MIN,
        "score_max": SCORE_MAX,
        "n_audio_layers": encoders.n_audio_layers,
        "n_text_layers": encoders.n_text_layers,
        "audio_dim": encoders.audio_dim,
        "text_dim": encoders.text_dim,
        "label_mean": label_mean,
    }


def get_args(argv=None):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("-h", "--help", action="help", default=argparse.SUPPRESS)
    p.add_argument("--clean_dir", default=None)
    p.add_argument("--manifest", default=None)
    p.add_argument("--out_dir", default=default_out_dir())
    p.add_argument("--audio_model", default="facebook/wav2vec2-base-960h")
    p.add_argument("--text_model", default="bert-base-uncased")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_audio_sec", type=float, default=30.0)
    p.add_argument("--text_max_tokens", type=int, default=128)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--l1_weight", type=float, default=0.5)
    p.add_argument("--mse_weight", type=float, default=0.5)
    p.add_argument("--lr_seq", type=float, default=1e-4)
    p.add_argument("--lr_head", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_frac", type=float, default=0.1)
    p.add_argument("--clip_norm", type=float, default=1.0)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--no_aug", action="store_true")
    p.add_argument("--no_input_norm", action="store_true")
    p.add_argument("--no_cache", action="store_true")
    p.add_argument("--max_train_samples", type=int, default=0)
    p.add_argument("--max_val_samples", type=int, default=0)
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
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("clean_dir:", clean_dir, "| out_dir:", out_dir, "| device:", device)

    manifest = pd.read_csv(
        manifest_path, keep_default_na=False, na_values=[""], dtype={"transcript": str}
    )
    manifest["transcript"] = manifest["transcript"].fillna("")
    train_df = manifest[manifest["fold"] == "train"]
    val_df = manifest[manifest["fold"] == "val"]
    if args.max_train_samples:
        train_df = train_df.head(args.max_train_samples)
    if args.max_val_samples:
        val_df = val_df.head(args.max_val_samples)
    assert len(train_df) > 0 and len(val_df) > 0, "train or val fold is empty"

    label_mean = float(train_df["label"].mean())
    print("train samples:", len(train_df), "val samples:", len(val_df), "train label mean:", round(label_mean, 4))

    tokenizer = _load_hf(AutoTokenizer, args.text_model)
    mk = lambda df, is_train: SpeechDataset(
        df, clean_dir, tokenizer, args.max_audio_sec, args.text_max_tokens,
        is_train, args.seed, not args.no_input_norm,
    )
    train_ds = mk(train_df, not args.no_aug)
    val_ds = mk(val_df, False)

    gen = torch.Generator()
    gen.manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        collate_fn=collate, generator=gen,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        collate_fn=collate,
    )

    encoders = FrozenEncoders(args.audio_model, args.text_model, device)
    feats = FeatureProvider(encoders, use_cache=not args.no_cache)
    train_audio_cacheable = args.no_aug
    scorer = GrammarScorer(
        encoders.n_audio_layers, encoders.n_text_layers, encoders.audio_dim,
        encoders.text_dim, args.d_model, args.dropout, label_mean,
    ).to(device)

    frozen = encoders.num_params()
    trainable = sum(p.numel() for p in scorer.parameters() if p.requires_grad)
    print(f"frozen parameters: {frozen:,} | trainable parameters: {trainable:,}")
    print(
        "audio cache for train:", "on" if (train_audio_cacheable and not args.no_cache) else "off",
        "| val audio cache:", "off" if args.no_cache else "on",
        "| text cache:", "off" if args.no_cache else "on",
    )

    groups = build_param_groups(scorer, args.lr_seq, args.lr_head, args.weight_decay)
    optimizer = torch.optim.AdamW(groups)
    for g in optimizer.param_groups:
        print(
            f"param group {g['name']:<14} lr={g['lr']:.1e} weight_decay={g['weight_decay']} "
            f"tensors={len(g['params'])} params={sum(p.numel() for p in g['params']):,}"
        )

    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(1, int(args.warmup_frac * total_steps))
    scheduler = make_scheduler(optimizer, total_steps, warmup_steps)
    print(f"total optimizer steps: {total_steps} | warmup steps: {warmup_steps}")

    sanity_check(scorer, feats, val_loader, True)

    trainable_params = [p for p in scorer.parameters() if p.requires_grad]
    best_rmse = float("inf")
    log = []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_ds.set_epoch(epoch)
        scorer.train()
        n = 0
        sum_l1 = sum_mse = sum_total = 0.0
        grad_norms = []
        for batch in train_loader:
            inputs = feats.batch(batch, train_audio_cacheable)
            y = batch["label"].to(device)
            pred = scorer(**inputs)
            l1 = F.l1_loss(pred, y)
            mse = F.mse_loss(pred, y)
            loss = args.l1_weight * l1 + args.mse_weight * mse
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(trainable_params, args.clip_norm)
            optimizer.step()
            scheduler.step()
            bs = len(y)
            n += bs
            sum_l1 += l1.item() * bs
            sum_mse += mse.item() * bs
            sum_total += loss.item() * bs
            grad_norms.append(float(gn))

        _, preds, labels = predict(scorer, val_loader, feats, True)
        v_pearson = pearson(preds, labels)
        v_rmse = rmse(preds, labels)
        row = {
            "epoch": epoch,
            "train_l1": sum_l1 / n,
            "train_mse": sum_mse / n,
            "train_total": sum_total / n,
            "grad_norm": float(np.mean(grad_norms)),
            "val_pearson": v_pearson,
            "val_rmse": v_rmse,
        }
        log.append(row)
        print(
            f"epoch {epoch}/{args.epochs} | L1 {row['train_l1']:.4f} | MSE {row['train_mse']:.4f} | "
            f"total {row['train_total']:.4f} | grad_norm {row['grad_norm']:.3f} | "
            f"val_pearson {v_pearson:.4f} | val_rmse {v_rmse:.4f} | "
            f"lr_seq {optimizer.param_groups[0]['lr']:.2e} lr_head {optimizer.param_groups[2]['lr']:.2e} | "
            f"{time.time() - t0:.0f}s",
            flush=True,
        )

        ckpt = {
            "model_state": scorer.state_dict(),
            "config": build_config(args, encoders, label_mean),
            "args": vars(args),
            "epoch": epoch,
            "val_metrics": row,
        }
        torch.save(ckpt, out_dir / "last.pt")
        if v_rmse < best_rmse:
            best_rmse = v_rmse
            torch.save(ckpt, out_dir / "best.pt")
        pd.DataFrame(log).to_csv(out_dir / "train_log.csv", index=False)

    print("done. best val RMSE:", round(best_rmse, 4), "| checkpoints in", out_dir)


if __name__ == "__main__":
    main()
