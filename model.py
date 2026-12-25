"""
Arabic ABSA - Production Model Architecture
Strategy: Two-Stage + Ensemble
Stage 1: Aspect Detection (Multi-label classification)
Stage 2: Sentiment Classification per aspect (Multi-class)
Models: MARBERT + CAMeLBERT-Mix + XLM-R ensemble
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel, AutoConfig
from torch.utils.data import Dataset, DataLoader
import numpy as np


# ─────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────

ASPECTS = ['food', 'service', 'price', 'cleanliness', 'delivery',
           'ambiance', 'app_experience', 'general', 'none']

SENTIMENTS = ['positive', 'negative', 'neutral']

ASPECT2IDX = {a: i for i, a in enumerate(ASPECTS)}
IDX2ASPECT = {i: a for i, a in enumerate(ASPECTS)}
SENT2IDX = {s: i for i, s in enumerate(SENTIMENTS)}
IDX2SENT = {i: s for i, s in enumerate(SENTIMENTS)}

# Model configs — use these in priority order
MODEL_CONFIGS = [
    {
        'name': 'MARBERT',
        'hf_path': 'UBC-NLP/MARBERT',           # Best for dialectal Arabic
        'max_len': 256,
        'weight': 0.40,
    },
    {
        'name': 'CAMeLBERT-Mix',
        'hf_path': 'CAMeL-Lab/bert-base-arabic-camelbert-mix',  # MSA + dialect
        'max_len': 256,
        'weight': 0.30,
    },
    {
        'name': 'XLM-R',
        'hf_path': 'xlm-roberta-large',          # Cross-lingual for Franco+EN
        'max_len': 256,
        'weight': 0.30,
    },
]

# Fallback if no GPU: use smaller models
MODEL_CONFIGS_LITE = [
    {
        'name': 'MARBERT',
        'hf_path': 'UBC-NLP/MARBERT',
        'max_len': 128,
        'weight': 0.50,
    },
    {
        'name': 'CAMeLBERT-Mix',
        'hf_path': 'CAMeL-Lab/bert-base-arabic-camelbert-mix',
        'max_len': 128,
        'weight': 0.50,
    },
]


# ─────────────────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────────────────

class ABSADataset(Dataset):
    """
    Dual-head dataset: aspect multi-label + per-aspect sentiment.
    """

    def __init__(self, texts, aspect_labels=None, sentiment_labels=None,
                 tokenizer=None, max_len=256):
        self.texts = texts
        self.aspect_labels = aspect_labels          # List of multi-hot vectors [N, 9]
        self.sentiment_labels = sentiment_labels    # List of dicts {aspect_idx: sent_idx}
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        enc = self.tokenizer(
            text,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        item = {
            'input_ids': enc['input_ids'].squeeze(0),
            'attention_mask': enc['attention_mask'].squeeze(0),
        }
        if 'token_type_ids' in enc:
            item['token_type_ids'] = enc['token_type_ids'].squeeze(0)

        if self.aspect_labels is not None:
            item['aspect_labels'] = torch.tensor(
                self.aspect_labels[idx], dtype=torch.float32
            )

        if self.sentiment_labels is not None:
            # Sentiment matrix: [num_aspects, 3] — -1 where aspect not present
            sent_matrix = torch.full((len(ASPECTS), len(SENTIMENTS)), -1.0)
            for asp_idx, sent_idx in self.sentiment_labels[idx].items():
                sent_matrix[asp_idx][sent_idx] = 1.0
            item['sentiment_labels'] = sent_matrix

        return item


# ─────────────────────────────────────────────────────────────────────
# MODEL ARCHITECTURE
# ─────────────────────────────────────────────────────────────────────

class ABSAModel(nn.Module):
    """
    Joint Aspect Detection + Sentiment Classification model.

    Architecture:
    ┌──────────────────────────┐
    │   BERT Encoder (frozen   │
    │   early layers)          │
    └──────────────┬───────────┘
                   │  [CLS] + mean pooling
                   ▼
    ┌──────────────────────────┐
    │  Shared Representation   │
    │  (Linear + LayerNorm)    │
    └──────┬──────────┬────────┘
           │          │
    ┌──────▼──┐  ┌────▼──────────────────────────┐
    │ Aspect  │  │ Sentiment Head (per aspect)   │
    │ Head    │  │ 9 × Linear(hidden → 3)        │
    │ BCELoss │  │ CrossEntropy (masked)          │
    └─────────┘  └───────────────────────────────┘
    """

    def __init__(self, model_path: str, num_aspects: int = 9,
                 num_sentiments: int = 3, dropout: float = 0.3,
                 freeze_layers: int = 6):
        super().__init__()
        self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(model_path))
        hidden = self.encoder.config.hidden_size

        # Freeze early layers for efficiency
        if freeze_layers > 0:
            self._freeze_layers(freeze_layers)

        self.dropout = nn.Dropout(dropout)

        # Shared projection
        self.shared = nn.Sequential(
            nn.Linear(hidden * 2, hidden),  # CLS + mean pool concat
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Aspect head: multi-label sigmoid
        self.aspect_head = nn.Linear(hidden, num_aspects)

        # Sentiment heads: one per aspect (avoids cross-aspect leakage)
        self.sentiment_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden, 128),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(128, num_sentiments)
            ) for _ in range(num_aspects)
        ])

    def _freeze_layers(self, n: int):
        """Freeze first n transformer layers."""
        modules_to_freeze = []
        if hasattr(self.encoder, 'encoder'):
            layers = self.encoder.encoder.layer
        elif hasattr(self.encoder, 'roberta'):
            layers = self.encoder.roberta.encoder.layer
        else:
            return
        for layer in layers[:n]:
            for param in layer.parameters():
                param.requires_grad = False

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            output_hidden_states=False,
        )
        last_hidden = outputs.last_hidden_state  # [B, L, H]
        cls_repr = last_hidden[:, 0, :]           # [B, H]

        # Mean pooling (masked)
        mask = attention_mask.unsqueeze(-1).float()
        mean_repr = (last_hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)

        combined = torch.cat([cls_repr, mean_repr], dim=-1)  # [B, 2H]
        shared_repr = self.shared(combined)                   # [B, H]
        shared_repr = self.dropout(shared_repr)

        # Aspect logits
        aspect_logits = self.aspect_head(shared_repr)         # [B, 9]

        # Sentiment logits per aspect
        sentiment_logits = torch.stack(
            [head(shared_repr) for head in self.sentiment_heads],
            dim=1
        )  # [B, 9, 3]

        return aspect_logits, sentiment_logits


# ─────────────────────────────────────────────────────────────────────
# LOSS FUNCTIONS
# ─────────────────────────────────────────────────────────────────────

class ABSALoss(nn.Module):
    """
    Combined loss:
    - BCE with logits for aspect detection (multi-label)
    - CrossEntropy for sentiment (only where aspect is present)
    - Class weights to handle imbalance
    """

    def __init__(self, aspect_weights=None, sentiment_weights=None,
                 alpha_aspect=1.0, alpha_sentiment=2.0):
        super().__init__()
        self.alpha_aspect = alpha_aspect
        self.alpha_sentiment = alpha_sentiment

        # Aspect weights: none >> service in frequency, so upweight rare ones
        if aspect_weights is not None:
            aspect_weights = torch.tensor(aspect_weights, dtype=torch.float32)
        self.register_buffer('aspect_weights', aspect_weights)

        # Sentiment: neutral is very rare → upweight
        if sentiment_weights is not None:
            sentiment_weights = torch.tensor(sentiment_weights, dtype=torch.float32)
        self.register_buffer('sentiment_weights', sentiment_weights)

    def forward(self, aspect_logits, sentiment_logits, aspect_labels, sentiment_labels):
        # ── Aspect Loss (BCE multi-label) ──
        if self.aspect_weights is not None:
            bce_pos = self.aspect_weights.to(aspect_logits.device)
        else:
            bce_pos = None
        aspect_loss = F.binary_cross_entropy_with_logits(
            aspect_logits, aspect_labels, pos_weight=bce_pos
        )

        # ── Sentiment Loss (masked CrossEntropy) ──
        B, num_aspects, num_sents = sentiment_logits.shape
        sent_loss = torch.tensor(0.0, device=sentiment_logits.device)
        count = 0

        for asp_idx in range(num_aspects):
            # Find samples where this aspect is present (label == 1)
            mask = aspect_labels[:, asp_idx].bool()
            if not mask.any():
                continue

            # Get sentiment labels for this aspect
            # sentiment_labels[b][asp_idx] contains the target sent idx or -1
            targets = sentiment_labels[mask, asp_idx, :]  # [M, 3]
            # Convert one-hot-ish to class index
            valid = (targets >= 0).any(dim=-1)
            if not valid.any():
                continue

            logits_i = sentiment_logits[mask][valid, asp_idx, :]  # [M', 3]
            targets_i = targets[valid].argmax(dim=-1)             # [M']

            ce = F.cross_entropy(
                logits_i, targets_i,
                weight=self.sentiment_weights.to(sentiment_logits.device) if self.sentiment_weights is not None else None
            )
            sent_loss = sent_loss + ce
            count += 1

        if count > 0:
            sent_loss = sent_loss / count

        total = self.alpha_aspect * aspect_loss + self.alpha_sentiment * sent_loss
        return total, aspect_loss, sent_loss


# ─────────────────────────────────────────────────────────────────────
# CLASS WEIGHTS (calculated from training data)
# ─────────────────────────────────────────────────────────────────────

def compute_aspect_weights(aspect_counts: dict) -> list:
    """
    pos_weight for each aspect = (N - n_pos) / n_pos
    Capped at 10.0 to avoid instability.
    """
    total = sum(aspect_counts.values())
    weights = []
    for aspect in ASPECTS:
        n_pos = aspect_counts.get(aspect, 1)
        w = (total - n_pos) / max(n_pos, 1)
        weights.append(min(w, 10.0))
    return weights


def compute_sentiment_weights(sentiment_counts: dict) -> list:
    """
    Class weights inversely proportional to frequency.
    """
    total = sum(sentiment_counts.values())
    weights = []
    for sent in SENTIMENTS:
        n = sentiment_counts.get(sent, 1)
        w = total / (len(SENTIMENTS) * n)
        weights.append(w)
    return weights


# From our data analysis:
# Aspect counts: service=988, food=454, app_experience=453, ambiance=378,
#                price=354, general=303, cleanliness=185, delivery=161, none=57
# Sentiment: positive=1646, negative=1538, neutral=149
ASPECT_COUNTS_TRAIN = {
    'food': 454, 'service': 988, 'price': 354, 'cleanliness': 185,
    'delivery': 161, 'ambiance': 378, 'app_experience': 453,
    'general': 303, 'none': 57
}
SENTIMENT_COUNTS_TRAIN = {
    'positive': 1646, 'negative': 1538, 'neutral': 149
}

ASPECT_WEIGHTS = compute_aspect_weights(ASPECT_COUNTS_TRAIN)
SENTIMENT_WEIGHTS = compute_sentiment_weights(SENTIMENT_COUNTS_TRAIN)

