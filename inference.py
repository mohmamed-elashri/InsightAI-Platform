"""
Arabic ABSA - Ensemble Inference + Post-Processing + JSON Output
Production-level inference pipeline for hackathon submission.
"""

import json
import os
import re
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from model import (
    ABSAModel, ABSADataset,
    ASPECTS, SENTIMENTS, ASPECT2IDX, IDX2ASPECT, SENT2IDX, IDX2SENT,
    MODEL_CONFIGS, MODEL_CONFIGS_LITE
)
from cleaning import (
    preprocess_dataframe, get_aspect_keywords_features,
    get_star_rating_prior, ASPECT_KEYWORDS, NEGATION_WORDS
)

import logging
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────
# STAR RATING → ASPECT PRIOR MAPPING (domain knowledge)
# ─────────────────────────────────────────────────────────────────────

# Category → likely aspects (for post-processing boost)
CATEGORY_ASPECT_PRIORS = {
    'مطعم': ['food', 'service', 'price', 'ambiance', 'cleanliness'],
    'كافيه': ['food', 'service', 'price', 'ambiance'],
    'مقهى': ['food', 'service', 'price', 'ambiance'],
    'food_delivery': ['delivery', 'food', 'price', 'app_experience'],
    'ecommerce': ['app_experience', 'delivery', 'price', 'service'],
    'transport': ['service', 'delivery', 'price', 'app_experience'],
    'مستشفى': ['service', 'cleanliness', 'price'],
    'عِيادة أسنان': ['service', 'cleanliness', 'price'],
    'صالون تجميل': ['service', 'price', 'cleanliness', 'ambiance'],
    'صيدلية': ['service', 'price'],
    'فندق': ['service', 'cleanliness', 'ambiance', 'price', 'food'],
    'مركز تسوق': ['ambiance', 'cleanliness', 'price'],
    'real_estate': ['app_experience', 'service', 'price'],
    'entertainment': ['app_experience', 'service', 'price'],
    'travel': ['service', 'price', 'app_experience'],
    'صالة رياضة': ['service', 'cleanliness', 'price'],
}

# Platform → likely primary aspects
PLATFORM_PRIORS = {
    'play_store': ['app_experience'],
    'google_maps': ['food', 'service', 'ambiance', 'cleanliness'],
}

# ─────────────────────────────────────────────────────────────────────
# RULE-BASED POST-PROCESSOR
# ─────────────────────────────────────────────────────────────────────

class RuleBasedPostProcessor:
    """
    Applies domain rules AFTER model prediction to fix systematic errors.
    This is where you win extra F1 points on the leaderboard.
    """

    def __init__(self, confidence_threshold: float = 0.35):
        self.threshold = confidence_threshold

    def process(self, review_text: str, clean_text: str, star_rating,
                business_category: str, platform: str,
                pred_aspects: list, pred_sentiments: dict,
                asp_probs: np.ndarray, sent_probs: np.ndarray) -> tuple:
        """
        Returns corrected (aspects, sentiments) after rule application.
        """
        pred_aspects = pred_aspects.copy()
        pred_sentiments = pred_sentiments.copy()

        # ── Rule 1: Very short text → likely 'general' ──
        if len(str(clean_text).split()) <= 3:
            if sum(pred_aspects) == 0 or (sum(pred_aspects) == 1 and
               pred_aspects[ASPECT2IDX.get('none', 8)] == 1):
                pred_aspects = [0] * len(ASPECTS)
                pred_aspects[ASPECT2IDX['general']] = 1
                star_prior = get_star_rating_prior(star_rating)
                pred_sentiments = {ASPECT2IDX['general']: SENT2IDX[star_prior]}
                return pred_aspects, pred_sentiments

        # ── Rule 2: Star rating strong signal ──
        star_sentiment = get_star_rating_prior(star_rating)
        if star_rating in [1, 2]:
            # Strong negative signal — flip neutral → negative for high-prob aspects
            for asp_idx, sent_idx in list(pred_sentiments.items()):
                if IDX2SENT[sent_idx] == 'neutral' and asp_probs[asp_idx] > 0.6:
                    pred_sentiments[asp_idx] = SENT2IDX['negative']

        elif star_rating == 5:
            # Strong positive — flip neutral → positive for high-conf aspects
            for asp_idx, sent_idx in list(pred_sentiments.items()):
                if IDX2SENT[sent_idx] == 'neutral' and asp_probs[asp_idx] > 0.6:
                    pred_sentiments[asp_idx] = SENT2IDX['positive']

        # ── Rule 3: Keyword boosting ──
        # If keyword strongly present but model missed it, add with star-prior sentiment
        kw_features = get_aspect_keywords_features(clean_text)
        for asp_name, asp_idx in ASPECT2IDX.items():
            if kw_features.get(f'has_{asp_name}_kw', 0) == 1:
                if pred_aspects[asp_idx] == 0 and asp_probs[asp_idx] > (self.threshold - 0.05):
                    pred_aspects[asp_idx] = 1
                    pred_sentiments[asp_idx] = SENT2IDX[star_sentiment]

        # ── Rule 4: Negation correction ──
        text_lower = str(clean_text).lower()
        for asp_idx, sent_idx in list(pred_sentiments.items()):
            asp_name = IDX2ASPECT[asp_idx]
            # Check keywords for this aspect
            for kw in ASPECT_KEYWORDS.get(asp_name, []):
                if kw in text_lower:
                    if _has_negation_near_keyword(text_lower, kw):
                        # Flip positive → negative, keep negative
                        if IDX2SENT[sent_idx] == 'positive':
                            pred_sentiments[asp_idx] = SENT2IDX['negative']

        # ── Rule 5: Platform-based aspect enforcement ──
        if platform == 'play_store':
            # App reviews should almost always have app_experience
            if ASPECT2IDX['app_experience'] not in pred_sentiments:
                if asp_probs[ASPECT2IDX['app_experience']] > 0.25:
                    pred_aspects[ASPECT2IDX['app_experience']] = 1
                    pred_sentiments[ASPECT2IDX['app_experience']] = SENT2IDX[star_sentiment]

        # ── Rule 6: 'none' conflict resolution ──
        # If 'none' is predicted with other real aspects, remove 'none'
        none_idx = ASPECT2IDX['none']
        if pred_aspects[none_idx] == 1 and sum(pred_aspects) > 1:
            pred_aspects[none_idx] = 0
            pred_sentiments.pop(none_idx, None)

        # ── Rule 7: If nothing at all predicted, use 'general' ──
        if sum(pred_aspects) == 0:
            pred_aspects[ASPECT2IDX['general']] = 1
            pred_sentiments[ASPECT2IDX['general']] = SENT2IDX[star_sentiment]

        return pred_aspects, pred_sentiments


def _has_negation_near_keyword(text: str, keyword: str, window: int = 4) -> bool:
    tokens = text.split()
    for i, tok in enumerate(tokens):
        if keyword in tok:
            start = max(0, i - window)
            end = min(len(tokens), i + window + 1)
            context = tokens[start:end]
            for neg in NEGATION_WORDS:
                if neg in context or any(neg in t for t in context):
                    return True
    return False


# ─────────────────────────────────────────────────────────────────────
# ENSEMBLE INFERENCE
# ─────────────────────────────────────────────────────────────────────

class EnsembleInference:
    """
    Loads multiple trained models and ensembles predictions via
    weighted probability averaging.
    """

    def __init__(self, model_configs: list, checkpoint_dir: str,
                 device: str = None, threshold: float = 0.45):
        self.model_configs = model_configs
        self.checkpoint_dir = checkpoint_dir
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.threshold = threshold
        self.models = []
        self.tokenizers = []
        self.weights = []
        self.post_processor = RuleBasedPostProcessor(threshold)

    def load_models(self):
        """Load all models from checkpoint dir."""
        for cfg in self.model_configs:
            ckpt_path = os.path.join(self.checkpoint_dir, f"{cfg['name']}_best.pt")
            if not os.path.exists(ckpt_path):
                logger.warning(f"Checkpoint not found: {ckpt_path} — skipping")
                continue

            tokenizer = AutoTokenizer.from_pretrained(cfg['hf_path'])
            model = ABSAModel(
                model_path=cfg['hf_path'],
                num_aspects=len(ASPECTS),
                num_sentiments=len(SENTIMENTS),
                dropout=0.1,  # Lower dropout at inference
                freeze_layers=0,
            ).to(self.device)
            model.load_state_dict(torch.load(ckpt_path, map_location=self.device))
            model.eval()

            self.models.append(model)
            self.tokenizers.append(tokenizer)
            self.weights.append(cfg['weight'])
            logger.info(f"Loaded: {cfg['name']} (weight={cfg['weight']})")

        # Normalize weights
        total_w = sum(self.weights)
        self.weights = [w / total_w for w in self.weights]

    def predict_batch(self, texts: list, max_len: int = 256) -> tuple:
        """Returns (asp_probs, sent_probs) averaged across models."""
        all_asp_probs = []
        all_sent_probs = []

        for model, tokenizer, weight in zip(self.models, self.tokenizers, self.weights):
            enc = tokenizer(
                texts,
                max_length=max_len,
                padding=True,
                truncation=True,
                return_tensors='pt'
            )
            input_ids = enc['input_ids'].to(self.device)
            attention_mask = enc['attention_mask'].to(self.device)
            token_type_ids = enc.get('token_type_ids')
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(self.device)

            with torch.no_grad():
                asp_logits, sent_logits = model(input_ids, attention_mask, token_type_ids)
                asp_probs = torch.sigmoid(asp_logits).cpu().numpy()   # [B, 9]
                sent_probs = torch.softmax(sent_logits, dim=-1).cpu().numpy()  # [B, 9, 3]

            all_asp_probs.append(asp_probs * weight)
            all_sent_probs.append(sent_probs * weight)

        # Weighted average
        avg_asp = np.sum(all_asp_probs, axis=0)
        avg_sent = np.sum(all_sent_probs, axis=0)
        return avg_asp, avg_sent

    def predict_dataframe(self, df: pd.DataFrame, batch_size: int = 32) -> list:
        """
        Run full inference on a dataframe.
        Returns list of dicts in submission format.
        """
        results = []
        texts = df['clean_text'].tolist()

        for start in range(0, len(df), batch_size):
            end = min(start + batch_size, len(df))
            batch_texts = texts[start:end]
            batch_rows = df.iloc[start:end]

            avg_asp, avg_sent = self.predict_batch(batch_texts)

            for i, (_, row) in enumerate(batch_rows.iterrows()):
                asp_probs = avg_asp[i]    # [9]
                sent_probs = avg_sent[i]  # [9, 3]

                # Threshold
                pred_asp = (asp_probs > self.threshold).astype(int).tolist()
                if sum(pred_asp) == 0:
                    pred_asp[int(np.argmax(asp_probs))] = 1

                pred_sent = {}
                for asp_idx in range(len(ASPECTS)):
                    if pred_asp[asp_idx] == 1:
                        pred_sent[asp_idx] = int(np.argmax(sent_probs[asp_idx]))

                # Post-processing
                pred_asp, pred_sent = self.post_processor.process(
                    review_text=str(row.get('review_text', '')),
                    clean_text=str(row.get('clean_text', '')),
                    star_rating=row.get('star_rating', 3),
                    business_category=str(row.get('business_category', '')),
                    platform=str(row.get('platform', '')),
                    pred_aspects=pred_asp,
                    pred_sentiments=pred_sent,
                    asp_probs=asp_probs,
                    sent_probs=sent_probs,
                )

                # Build output
                aspects_out = [IDX2ASPECT[idx] for idx, v in enumerate(pred_asp) if v == 1]
                sentiments_out = {
                    IDX2ASPECT[asp_idx]: IDX2SENT[sent_idx]
                    for asp_idx, sent_idx in pred_sent.items()
                }

                results.append({
                    'review_id': int(row['review_id']),
                    'aspects': aspects_out,
                    'aspect_sentiments': sentiments_out,
                })

        return results


# ─────────────────────────────────────────────────────────────────────
# SINGLE BEST MODEL INFERENCE (submission-safe)
# ─────────────────────────────────────────────────────────────────────

def _read_json_if_exists(path: str):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def find_best_single_checkpoint(checkpoint_dir: str, model_configs: list):
    """
    Pick the best single checkpoint based on saved training metadata.
    Falls back to the first available checkpoint if metadata is missing.
    """
    best = None
    for cfg in model_configs:
        ckpt_path = os.path.join(checkpoint_dir, f"{cfg['name']}_best.pt")
        meta_path = os.path.join(checkpoint_dir, f"{cfg['name']}_best.json")
        if not os.path.exists(ckpt_path):
            continue
        meta = _read_json_if_exists(meta_path) or {}
        score = float(meta.get("best_joint_micro_f1_at_best_threshold", meta.get("best_joint_micro_f1_at_0.50", -1.0)))
        threshold = float(meta.get("best_threshold", 0.45))
        record = {
            "cfg": cfg,
            "ckpt_path": ckpt_path,
            "meta_path": meta_path,
            "score": score,
            "threshold": threshold,
        }
        if best is None or record["score"] > best["score"]:
            best = record

    if best is None:
        raise RuntimeError("No checkpoints found. Train at least one model first.")
    return best


class SingleModelInference:
    def __init__(self, cfg: dict, ckpt_path: str, threshold: float,
                 device: str = None):
        self.cfg = cfg
        self.ckpt_path = ckpt_path
        self.threshold = float(threshold)
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.post_processor = RuleBasedPostProcessor(self.threshold)
        self.model = None
        self.tokenizer = None

    def load(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg['hf_path'])
        self.model = ABSAModel(
            model_path=self.cfg['hf_path'],
            num_aspects=len(ASPECTS),
            num_sentiments=len(SENTIMENTS),
            dropout=0.1,
            freeze_layers=0,
        ).to(self.device)
        self.model.load_state_dict(torch.load(self.ckpt_path, weights_only=True, map_location=self.device, mmap=True))
        self.model.eval()

    def predict_batch(self, texts: list, max_len: int = 256):
        enc = self.tokenizer(
            texts,
            max_length=max_len,
            padding=True,
            truncation=True,
            return_tensors='pt'
        )
        input_ids = enc['input_ids'].to(self.device)
        attention_mask = enc['attention_mask'].to(self.device)
        token_type_ids = enc.get('token_type_ids')
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(self.device)

        with torch.no_grad():
            asp_logits, sent_logits = self.model(input_ids, attention_mask, token_type_ids)
            asp_probs = torch.sigmoid(asp_logits).cpu().numpy()
            sent_probs = torch.softmax(sent_logits, dim=-1).cpu().numpy()
        return asp_probs, sent_probs

    def predict_dataframe(self, df: pd.DataFrame, batch_size: int = 32) -> list:
        results = []
        texts = df['clean_text'].tolist()

        for start in range(0, len(df), batch_size):
            end = min(start + batch_size, len(df))
            batch_texts = texts[start:end]
            batch_rows = df.iloc[start:end]

            asp_probs_batch, sent_probs_batch = self.predict_batch(
                batch_texts,
                max_len=int(self.cfg.get('max_len', 256))
            )

            for i, (_, row) in enumerate(batch_rows.iterrows()):
                asp_probs = asp_probs_batch[i]
                sent_probs = sent_probs_batch[i]

                pred_asp = (asp_probs > self.threshold).astype(int).tolist()
                if sum(pred_asp) == 0:
                    pred_asp[int(np.argmax(asp_probs))] = 1

                pred_sent = {}
                for asp_idx in range(len(ASPECTS)):
                    if pred_asp[asp_idx] == 1:
                        pred_sent[asp_idx] = int(np.argmax(sent_probs[asp_idx]))

                pred_asp, pred_sent = self.post_processor.process(
                    review_text=str(row.get('review_text', '')),
                    clean_text=str(row.get('clean_text', '')),
                    star_rating=row.get('star_rating', 3),
                    business_category=str(row.get('business_category', '')),
                    platform=str(row.get('platform', '')),
                    pred_aspects=pred_asp,
                    pred_sentiments=pred_sent,
                    asp_probs=asp_probs,
                    sent_probs=sent_probs,
                )

                aspects_out = [IDX2ASPECT[idx] for idx, v in enumerate(pred_asp) if v == 1]
                sentiments_out = {IDX2ASPECT[k]: IDX2SENT[v] for k, v in pred_sent.items()}

                results.append({
                    'review_id': int(row['review_id']),
                    'aspects': aspects_out,
                    'aspect_sentiments': sentiments_out,
                })

        return results


def run_best_single_model_inference(df: pd.DataFrame, checkpoint_dir: str,
                                   batch_size: int = 32, model_configs=None) -> list:
    """
    Submission-safe inference: picks best checkpoint (by saved val Micro-F1 metadata),
    loads ONE model, and predicts the whole dataframe.
    """
    df = preprocess_dataframe(df) if 'clean_text' not in df.columns else df.copy()

    configs = model_configs or MODEL_CONFIGS
    best = find_best_single_checkpoint(checkpoint_dir, configs)

    logger.info(
        f"Using single best model: {best['cfg']['name']} | "
        f"threshold={best['threshold']:.2f} | score={best['score']:.4f}"
    )

    runner = SingleModelInference(
        cfg=best['cfg'],
        ckpt_path=best['ckpt_path'],
        threshold=best['threshold'],
    )
    runner.load()
    return runner.predict_dataframe(df, batch_size=batch_size)


# ─────────────────────────────────────────────────────────────────────
# PSEUDO-LABELING FOR UNLABELED DATA
# ─────────────────────────────────────────────────────────────────────

def generate_pseudo_labels(ensemble: EnsembleInference, unlabeled_df: pd.DataFrame,
                            confidence_threshold: float = 0.90,
                            batch_size: int = 32) -> pd.DataFrame:
    """
    Generate high-confidence pseudo-labels from unlabeled data.
    Only samples where model is very confident are added to training.
    This can boost F1 by +2-5% if done right.
    """
    texts = unlabeled_df['clean_text'].tolist()
    pseudo_records = []

    for start in range(0, len(unlabeled_df), batch_size):
        end = min(start + batch_size, len(unlabeled_df))
        batch_texts = texts[start:end]
        batch_rows = unlabeled_df.iloc[start:end]

        avg_asp, avg_sent = ensemble.predict_batch(batch_texts)

        for i, (_, row) in enumerate(batch_rows.iterrows()):
            asp_probs = avg_asp[i]
            sent_probs = avg_sent[i]

            # Only use samples where model is VERY confident (>=0.9)
            max_asp_prob = float(asp_probs.max())
            if max_asp_prob < confidence_threshold:
                continue

            # Select aspects only if they themselves are confident.
            pred_asp = (asp_probs >= confidence_threshold).astype(int).tolist()
            if sum(pred_asp) == 0:
                # Fallback: allow the top aspect only if it's above threshold already
                best_idx = int(np.argmax(asp_probs))
                pred_asp[best_idx] = 1

            all_sent_confident = True
            for asp_idx in range(len(ASPECTS)):
                if pred_asp[asp_idx] == 1:
                    if float(sent_probs[asp_idx].max()) < confidence_threshold:
                        all_sent_confident = False
                        break

            if not all_sent_confident:
                continue

            # Remove noisy pseudo-labels: never mix 'none' with real aspects
            none_idx = ASPECT2IDX['none']
            if pred_asp[none_idx] == 1 and sum(pred_asp) > 1:
                continue

            # Build pseudo-label
            aspects_out = [IDX2ASPECT[idx] for idx, v in enumerate(pred_asp) if v == 1]
            sentiments_out = {
                IDX2ASPECT[asp_idx]: IDX2SENT[int(np.argmax(sent_probs[asp_idx]))]
                for asp_idx in range(len(ASPECTS)) if pred_asp[asp_idx] == 1
            }

            pseudo_records.append({
                'review_id': row['review_id'],
                'review_text': row['review_text'],
                'clean_text': row.get('clean_text', row['review_text']),
                'star_rating': row['star_rating'],
                'date': row.get('date', ''),
                'business_name': row.get('business_name', ''),
                'business_category': row.get('business_category', ''),
                'platform': row.get('platform', ''),
                'aspects': json.dumps(aspects_out, ensure_ascii=False),
                'aspect_sentiments': json.dumps(sentiments_out, ensure_ascii=False),
            })

    pseudo_df = pd.DataFrame(pseudo_records)
    logger.info(f"Generated {len(pseudo_df)} high-confidence pseudo-labels "
                f"from {len(unlabeled_df)} unlabeled samples "
                f"({len(pseudo_df)/len(unlabeled_df)*100:.1f}%)")
    return pseudo_df


# ─────────────────────────────────────────────────────────────────────
# JSON OUTPUT BUILDER
# ─────────────────────────────────────────────────────────────────────

def build_submission_json(predictions: list, output_path: str = 'submission.json'):
    """
    Build submission JSON with exact required schema.
    Schema: list of {review_id, aspects: [...], aspect_sentiments: {...}}
    """
    # Validate each prediction
    valid_aspects = set(
        ['food', 'service', 'price', 'cleanliness', 'delivery',
         'ambiance', 'app_experience', 'general', 'none']
    )
    valid_sentiments = {'positive', 'negative', 'neutral'}

    clean_preds = []
    for pred in predictions:
        if 'review_id' not in pred:
            raise ValueError(f"Missing review_id in prediction: {pred}")
        review_id = int(pred['review_id'])

        aspects = [a for a in pred.get('aspects', []) if a in valid_aspects]
        # De-duplicate while preserving order
        seen = set()
        aspects = [a for a in aspects if not (a in seen or seen.add(a))]
        sentiments = {
            k: v for k, v in pred['aspect_sentiments'].items()
            if k in valid_aspects and v in valid_sentiments
        }

        # Guarantee consistency: every aspect has a sentiment
        for asp in aspects:
            if asp not in sentiments:
                sentiments[asp] = 'neutral'

        # Remove sentiments for aspects not in the list
        sentiments = {k: v for k, v in sentiments.items() if k in aspects}

        # Final safety: at least one aspect
        if not aspects:
            aspects = ['general']
            sentiments = {'general': 'neutral'}

        clean_preds.append({
            'review_id': review_id,
            'aspects': aspects,
            'aspect_sentiments': sentiments,
        })

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(clean_preds, f, ensure_ascii=False, indent=2)

    logger.info(f"Saved {len(clean_preds)} predictions → {output_path}")
    return clean_preds


# ─────────────────────────────────────────────────────────────────────
# MAIN INFERENCE RUNNER
# ─────────────────────────────────────────────────────────────────────

def run_inference(unlabeled_path: str, checkpoint_dir: str,
                  output_path: str = 'submission.json',
                  batch_size: int = 32, threshold: float = 0.45):
    import pandas as pd
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Load and clean data
    df = pd.read_excel(unlabeled_path)
    df = preprocess_dataframe(df)

    # Load ensemble
    ensemble = EnsembleInference(
        model_configs=MODEL_CONFIGS,
        checkpoint_dir=checkpoint_dir,
        device=device,
        threshold=threshold,
    )
    ensemble.load_models()

    if not ensemble.models:
        raise RuntimeError("No models loaded! Check checkpoint directory.")

    # Predict
    predictions = ensemble.predict_dataframe(df, batch_size=batch_size)

    # Save
    build_submission_json(predictions, output_path)
    return predictions

