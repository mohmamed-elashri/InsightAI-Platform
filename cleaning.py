"""
Arabic ABSA - Production Data Cleaning Pipeline
Handles: Franco-Arabic, Emojis, Chinese chars, elongation, noise, mixed-lang
"""

import re
import unicodedata
from emoji import demojize

# ─────────────────────────────────────────────
# Franco-Arabic / Arabizi transliteration map
# ─────────────────────────────────────────────
FRANCO_MAP = {
    r'\b2\b': 'أ', r'2a': 'أ', r'2e': 'إ', r'2': 'أ',
    r'\b3\b': 'ع', r'3a': 'عا', r'3': 'ع',
    r'\b5\b': 'خ', r'5a': 'خا', r'5': 'خ',
    r'\b6\b': 'ط', r'6a': 'طا', r'6': 'ط',
    r'\b7\b': 'ح', r'7a': 'حا', r'7': 'ح',
    r'\b8\b': 'غ', r'8': 'غ',
    r'\b9\b': 'ق', r'9a': 'قا', r'9': 'ق',
    r'sh': 'ش', r'kh': 'خ', r'gh': 'غ', r'th': 'ث',
    r'\bel\b': 'ال', r'\bal\b': 'ال',
    r'\bw\b': 'و', r'\bf\b': 'ف', r'\bb\b': 'ب',
    r'\bana\b': 'أنا', r'\benta\b': 'أنت', r'\benty\b': 'أنتِ',
    r'\bmesh\b': 'مش', r'\bmsh\b': 'مش', r'\bmsh\b': 'مش',
    r'\bkwys\b': 'كويس', r'\bkwis\b': 'كويس',
    r'\btamam\b': 'تمام', r'\btmam\b': 'تمام',
    r'\bzft\b': 'زفت', r'\bwahsh\b': 'وحش',
    r'\bktyr\b': 'كتير', r'\bkter\b': 'كتير',
    r'\bgedan\b': 'جداً', r'\bjdan\b': 'جداً',
    r'\bmumtaz\b': 'ممتاز', r'\b3ashan\b': 'عشان',
    r'\bbaad\b': 'بعد', r'\bba3d\b': 'بعد',
    r'\bakl\b': 'أكل', r'\bokl\b': 'أكل',
    r'\bservice\b': 'خدمة', r'\bprice\b': 'سعر',
    r'\bdelivery\b': 'توصيل', r'\bfood\b': 'طعام',
    r'\bclean\b': 'نظيف', r'\bnazef\b': 'نظيف',
    r'\bkwayis\b': 'كويس', r'\bkwayes\b': 'كويس',
    r'\bsaye2\b': 'سيء', r'\bsye2\b': 'سيء',
}

# Domain-specific aspect keywords → for feature engineering
ASPECT_KEYWORDS = {
    'food': [
        'أكل', 'طعام', 'وجبة', 'طبق', 'مأكولات', 'طعمه', 'نكهة', 'لذيذ', 'تحفة',
        'فطور', 'غداء', 'عشاء', 'منيو', 'قائمة', 'سندوتش', 'بيتزا', 'برجر', 'كشري',
        'food', 'meal', 'dish', 'taste', 'delicious', 'yummy', 'menu', 'portion',
        'كريب', 'فطير', 'وجبات', 'مشروبات', 'قهوة', 'حلويات', 'كيك', 'عصير'
    ],
    'service': [
        'خدمة', 'موظف', 'طاقم', 'نادل', 'تعامل', 'استقبال', 'احترافية', 'كادر',
        'دكتور', 'ممرض', 'موظفين', 'staff', 'service', 'waiter', 'employee',
        'تجاوب', 'اهتمام', 'مساعدة', 'معاملة', 'رد', 'خدمه', 'الستاف'
    ],
    'price': [
        'سعر', 'أسعار', 'غالي', 'رخيص', 'مبالغ', 'تكلفة', 'ثمن', 'حساب', 'فاتورة',
        'price', 'expensive', 'cheap', 'overpriced', 'costly', 'affordable', 'budget',
        'بالغلا', 'مكلف', 'اقتصادي', 'يستاهل', 'مش يستاهل', 'بفلوس'
    ],
    'cleanliness': [
        'نظافة', 'نظيف', 'وسخ', 'قذر', 'نضافة', 'صحة', 'نظيفة', 'نضيف',
        'clean', 'dirty', 'hygiene', 'cleanliness', 'filthy', 'spotless',
        'طاهر', 'معقم', 'نظافه'
    ],
    'delivery': [
        'توصيل', 'دليفري', 'شحن', 'وقت', 'تأخر', 'متأخر', 'سرعة', 'سريع',
        'delivery', 'shipping', 'late', 'fast', 'slow', 'delayed', 'arrived',
        'مندوب', 'كوريير', 'التوصيل', 'الدليفري'
    ],
    'ambiance': [
        'مكان', 'ديكور', 'جو', 'أجواء', 'تصميم', 'فضاء', 'ضيق', 'واسع', 'جميل',
        'ambiance', 'atmosphere', 'decor', 'vibe', 'cozy', 'place', 'environment',
        'قعدة', 'إضاءة', 'مريح', 'راحة', 'هدوء', 'ضوضاء', 'موسيقى', 'الجو'
    ],
    'app_experience': [
        'تطبيق', 'app', 'واجهة', 'تصميم التطبيق', 'سهل', 'صعب', 'بطيء', 'سريع',
        'crash', 'يتعطل', 'خطأ', 'error', 'update', 'تحديث', 'ميزة', 'feature',
        'بحث', 'دفع', 'payment', 'تسجيل', 'login', 'واجهه', 'الاب', 'التطبيق'
    ],
}

NEGATION_WORDS = {
    'مش', 'مو', 'ما', 'لا', 'لم', 'ليس', 'غير', 'مب', 'مو', 'مش', 'مفيش',
    'مش هيكون', 'ماش', 'not', 'no', "n't", 'never', 'لا يوجد', 'مش مستاهل'
}

INTENSIFIER_WORDS = {
    'جداً', 'جدا', 'جدًا', 'أوي', 'اوي', 'كتير', 'very', 'too', 'so', 'super',
    'جداً جداً', 'للغاية', 'بشكل كبير', 'خالص', 'تماماً', 'تمامًا',
    'أكثر من', 'فوق', 'تحفة', 'روعة', 'عظيم', 'رهيب'
}


def remove_urls(text: str) -> str:
    return re.sub(r'http\S+|www\.\S+', ' ', text)


def remove_mentions_hashtags(text: str) -> str:
    # Keep the token but drop @/# to avoid deleting useful aspect words.
    # Example: "#النظافة" -> "النظافة"
    text = re.sub(r'@(\w+)', r'\1', text)
    text = re.sub(r'#(\w+)', r'\1', text)
    return text


def remove_non_arabic_non_latin(text: str) -> str:
    """Remove Chinese, Korean, Japanese, and other non-relevant scripts."""
    cleaned = re.sub(r'[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u0400-\u04ff]', ' ', text)
    return cleaned


def demojize_text(text: str) -> str:
    """Convert emojis to text descriptions, then extract sentiment hint."""
    try:
        converted = demojize(text, language='ar')
        converted = re.sub(r':[\w_]+:', ' EMOJI ', converted)
        return converted
    except Exception:
        return re.sub(r'[^\u0600-\u06FF\u0020-\u007E\u00A0-\u00FF\n]', ' EMOJI ', text)


def normalize_elongation(text: str) -> str:
    """Reduce elongated chars: التوصيللللل → التوصيل, جداااا → جدا"""
    # Keep at most 1 repetition to better collapse "جمييييل" -> "جميل"
    return re.sub(r'(.)\1{2,}', r'\1', text)


def normalize_arabic(text: str) -> str:
    """Normalize Arabic letters."""
    text = re.sub(r'[أإآ]', 'ا', text)
    text = re.sub(r'ة', 'ه', text)
    text = re.sub(r'ى', 'ي', text)
    text = re.sub(r'ؤ', 'و', text)
    text = re.sub(r'ئ', 'ي', text)
    # Remove tashkeel (diacritics)
    text = re.sub(r'[\u064B-\u065F\u0670]', '', text)
    # Remove tatweel
    text = re.sub(r'\u0640', '', text)
    return text


def translate_franco_to_arabic(text: str) -> str:
    """Basic Franco-Arabic to Arabic conversion."""
    text_lower = text.lower()
    for pattern, replacement in FRANCO_MAP.items():
        text_lower = re.sub(pattern, replacement, text_lower, flags=re.IGNORECASE)
    return text_lower


def normalize_whitespace(text: str) -> str:
    return re.sub(r'\s+', ' ', text).strip()


def remove_noise_symbols(text: str) -> str:
    """
    Remove noisy symbols while keeping Arabic/Latin letters, digits, and common punctuation.
    """
    # Replace underscores with space (common in Arabizi / usernames)
    text = text.replace('_', ' ')
    # Drop most symbols, keep Arabic/Latin/digits/space and a small punctuation set.
    text = re.sub(r"[^\u0600-\u06FFa-zA-Z0-9\s\.\,\!\?\-]", " ", text)
    return normalize_whitespace(text)


def normalize_punctuation(text: str) -> str:
    """Reduce repeated punctuation: ????? → ? !!!!!! → !!"""
    text = re.sub(r'([!?.]){2,}', r'\1\1', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def extract_emoji_sentiment(text: str) -> str:
    """Detect emoji polarity and append as text token."""
    positive_emojis = ['❤', '💙', '💚', '💛', '🧡', '💜', '🖤', '🤍', '😍', '😊',
                       '😁', '😄', '🥰', '👍', '👌', '🔥', '✨', '🌟', '⭐', '💯',
                       '🎉', '🏆', '💪', '🙏', '😋', '🤩', '😻', '💕', '🥳']
    negative_emojis = ['😡', '😤', '🤬', '😠', '👎', '💔', '😞', '😔', '😢', '😭',
                       '🤢', '🤮', '😱', '😣', '😖', '🙁', '☹', '💀', '🖕']
    neutral_emojis = ['😐', '😑', '🤔', '😶', '🫤', '😒']

    sentiment_tokens = []
    for ch in text:
        if ch in positive_emojis:
            sentiment_tokens.append('EMOJI_POSITIVE')
        elif ch in negative_emojis:
            sentiment_tokens.append('EMOJI_NEGATIVE')
        elif ch in neutral_emojis:
            sentiment_tokens.append('EMOJI_NEUTRAL')
    return ' '.join(set(sentiment_tokens))


def clean_text(text: str, normalize_ar: bool = True) -> str:
    """
    Full cleaning pipeline.
    Returns cleaned text suitable for transformer input.
    """
    if not isinstance(text, str) or not text.strip():
        return ''

    emoji_hints = extract_emoji_sentiment(text)
    text = remove_urls(text)
    text = remove_mentions_hashtags(text)
    text = remove_non_arabic_non_latin(text)
    text = normalize_elongation(text)
    text = normalize_punctuation(text)
    # Franco/Arabizi normalization BEFORE demojize/Arabic normalization.
    text = translate_franco_to_arabic(text)
    text = remove_noise_symbols(text)

    # Keep emojis as text tokens appended
    text = demojize_text(text)

    if normalize_ar:
        text = normalize_arabic(text)

    if emoji_hints:
        text = text + ' ' + emoji_hints

    return normalize_whitespace(text)


def get_aspect_keywords_features(text: str) -> dict:
    """
    Returns binary feature dict: which aspects have keyword matches.
    Used as auxiliary features, not for hard labeling.
    """
    text_lower = text.lower()
    features = {}
    for aspect, keywords in ASPECT_KEYWORDS.items():
        features[f'has_{aspect}_kw'] = int(any(kw in text_lower for kw in keywords))
    return features


def has_negation_near(text: str, keyword: str, window: int = 5) -> bool:
    """Check if a negation word appears within `window` tokens of a keyword."""
    tokens = text.split()
    for i, tok in enumerate(tokens):
        if keyword in tok:
            start = max(0, i - window)
            end = min(len(tokens), i + window)
            window_text = ' '.join(tokens[start:end])
            for neg in NEGATION_WORDS:
                if neg in window_text:
                    return True
    return False


def detect_sarcasm_hints(text: str) -> bool:
    """
    Simple sarcasm detection heuristics:
    - High-star + negative keywords or vice versa
    - Contradictory patterns
    """
    sarcasm_patterns = [
        r'(ممتاز|روعة|تحفة).{0,30}(مش|لا|سيء|وحش|فاشل)',
        r'(سيء|وحش|فاشل).{0,30}(ممتاز|روعة|تحفة)',
        r'طبعا.{0,20}(كويس|ممتاز)',
        r'(كويس|ممتاز).{0,10}!{2,}',
        r'بالتوفيق\s*[!.]{2,}',
    ]
    for pattern in sarcasm_patterns:
        if re.search(pattern, text, re.IGNORECASE):
            return True
    return False


def get_star_rating_prior(star_rating) -> str:
    """Map star rating to sentiment prior."""
    try:
        star = int(float(star_rating))
    except (ValueError, TypeError):
        return 'neutral'
    if star >= 4:
        return 'positive'
    elif star <= 2:
        return 'negative'
    else:
        return 'neutral'


def preprocess_dataframe(df):
    """Apply full cleaning pipeline to a dataframe."""
    import pandas as pd
    df = df.copy()
    df['clean_text'] = df['review_text'].apply(clean_text)
    df['star_prior'] = df['star_rating'].apply(get_star_rating_prior)
    df['has_sarcasm'] = df['review_text'].apply(
        lambda x: detect_sarcasm_hints(str(x)) if isinstance(x, str) else False
    )
    df['text_len'] = df['clean_text'].str.len()
    df['is_short'] = df['text_len'] < 20

    # Keyword features
    kw_features = df['clean_text'].apply(get_aspect_keywords_features)
    kw_df = pd.DataFrame(kw_features.tolist())
    df = pd.concat([df, kw_df], axis=1)
    return df
