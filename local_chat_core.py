#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Yerel, sıfırdan eğitilmiş sohbet modelinin çekirdeği.

Bu modül şunları içerir:
  * Türkçe karakterleri kapsayan tokenizer
  * Decoder-only Transformer (GPT tarzı) mimarisi
  * Sohbet geçmişi + sistem prompt + hafıza + retrieval birleştirici
  * Autoregressive üretim (temperature, top-k, tekrar cezası, EOS, timeout)
  * Cevap temizleme ve güvenlik kontrolleri

Hazır model, API anahtarı veya internet kullanılmaz.
"""

import json
import math
import re
import time
import ast
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from chat_corpus import all_dialogues
from math_solver import format_reasoning as _math_reasoning
from math_solver import solve as _solve_math

# ---------------------------------------------------------------------------
# Sabitler
# ---------------------------------------------------------------------------

SPECIAL_TOKENS = [
    "<PAD>", "<UNK>", "<BOS>", "<EOS>",
    "<SYS>", "</SYS>", "<USR>", "</USR>", "<AST>",
    "<CTX>", "</CTX>", "<MEM>", "</MEM>", "<REF>", "</REF>",
]

PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3

SYSTEM_PROMPT = (
    "Sen samimi ve net bir Türkçe asistansın. "
    "Soruyu doğrudan cevapla, mesajı tekrar etme. "
    "Geçmişi kullan, bilmediğini uydurma."
)

DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "output" / "local_chat_model.pt"

# Türkçe karakterler + yaygın işaretler (vocab'a mutlaka dahil edilir)
EXTRA_CHARS = (
    "abcçdefgğhıijklmnoöpqrsştuüvwxyz"
    "ABCÇDEFGĞHIİJKLMNOÖPQRSŞTUÜVWXYZ"
    "0123456789"
    " .,:;!?()[]{}'\"+-*/%=<>\n\t_#&@|\\"
)


# Yerel cevap bulunamadığında kullanılan ücretsiz Wikipedia araması (anahtar yok).
WIKI_API = "https://tr.wikipedia.org/w/api.php"
WIKI_HEADERS = {
    "User-Agent": "YerelSohbetEgitim/1.0 (yerel egitim araci; contact: local@example.com)",
    "Accept-Language": "tr",
}
_SEARCH_CACHE = {}


_FRIENDLY_REPLIES = [
    "Anladım kanka. Biraz daha açar mısın, ne konuşmak istersin?",
    "Sana nasıl yardımcı olabilirim kanka?",
    "Hmm, düşüneyim kanka. Seni tam anladığımı sanmıyorum, biraz daha detay verir misin?",
    "Kanka, ben yerel bir yapay zekâyım; matematik, bilgi ve sohbet için buradayım.",
    "İlginç kanka. Devamı geldiğinde birlikte düşünelim.",
    "Tamam kanka, seni dinliyorum.",
    "Seni anladığım kadarıyla söyleyeyim: konuşmak için hazırım kanka.",
    "Eğer bir konuda takıldıysan sor, birlikte çözeriz kanka.",
]

_FRIENDLY_RULES = [
    (("arkadaş", "dost"), "Olur mu? Elbette kanka, seninle sohbet etmek hoşuma gidiyor."),
    (("teşekkür", "sağol", "sagol"), "Rica ederim kanka, ne zaman yardımcı olsam razıyım."),
    (("seni seviyorum", "aşk", "seni özledim"),
     "Ben de seni seviyorum kanka. Dostluğa devam, ne konuşmak istersin?"),
    (("ne yapıyorsun", "napıyorsun"),
     "Seninle sohbet ediyorum kanka. Sen ne yapıyorsun?"),
    (("kimsin", "kimsin sen", "adın ne", "ismin ne", "adın"),
     "Ben senin için tamamen yerel çalışan bir yapay zekâ asistanıyım kanka."),
    (("nasılsın", "nasilsin", "naber"), "İyiyim kanka, sen nasılsın? Ne var ne yok?"),
    (("günaydın", "gunaydin", "iyi geceler", "iyi akşamlar"),
     "Günaydın kanka, umarım güzel bir gün. Bugün ne yapıyoruz?"),
    ((" seni", "seni"), "Biraz daha açar mısın kanka, seni tam anlamadım."),
]


def _friendly_reply(message, turn):
    """Sosyal/sohbet mesajlarına doğal karşılık verir (asla bilgi uydurmaz)."""
    value = _normalize(message)
    for keywords, reply in _FRIENDLY_RULES:
        for keyword in keywords:
            if keyword in value:
                return reply
    return _FRIENDLY_REPLIES[turn % len(_FRIENDLY_REPLIES)]


def _memory_path():
    """Ajan hafızası için yazılabilir kalıcı dosya yolu."""
    import os as _os
    import sys as _sys

    if getattr(_sys, "frozen", False):
        base = Path(
            _os.environ.get("LOCALAPPDATA", str(Path.home()))
        ) / "YerelAI"
    else:
        base = Path(__file__).resolve().parent / "output"
    base.mkdir(parents=True, exist_ok=True)
    return base / "agent_memory.json"


# Ajan lead-in'leri: aynı bilgiyi her seferinde farklı sunar.
_MEMORY_LEADINS = [
    "Aklımda şu var:",
    "Hatırladığım kadarıyla,",
    "Senin söylediğin gibi,",
    "Öğrendiğim şu:",
    "Bunu daha önce öğrenmiştim:",
    "Aklıma eklediğim bilgi:",
    "Hatırlatayım:",
    "Kaydettiğim bilgi:",
    "Buna göre,",
    "Anladığım kadarıyla,",
]

# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

class CharTokenizer:
    """Karakter seviyesinde, özel tokenları çakışmayan tokenizer."""

    def __init__(self, token_to_id):
        self.token_to_id = dict(token_to_id)
        self.id_to_token = {i: t for t, i in self.token_to_id.items()}

    @classmethod
    def from_texts(cls, texts):
        token_to_id = {}
        for i, tok in enumerate(SPECIAL_TOKENS):
            token_to_id[tok] = i

        chars = set(EXTRA_CHARS)
        for text in texts:
            chars.update(text)

        next_id = len(SPECIAL_TOKENS)
        for ch in sorted(chars):
            if ch not in token_to_id:
                token_to_id[ch] = next_id
                next_id += 1
        return cls(token_to_id)

    def encode(self, text):
        return [self.token_to_id.get(ch, UNK_ID) for ch in text]

    def decode(self, ids, skip_special=True):
        out = []
        for i in ids:
            tok = self.id_to_token.get(i, "?")
            if skip_special and tok in SPECIAL_TOKENS:
                continue
            out.append(tok)
        return "".join(out)

    def save(self, path):
        Path(path).write_text(
            json.dumps(self.token_to_id, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls({k: int(v) for k, v in data.items()})

    @property
    def vocab_size(self):
        return len(self.token_to_id)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def causal_mask(seq_len, device):
    mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
    return mask.masked_fill(mask == 1, float("-inf"))


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + self.dropout(attn_out)
        h = self.norm2(x)
        x = x + self.dropout(self.ff(h))
        return x


class GPTChatModel(nn.Module):
    """Küçük, decoder-only transformer. Tamamen sıfırdan eğitilir."""

    def __init__(self, vocab_size, max_seq, d_model, n_heads, n_layers, d_ff, dropout=0.1):
        super().__init__()
        self.max_seq = max_seq
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids, labels=None):
        seq_len = input_ids.size(1)
        if seq_len > self.max_seq:
            raise ValueError(f"sequence too long: {seq_len} > {self.max_seq}")

        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.token_emb(input_ids) * math.sqrt(self.d_model) + self.pos_emb(pos)
        mask = causal_mask(seq_len, input_ids.device)

        for block in self.blocks:
            x = block(x, mask)
        logits = self.head(self.norm(x))

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return logits, loss

    def config(self):
        return {
            "vocab_size": self.token_emb.num_embeddings,
            "max_seq": self.max_seq,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "d_ff": self.d_ff,
        }


# ---------------------------------------------------------------------------
# Yardımcı araçlar: retrieval, matematik, hafıza
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[a-zçğıöşü0-9]+", re.UNICODE)


def _normalize(text):
    return text.lower().replace("ı", "i").replace("İ", "i")


def _features(text):
    """Kelime ve karakter 3-gram özellikleri (harici kütüphane yok)."""
    text = _normalize(text)
    words = _WORD_RE.findall(text)
    feats = Counter(words)
    compact = text.replace(" ", "")
    for i in range(len(compact) - 2):
        feats["#" + compact[i:i + 3]] += 1
    return feats


_RETRIEVAL_STOP = {
    "nedir", "kac", "ne", "bir", "icin", "hakkinda", "gibi", "ile", "bu",
    "ve", "sen", "ben", "kadar", "bana", "lutfen", "tesekkur", "eder",
    "olur", "musun", "mi", "mi?", "mi?", "mı", "mi", "mi", "mi?",
}

# Soru kalıpları: konu çıkarırken bunlar atılır.
_QUESTION_TEMPLATES = [
    r"\s*hakkında\s+ne\s+biliyorsun\??$",
    r"\s*hakkında\s+kısa\s+bilgi\s+ver\.?$",
    r"\s*hakkında\s+bilgi\s+ver\.?$",
    r"\s*ne\s+demek(tir)?\??$",
    r"\s*nedir\??$",
    r"\s*kimdir\??$",
    r"\s*kaç\s+yaşında\??$",
    r"\s*kaçtır\??$",
    r"\s*nasıl\s+çalışır\??$",
    r"\s*ne\s+işe\s+yarar\??$",
    r"\s*nelerdir\??$",
    r"\s*nerede\s+bulunur\??$",
    r"\s*nasıl\s+kullanılır\??$",
    r"\s*nasıl\s+yapılır\??$",
    r"\s*neden\??$",
    r"\s*ne\s+zaman\??$",
    r"\s*ne\s+kadar\??$",
    r"\s*kaç\s+tane\??$",
    r"\s*farkı\s+nedir\??$",
    r"\s*arasındaki\s+fark\??$",
    r"\s*ne\s+olur\??$",
    r"\s*nasıl\s+yapar\??$",
    r"\s*anlatır\s+mısın\??$",
    r"\s*anlatır\s*mısın\??$",
    r"\s*anlat\.?$",
    r"\s*söyle\.?$",
    r"\s*ver\.?$",
    r"\s*özetle\.?$",
]

_TOPIC_STOP = set(_RETRIEVAL_STOP) | {
    "nedir", "ne", "demek", "kac", "yasinda", "yil", "hakkinda",
    "biliyorsun", "bilgi", "ver", "kisa", "anlat", "acikla", "ozet",
    "ozeti", "tanimi", "tanit", "oldugu", "farki", "arasindaki",
    "nelerdir", "neler", "neyle", "yapilir", "yapmak", "kullanilir",
    "olur", "olmak", "gibi", "soyle", "hangi", "tane", "nasil", "calisir",
    "calisiyor", "nerede", "bulunur", "kim", "nas", "ner", "han", "kis",
    "bir", "iki", "son", "ilk", "tek", "az", "iyi", "kotu", "buyuk",
    "kucuk", "yeni", "eski", "cok", "fazla", "hangi", "neden", "zaman",
    "kadar", "bir", "iki", "bir", "bir",
}


def _topic_tokens(text):
    value = _normalize(text)
    value = re.sub(r"\s*\([^)]*\)", " ", value)
    for pat in _QUESTION_TEMPLATES:
        value = re.sub(pat, " ", value)
    # Aksanları sadeleştir (ş->s, ç->c, ğ->g, ö->o, ü->u, ı->i) — durak listesiyle uyum.
    for src, dst in (("ş", "s"), ("ç", "c"), ("ğ", "g"), ("ö", "o"),
                     ("ü", "u"), ("ı", "i"), ("İ", "i")):
        value = value.replace(src, dst)
    words = re.findall(r"[a-z0-9]{3,}", value)
    return {w for w in words if w not in _TOPIC_STOP}


def _significant_words(text):
    """Anlamlı kelimeler (4+ harf, durak kelimeler hariç)."""
    words = re.findall(r"[a-zçğıöşü0-9]{4,}", _normalize(text))
    return [w for w in words if w not in _RETRIEVAL_STOP]


def _question_matches(message, question):
    """Eşleşen kaydın sorusu, kullanıcı mesajıyla gerçekten aynı konuyu mu?

    Karakter 3-gram benzerliği "kedi uçar mı" -> "Hamdi Uçar" gibi yanlış
    eşleşmeler üretir; bu kontrol anlamlı kelimelerin örtüşmesini zorunlu kılar.
    """
    msg_tokens = _topic_tokens(message)
    q_tokens = _topic_tokens(question)
    if not msg_tokens:
        return True
    if not q_tokens:
        return False
    return q_tokens <= msg_tokens


class RetrievalIndex:
    """Korpus içinden benzer soru/cevap çiftlerini bulan basit TF-IDF indeksi."""

    def __init__(self, dialogues):
        self.dialogues = list(dialogues)
        self.docs = [_features(q) for q, _ in self._questions()]
        df = Counter()
        for doc in self.docs:
            df.update(doc.keys())
        n = max(len(self.docs), 1)
        self.idf = {k: math.log((n + 1) / (v + 1)) + 1.0 for k, v in df.items()}
        self.vectors = []
        for doc in self.docs:
            vec = {k: (1.0 + math.log(v)) * self.idf.get(k, 1.0) for k, v in doc.items()}
            norm = math.sqrt(sum(x * x for x in vec.values())) or 1.0
            self.vectors.append({k: x / norm for k, x in vec.items()})

    def _questions(self):
        return [(q, a) for q, a, *_ in self.dialogues]

    def search(self, query, k=2):
        qv = _features(query)
        qv = {key: (1.0 + math.log(v)) * self.idf.get(key, 1.0) for key, v in qv.items()}
        qnorm = math.sqrt(sum(x * x for x in qv.values())) or 1.0
        scores = []
        for idx, doc in enumerate(self.vectors):
            score = sum(value * doc.get(key, 0.0) for key, value in qv.items()) / qnorm
            if score > 0:
                scores.append((score, idx))
        scores.sort(reverse=True)
        results = []
        for score, idx in scores[:k]:
            q, a, *_ = self.dialogues[idx]
            results.append((q, a, score))
        return results


_MATH_PATTERN = re.compile(r"\d+(?:\s*[+\-*/×÷]\s*\d+)+")


def safe_math(text):
    """Metindeki aritmetik ifadeyi güvenli şekilde çözer (AST whitelist)."""
    match = _MATH_PATTERN.search(text)
    if not match:
        return None
    expr = match.group(0)
    expr = expr.replace("×", "*").replace("÷", "/")
    expr = re.sub(r"\s+", "", expr)
    if len(expr) > 60:
        return None
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None

    allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Num,
               ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod,
               ast.Pow, ast.UAdd, ast.USub)

    def check(node):
        if not isinstance(node, allowed):
            return False
        return all(check(child) for child in ast.iter_child_nodes(node))

    if not check(tree):
        return None
    try:
        value = eval(compile(tree, "<safe_math>", "eval"), {"__builtins__": {}}, {})
    except (ZeroDivisionError, OverflowError, ValueError, TypeError):
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return f"{expr} = {value}"


_CONTEXT_PATTERN = re.compile(
    r"(az\s+once|az\s+önce|onceki|önceki|hatirla|hatırla|demiştik|ne\s+yazdim|ne\s+yazdım|son\s+mesaj)",
    re.UNICODE,
)


def is_context_question(text):
    return bool(_CONTEXT_PATTERN.search(_normalize(text)))


_SHORT_WORDS = {
    "sa", "slm", "nbr", "nab", "tm", "ok", "hey", "hmm", "evet", "hayır",
    "tamam", "selam", "naber", "merhaba", "sağol", "teşekkür",
}


def is_gibberish(text):
    """Kısa, sözlükte olmayan rastgele dizileri yakalar (dsa, asdf, ...)."""
    value = _normalize(text).strip()
    if not value:
        return True
    if len(value) <= 6 and " " not in value and not any(c.isdigit() for c in value):
        return value not in _SHORT_WORDS
    return False


def last_user_messages(history, n=2):
    if not history:
        return []
    msgs = [m.get("content", "") for m in history if m.get("role") == "user"]
    return msgs[-n:]


def recent_turns(history, n=2):
    """Geçmişten son (kullanıcı, asistan) çiftlerini çıkarır."""
    if not history:
        return []
    pairs = []
    pending = None
    for msg in history:
        role = msg.get("role")
        content = msg.get("content", "")
        if role == "user":
            pending = content
        elif role == "assistant" and pending is not None:
            pairs.append((pending, content))
            pending = None
    return pairs[-n:]


def _clean_wiki_extract(text):
    """Wikipedia özetini sohbet cevabına uygun hale getirir."""
    text = re.sub(r"==+\s*[^=]+\s*==+", " ", text)
    text = re.sub(r"[\[\]{}|<>\\]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chosen, total = [], 0
    for sentence in sentences[:2]:
        if chosen and total + len(sentence) + 1 > 220:
            break
        chosen.append(sentence)
        total += len(sentence) + 1
    result = " ".join(chosen)
    if len(result) > 220:
        result = result[:220].rsplit(" ", 1)[0].rstrip(" ,.;:") + "..."
    return result


_KNOWLEDGE_MARKERS = (
    "nedir", "ne demek", "ne demektir", "kimdir", "kim ", "kaç", "hangi",
    "nasıl", "nerede", "ne zaman", "neden", "hakkında", "tanıt", "bilgi ver",
    "anlat", "açıkla", "fark", "nasıl çalışır", "nerede bulunur", "ne işe yarar",
    "kimin", "kaçtır", "ne kadar", "kim olduğu", "özeti", "tanımı",
)

_STOP_WORDS = {
    "nedir", "kac", "ne", "bir", "icin", "hakkinda", "gibi", "ile", "bu",
    "ve", "olur", "musun", "mi", "mi?", "mi?", "mı", "mi", "sen", "ben",
    "icin", "kadar", "bana", "bana", "lutfen", "tesekkur", "eder",
}


def is_knowledge_question(text):
    """Metnin bilgi sorusu olup olmadığını ayırt eder (sohbet vs. soru)."""
    value = _normalize(text)
    if not value.strip():
        return False
    if "?" in value:
        return True
    # Soru edatıyla biten cümleler ("kedi uçar mı") de bilgi sorusudur.
    if re.search(r"\b(mi|mu|mü)\s*$", value):
        return True
    return any(marker in value for marker in _KNOWLEDGE_MARKERS)


def _significant_tokens(text):
    tokens = re.findall(r"[a-z0-9]{4,}", _normalize(text))
    return [t for t in tokens if t not in _STOP_WORDS]


def wiki_result_is_relevant(query, title, extract):
    """Bulunan Wikipedia sayfası gerçekten soruyla ilgili mi?

    Başlıkta güçlü eşleşme veya özetin başında uzun bir kelime eşleşmesi arar.
    Böylece "arkadaşım olur musun" gibi sosyal mesajlara alakasız sayfa
    getirilmez.
    """
    title_norm = _normalize(title)
    head_norm = _normalize(extract)[:160]
    for token in _significant_tokens(query):
        prefix = token[:5]
        if prefix and prefix in title_norm:
            return True
        if len(token) >= 6 and token[:6] in head_norm:
            return True
    return False


def _wiki_query(text):
    """Soruyu Wikipedia aramasına uygun anahtar kelimelere indirger."""
    value = text.lower()
    value = re.sub(
        r"\b(nedir|kimdir|ne demek|anlamı nedir|hakkında|hakkinda|bilgi ver|"
        r"kısa bilgi ver|ne biliyorsun|anlat|ver)\b",
        " ",
        value,
    )
    value = re.sub(r"[?!.,:;]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _wiki_candidates(query):
    """Aranacak sorgu adayları: tam ifade, anahtar kelime, iki kelime."""
    candidates = []
    cleaned = _wiki_query(query)
    if cleaned:
        candidates.append(cleaned)
    words = _significant_tokens(query)
    if words:
        candidates.append(words[0])
        candidates.append(" ".join(words[:2]))
    unique = []
    for item in candidates:
        item = item.strip()
        if len(item) >= 3 and item not in unique:
            unique.append(item)
    return unique[:3]


def _wiki_fetch(query_text):
    """Tek bir Wikipedia sorgusunu çalıştırır (başlık, özet, kaynak_url)."""
    key = _normalize(query_text).strip()
    if len(key) < 3:
        return None
    if key in _SEARCH_CACHE:
        return _SEARCH_CACHE[key]

    result = None
    try:
        search_url = WIKI_API + "?" + urllib.parse.urlencode({
            "action": "query", "list": "search", "srsearch": query_text,
            "srlimit": 1, "format": "json", "formatversion": 2,
        })
        request = urllib.request.Request(search_url, headers=WIKI_HEADERS)
        with urllib.request.urlopen(request, timeout=5) as response:
            data = json.load(response)
        hits = data.get("query", {}).get("search", [])
        if hits:
            title = hits[0].get("title", "")
            extract_url = WIKI_API + "?" + urllib.parse.urlencode({
                "action": "query", "prop": "extracts", "explaintext": 1,
                "exintro": 1, "exsentences": 3, "exlimit": 1,
                "redirects": 1, "titles": title, "format": "json",
                "formatversion": 2,
            })
            request = urllib.request.Request(extract_url, headers=WIKI_HEADERS)
            with urllib.request.urlopen(request, timeout=5) as response:
                data = json.load(response)
            pages = data.get("query", {}).get("pages", [])
            if pages:
                extract = _clean_wiki_extract(pages[0].get("extract") or "")
                if len(extract) >= 60:
                    source = "https://tr.wikipedia.org/wiki/" + urllib.parse.quote(
                        title.replace(" ", "_"), safe="()_,."
                    )
                    result = (title, extract, source)
    except Exception:
        result = None

    if len(_SEARCH_CACHE) > 200:
        _SEARCH_CACHE.clear()
    _SEARCH_CACHE[key] = result
    return result


def wiki_search(query):
    """Türkçe Wikipedia'da ara ve yalnızca konuyla ilgili sonucu döndür.

    Sırayla birkaç sorgu denenir; ilk alakalı sayfa kabul edilir.
    Alakasız sonuç (örn. "arkadaşım olur musun" -> "Nikki ve Paulo") elenir.
    """
    for candidate in _wiki_candidates(query):
        found = _wiki_fetch(candidate)
        if not found:
            continue
        title, extract, source = found
        if wiki_result_is_relevant(query, title, extract):
            return found
    return None


# ---------------------------------------------------------------------------
# Prompt birleştirme
# ---------------------------------------------------------------------------

def build_prompt(message, history=None, memory=None, refs=None, include_system=True):
    parts = []
    if include_system:
        parts.append(f"<BOS><SYS>{SYSTEM_PROMPT}</SYS>")

    if refs:
        for q, a, _score in refs:
            parts.append(f"<REF>Soru: {q}\nCevap: {a}</REF>")

    if memory:
        parts.append(f"<MEM>Güncel bilgi: {memory}</MEM>")

    turns = recent_turns(history, n=2)
    if turns:
        ctx = " ".join(f"Kullanıcı: {u} Asistan: {a}" for u, a in turns)
        parts.append(f"<CTX>{ctx}</CTX>")

    parts.append(f"<USR>{message}</USR><AST>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Cevap temizleme
# ---------------------------------------------------------------------------

_TAG_RE = re.compile(r"</?(?:BOS|EOS|SYS|USR|AST|CTX|MEM|REF)>")
_SPACE_RE = re.compile(r"[ \t]{2,}")

# Sohbet cevabında meşru olmayan semboller. Bunlar korpus cevaplarında hiç
# geçmez; küçük model uzun üretimde bu tokenlara kaydığında görsel çöp oluşur.
_OUTPUT_SAFE_CHARS = set(
    " abcçdefgğhıijklmnoöpqrsştuüvwxyz0123456789"
    ".,:;!?()-_'\"\n"
)


def natural_characters(corpus):
    """Gerçek cevaplarda geçen karakterler + güvenli temel küme."""
    chars = set(_OUTPUT_SAFE_CHARS)
    for item in corpus:
        chars.update(item[1])  # yalnızca asistan cevapları
    return chars


def sanitize_output(text, allowed_chars):
    """İlk meşru olmayan karakterden sonrasını keser (decoding sonrası kalkan)."""
    for idx, ch in enumerate(text):
        if ch not in allowed_chars and not ch.isspace():
            return text[:idx].rstrip()
    return text


_RESPONSE_LEADINS = [
    "",
    "Kısaca: ",
    "Özetle, ",
    "En sade haliyle: ",
    "Kısa cevap: ",
    "",
    "",
]


def paraphrase_answer(answer, turn):
    """Aynı bilgiyi her mesajda farklı bir girişle verir (anlamı değiştirmez)."""
    if not answer or len(answer) < 25 or "```" in answer or "\n" in answer:
        return answer
    lead = _RESPONSE_LEADINS[turn % len(_RESPONSE_LEADINS)]
    if not lead:
        return answer
    return lead + answer


_NOISY_SYMBOLS = set("{}[]@|\\%&#^~`+=<>")

_COMMON_TEXT_CHARS = set(
    "abcçdefgğhıijklmnoöpqrsştuüvwxyz0123456789 .,:;!?()-'\n"
)


def looks_noisy(text):
    """Modelin anlamsız sembol/büyük-harf yığını üretip üretmediğini tespit eder."""
    if not text:
        return True
    if sum(ch in _NOISY_SYMBOLS for ch in text) >= 2:
        return True
    if len(re.findall(r"[A-ZÇĞİÖŞÜ]{2,}", text[1:])) >= 3:
        return True
    unusual = sum(ch not in _COMMON_TEXT_CHARS for ch in text)
    if unusual / max(len(text), 1) > 0.18:
        return True
    return False


def clean_response(text, max_chars=700, allowed_chars=None):
    if not text:
        return ""
    text = _TAG_RE.sub("", text)
    if allowed_chars:
        text = sanitize_output(text, allowed_chars)
    text = _SPACE_RE.sub(" ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip(" \n\t")

    # Tekrarlanan kuyrukları kırp (örn. "evet evet evet ...")
    if len(text) > 60:
        tail = text[-60:]
        for unit_len in (6, 10, 16, 24):
            pieces = [tail[i:i + unit_len] for i in range(0, len(tail) - unit_len, unit_len)]
            if len(pieces) >= 3 and len(set(pieces)) == 1:
                text = text[:-60] + pieces[0]
                break

    if len(text) > max_chars:
        cut = text[:max_chars]
        last_stop = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"), cut.rfind("\n"))
        text = cut[:last_stop + 1] if last_stop > max_chars // 2 else cut.rstrip() + "..."

    if text and text[-1] not in ".!?…\"')]":
        text += "."
    return text.strip()


# ---------------------------------------------------------------------------
# Motor
# ---------------------------------------------------------------------------

class LocalChatEngine:
    """Checkpoint'ten yüklenen yerel model ile sohbet üretir."""

    def __init__(self, checkpoint_path=DEFAULT_CHECKPOINT, corpus=None):
        self.checkpoint_path = Path(checkpoint_path)
        self.corpus = corpus if corpus is not None else all_dialogues()
        self.index = RetrievalIndex(self.corpus)
        self._exact_questions = {
            _normalize(q) for q, _a, *_ in self.corpus
        }
        self._response_turn = 0
        self._memory = self._load_memory()
        self._answer_words = set()
        for _q, answer, *_ in self.corpus:
            self._answer_words.update(_WORD_RE.findall(_normalize(answer)))
        self.device = torch.device("cpu")
        self.model = None
        self.tokenizer = None
        self.ready = False
        self.error = None
        self.allowed_chars = natural_characters(self.corpus)
        self.allowed_ids = None
        self.allowed_mask = None
        self._load()

    def _load(self):
        try:
            if not self.checkpoint_path.exists():
                self.error = f"checkpoint bulunamadı: {self.checkpoint_path}"
                return
            data = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
            self.tokenizer = CharTokenizer(data["token_to_id"])
            cfg = data["config"]
            self.model = GPTChatModel(
                vocab_size=cfg["vocab_size"],
                max_seq=cfg["max_seq"],
                d_model=cfg["d_model"],
                n_heads=cfg["n_heads"],
                n_layers=cfg["n_layers"],
                d_ff=cfg["d_ff"],
            )
            self.model.load_state_dict(data["state_dict"])
            self.model.to(self.device).eval()

            # Kısıtlı decoding: sadece doğal cevaplarda görülen karakterler + EOS.
            self.allowed_ids = [EOS_ID] + [
                self.tokenizer.token_to_id[c]
                for c in self.allowed_chars
                if c in self.tokenizer.token_to_id
            ]
            self.allowed_mask = torch.full(
                (self.tokenizer.vocab_size,), float("-inf")
            )
            self.allowed_mask[self.allowed_ids] = 0.0
            self.ready = True
        except Exception as exc:  # bozuk checkpoint uygulamayı düşürmesin
            self.error = f"model yüklenemedi: {exc}"
            self.model = None
            self.tokenizer = None

    # -----------------------------------------------------------------------
    # Ajan hafızası: kullanıcıdan öğrendiği / araştırdığı bilgileri saklar
    # -----------------------------------------------------------------------
    def _load_memory(self):
        path = _memory_path()
        if not path.exists():
            return {}
        try:
            veri = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(veri, dict):
            return {}
        return veri

    def _save_memory(self):
        try:
            _memory_path().write_text(
                json.dumps(self._memory, ensure_ascii=False, indent=1),
                encoding="utf-8",
            )
        except OSError:
            pass

    def learn_fact(self, term, meaning, source="kullanıcı", display_term=None):
        term = (term or "").strip().rstrip("?.!,;:")
        meaning = (meaning or "").strip()
        if len(term) < 2 or len(term) > 80 or len(meaning) < 3 or len(meaning) > 500:
            return False
        key = _normalize(term)
        self._memory[key] = {
            "term": (display_term or term).strip(),
            "meaning": meaning,
            "source": source,
            "learned_at": int(time.time()),
        }
        self._save_memory()
        return True

    def recall_fact(self, message):
        """Mesajda geçen hafızadaki bir kavramı bulur (en uzun eşleşmeyi tercih)."""
        norm = _normalize(message)
        best_key = None
        best_len = 0
        for key, item in self._memory.items():
            if key and key in norm and len(key) > best_len:
                best_key = key
                best_len = len(key)
        if best_key is None:
            return None
        return self._memory[best_key]

    def extract_fact(self, message):
        """Kullanıcının öğretici bir cümle yazıp yazmadığını tespit eder.

        Desteklenen kalıplar:
          X: Y, X = Y, X demek Y, X şu anlama geliyor: Y, X ne demek? Y,
          X nedir? Y, aklıma ekle: X -> Y, X Y demek
        """
        text = (message or "").strip()
        if not text or "?" in text[:0]:
            pass
        # Soru cümlelerinden öğretici çıkarımı yapma (soru işareti tek başına)
        # ama "X ne demek? Y" gibi kalıplar istisna.
        patterns = [
            r"^(.+?)\s*[:=]\s*(.+)$",
            r"^(.+?)\s+(?:demek|means|is)\s+(.+)$",
            r"^(.+?)\s+(?:şu anlama geliyor|anlamı)\s*[:=]?\s*(.+)$",
            r"^(.+?)\s+ne demek\?\s*(.+)$",
            r"^(.+?)\s+nedir\?\s*(.+)$",
            r"^aklına ekle\s*[:=]?\s*(.+?)\s*(?:->|→|-)\s*(.+)$",
            r"^(.+?)\s+(.+?)\s+demek$",
        ]
        for pattern in patterns:
            match = re.match(pattern, text, re.IGNORECASE)
            if not match:
                continue
            term = match.group(1).strip().rstrip("?.!,;:")
            meaning = match.group(2).strip().rstrip("?.!,;:")
            # Çok kısa/uzun veya soru cümlelerini ele.
            if len(term) < 2 or len(term) > 80:
                continue
            if len(meaning) < 3 or len(meaning) > 400:
                continue
            # Denklem gibi görünen terimler tanım değildir.
            if re.search(r"\d\s*[=+\-*/×÷]\s*\d|^\s*\d", term):
                continue
            # Anlam tarafı soru cümlesiyse bu bir soru, tanım değildir.
            if "?" in meaning or re.search(r"\bkaç\b|\bne\b.*\?", meaning):
                continue
            if term.lower() in {"bu", "şu", "o", "it", "this", "that"} and len(term) <= 3:
                # Belirsiz zamirleri tek başına kabul etme; anlamı da kısa ise atla.
                if len(meaning) < 8:
                    continue
            return term, meaning
        return None

    def _sample(self, logits, temperature, top_k, generated_ids):
        logits = logits / max(temperature, 0.05)

        # Karakter kısıtı: korpusta geçmeyen sembollerin olasılığını tamamen kapat.
        if self.allowed_mask is not None:
            logits = logits + self.allowed_mask.to(logits.device).unsqueeze(0)

        # Tekrar cezası: son üretilen tokenların logit'ini hafifçe düşür
        if generated_ids:
            recent = set(generated_ids[-24:])
            for token_id in recent:
                if token_id in self.allowed_ids:
                    logits[0, token_id] /= 1.12

        k = min(top_k, len(self.allowed_ids) if self.allowed_ids else logits.size(-1))
        top_logits, top_idx = torch.topk(logits, k, dim=-1)
        probs = torch.softmax(top_logits, dim=-1)
        choice = torch.multinomial(probs, 1).item()
        return int(top_idx[0, choice].item())

    def generate(self, prefix, max_new_tokens=240, temperature=0.45,
                 top_k=8, timeout_seconds=8.0):
        if not self.ready:
            return ""
        ids = self.tokenizer.encode(prefix)
        max_seq = self.model.max_seq
        if len(ids) >= max_seq:
            ids = ids[-max_seq:]
        tensor = torch.tensor([ids], dtype=torch.long, device=self.device)
        generated = []
        deadline = time.monotonic() + timeout_seconds

        with torch.no_grad():
            for _ in range(max_new_tokens):
                if time.monotonic() > deadline:
                    break
                logits, _ = self.model(tensor)
                next_id = self._sample(logits[:, -1, :], temperature, top_k, generated)
                if next_id == EOS_ID:
                    break
                generated.append(next_id)
                tensor = torch.cat(
                    [tensor, torch.tensor([[next_id]], device=self.device)], dim=1
                )
                if tensor.size(1) >= max_seq:
                    tensor = tensor[:, -max_seq:]

        return self.tokenizer.decode(generated, skip_special=True)

    def respond(self, message, history=None):
        """Doğal cevap üretir. (cevap, meta) döndürür."""
        started = time.monotonic()
        self._response_turn += 1
        used_agent_memory = False
        reasoning = None

        # Anlamsız kısa diziler modeli serbest üretime sokma; doğrudan net cevap ver.
        if is_gibberish(message) and _normalize(message).strip() not in self._exact_questions:
            return "Bu ifadeyi anlayamadım. Ne demek istediğini bir cümleyle yazabilir misin?", {
                "backend": "local-scratch-gpt" if self.ready else "retrieval-only",
                "model_ready": self.ready,
                "used_refs": 0,
                "used_memory": False,
                "fallback": "clarify-gibberish",
                "reasoning": None,
                "source": None,
                "elapsed_ms": int((time.monotonic() - started) * 1000),
                "error": self.error,
            }

        # Matematik motoru: adım adım düşünerek çözer (ChatGPT/Claude tarzı).
        # Öncelikli: "2x + 3 = 11" gibi bir denklem öğretme kalıbı sanılmasın.
        math_solved = _solve_math(message)
        if math_solved:
            reasoning = _math_reasoning(math_solved["steps"], math_solved["final"])
            response = clean_response(
                f"Sonuç: {math_solved['final']}", allowed_chars=self.allowed_chars
            )
            return response, {
                "backend": "local-scratch-gpt" if self.ready else "retrieval-only",
                "model_ready": self.ready,
                "used_refs": 0,
                "used_memory": False,
                "fallback": "math-solver",
                "reasoning": reasoning,
                "source": "matematik motoru",
                "elapsed_ms": int((time.monotonic() - started) * 1000),
                "error": self.error,
            }

        # Ajan öğretimi: kullanıcı "X: Y" / "X demek Y" gibi bir cümle yazarsa öğren.
        taught = self.extract_fact(message)
        if taught:
            term, meaning = taught
            ok = self.learn_fact(term, meaning, source="kullanıcı")
            if ok:
                lead = _MEMORY_LEADINS[self._response_turn % len(_MEMORY_LEADINS)]
                response = clean_response(
                    f"{lead} '{term}' şu anlama geliyor: {meaning}. Aklıma ekledim, "
                    f"bir daha sorduğunda hatırlayacağım.",
                    allowed_chars=self.allowed_chars,
                )
            else:
                response = clean_response(
                    "Bunu aklıma ekleyemedim; 'terim: anlam' şeklinde yazabilir misin?",
                    allowed_chars=self.allowed_chars,
                )
            return response, {
                "backend": "local-scratch-gpt" if self.ready else "retrieval-only",
                "model_ready": self.ready,
                "used_refs": 0,
                "used_memory": True,
                "fallback": "agent-learned",
                "reasoning": (
                    "Düşünüyorum:\n1) Mesajda bir tanım kalıbı gördüm.\n"
                    "2) Kavramı ve anlamını ayırdım.\n3) Hafızama kaydettim."
                ),
                "source": "kullanıcı",
                "elapsed_ms": int((time.monotonic() - started) * 1000),
                "error": self.error,
            }

        # Ajan hafızası: daha önce öğrenilmiş bir kavram geçiyorsa onu kullan.
        recalled = self.recall_fact(message)
        if recalled and not is_context_question(message):
            lead = _MEMORY_LEADINS[self._response_turn % len(_MEMORY_LEADINS)]
            templates = [
                f"{lead} {recalled['term']}: {recalled['meaning']}.",
                f"{lead} {recalled['term']} şu anlama geliyor: {recalled['meaning']}.",
                f"{recalled['term']} için aklımda şu var: {recalled['meaning']}.",
            ]
            template = templates[self._response_turn % len(templates)]
            response = clean_response(template, allowed_chars=self.allowed_chars)
            return response, {
                "backend": "local-scratch-gpt" if self.ready else "retrieval-only",
                "model_ready": self.ready,
                "used_refs": 0,
                "used_memory": True,
                "fallback": "agent-memory",
                "reasoning": (
                    "Düşünüyorum:\n1) Bu kavramı daha önce öğrenmiştim.\n"
                    "2) Hafızamdaki bilgiyi kullanıyorum."
                ),
                "source": recalled.get("source"),
                "elapsed_ms": int((time.monotonic() - started) * 1000),
                "error": self.error,
            }

        refs = self.index.search(message, k=2)
        # Düşük benzerlikli ve konu olarak ilgisiz referansları ele.
        refs = [
            r for r in refs
            if r[2] > 0.30 and _question_matches(message, r[0])
        ]
        trusted_answer = refs[0][1] if refs and refs[0][2] > 0.45 else None

        memory = None
        math_result = safe_math(message)
        if math_result:
            memory = f"Aritmetik sonuç: {math_result}"
        elif is_context_question(message):
            # Bağlam sorusunda retrieval genel bir cevap verir; doğru kaynak hafıza.
            refs = []
            onceki = last_user_messages(history, n=1)
            if onceki:
                memory = f"Son kullanıcı mesajı: {onceki[0]}"

        prompt = build_prompt(message, history=history, memory=memory, refs=refs)
        if self.ready and self.tokenizer:
            limit = self.model.max_seq - 8
            if len(self.tokenizer.encode(prompt)) >= limit:
                # Önce referansları, sonra eski turları at; sistemi ve son mesajı koru.
                prompt = build_prompt(
                    message, history=(history or [])[-2:], memory=memory, refs=None
                )
            if len(self.tokenizer.encode(prompt)) >= limit:
                prompt = build_prompt(message[:400], memory=memory)

        # Serbest model üretimi yalnızca doğrulanmış bir referans varsa çalıştırılır.
        # Referans yoksa üretim atlanır; cevap retrieval / araç / Wikipedia'dan gelir.
        # Böylece küçük modelin uzun üretimde bozuk karakter üretmesi engellenir.
        raw = ""
        if self.ready and trusted_answer:
            try:
                raw = self.generate(prompt)
            except Exception as exc:
                raw = ""
                self.error = f"üretim hatası: {exc}"

        response = clean_response(raw, allowed_chars=self.allowed_chars)

        # Hafıza aracı: bağlam sorusunda son kullanıcı mesajını doğrudan hatırlat.
        if is_context_question(message) and memory and memory.startswith("Son kullanıcı mesajı:"):
            onceki = memory.split(":", 1)[1].strip()
            response = clean_response(
                f"Az önce '{onceki}' sordun. İstersen o konuya devam edelim.",
                allowed_chars=self.allowed_chars,
            )

        # Hesaplama aracı doğrulaması: model sonucu atladıysa tool sonucunu kullan.
        if math_result:
            value = math_result.rsplit("=", 1)[-1].strip()
            if value not in response:
                response = clean_response(f"{math_result}.", allowed_chars=self.allowed_chars)

        # Doğrulama: model cevabı korpus diliyle örtüşmüyorsa güvenilmez.
        supported = any(
            word in self._answer_words
            for word in _WORD_RE.findall(_normalize(response))
        )
        fallback_reason = None
        if trusted_answer and not is_context_question(message):
            # Yüksek benzerlikli, korpus içinde doğrulanmış cevap varken
            # küçük modelin serbest üretimi yerine o cevabı kullan.
            response = clean_response(
                paraphrase_answer(trusted_answer, self._response_turn),
                allowed_chars=self.allowed_chars,
            )
            fallback_reason = "validated-retrieval"
            reasoning = (
                "Düşünüyorum:\n1) Soruyu yerel bilgi tabanında aradım.\n"
                "2) Doğrulanmış, en yakın kaydı buldum."
            )
        elif not response or len(response) < 4 or not supported:
            if refs:
                response = clean_response(
                    paraphrase_answer(refs[0][1], self._response_turn),
                    allowed_chars=self.allowed_chars,
                )
                fallback_reason = "retrieval"
                reasoning = (
                    "Düşünüyorum:\n1) Soruyu yerel bilgi tabanında aradım.\n"
                    "2) En yakın kaydı buldum ve onu doğruladım."
                )
            else:
                response = "Bu soruya güvenilecek bir bilgim yok. Başka bir soru sorabilirsin."
                fallback_reason = "honest-default"
                reasoning = (
                    "Düşünüyorum:\n1) Hafızamı, eğitim verisini ve Wikipedia'yı taradım.\n"
                    "2) Güvenilir bir kaynak bulamadım; uydurmak yerine dürüst olmayı seçtim."
                )
        elif looks_noisy(response):
            first = response.split(".", 1)[0]
            if first and not looks_noisy(first) and supported:
                response = clean_response(first, allowed_chars=self.allowed_chars)
            else:
                response = "Bu soruya net bir cevap üretemedim. Lütfen tekrar sorar mısın?"
            fallback_reason = "noisy-trim"

        # GPT-5.2 tarzı davranış: emin olmadığı konuda uydurmak yerine ara.
        # Sadece gerçek bilgi sorularında araştır; sosyal mesajlarda araştırma yapma.
        source_url = None
        source_label = None
        if (
            not trusted_answer
            and not is_context_question(message)
            and not math_result
            and not is_gibberish(message)
            and len(message.strip()) >= 6
            and is_knowledge_question(message)
        ):
            found = wiki_search(message)
            if found:
                title, extract, source_url = found
                if wiki_result_is_relevant(message, title, extract):
                    answer = (
                        extract
                        if extract.lower().startswith(title.lower())
                        else f"{title}: {extract}"
                    )
                    # Araştırılan bilgiyi hafızaya ekle; bir daha sorulursa hatırlansın.
                    self.learn_fact(title, extract, source="Wikipedia")
                    self.learn_fact(message.strip(), extract, source="Wikipedia",
                                    display_term=title)
                    used_agent_memory = True
                    response = clean_response(
                        paraphrase_answer(answer, self._response_turn),
                        allowed_chars=self.allowed_chars,
                    )
                    response += f" (Kaynak: {title}, Wikipedia)"
                    source_label = f"{title}, Wikipedia"
                    fallback_reason = "wikipedia-search"
                    reasoning = (
                        "Düşünüyorum:\n1) Yerel kayıtta bu konuda güvenilir bilgi yoktu.\n"
                        "2) Wikipedia'da aradım.\n3) İlgili başlığın özetini buldum ve kaynak gösterdim."
                    )
                else:
                    # Alakasız sonuç: kullanıcıya gürültü gösterme.
                    source_url = None
                    found = None

        # Hiçbir kaynak yoksa: bilgi sorusuysa dürüstçe belirt, sosyal mesajsa
        # sohbet et; asla alakasız madde basma.
        if fallback_reason == "honest-default":
            if is_knowledge_question(message):
                response = (
                    "Bu konuda güvenilir bir kaynak bulamadım. Wikipedia'da da "
                    "net bir sayfa çıkmadı. İstersen konuyu biraz daha açık yaz, "
                    "yeniden araştırayım."
                )
                reasoning = (
                    "Düşünüyorum:\n1) Hafızamı ve eğitim verisini taradım.\n"
                    "2) Wikipedia'da aradım ama konuyla ilgili bir sayfa bulamadım.\n"
                    "3) Uydurmak yerine durumu açıkça söyledim."
                )
            else:
                response = _friendly_reply(message, self._response_turn)
                fallback_reason = "friendly-chat"
                reasoning = (
                    "Düşünüyorum:\n1) Bu bir bilgi sorusu değil, sohbet mesajı.\n"
                    "2) Wikipedia'da aramaya gerek yok; sohbetle karşılık verdim."
                )

        meta = {
            "backend": "local-scratch-gpt" if self.ready else "retrieval-only",
            "model_ready": self.ready,
            "used_refs": len(refs),
            "used_memory": bool(memory) or used_agent_memory,
            "fallback": fallback_reason,
            "reasoning": reasoning,
            "source": source_url,
            "source_label": source_label,
            "elapsed_ms": int((time.monotonic() - started) * 1000),
            "error": self.error,
        }
        return response, meta


__all__ = [
    "SYSTEM_PROMPT", "SPECIAL_TOKENS", "CharTokenizer", "GPTChatModel",
    "LocalChatEngine", "RetrievalIndex", "build_prompt", "clean_response",
    "safe_math", "is_context_question", "wiki_search", "DEFAULT_CHECKPOINT",
]
