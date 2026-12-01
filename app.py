#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Flask Uygulaması - ChatGPT Tarzı Sohbet AI
_____________________________________________________________________________
ÖNEMLİ MİMARİ NOTU

Önceki sürümde sohbet şuydu:
    input -> eğitilmemiş rastgele modelin TEK adımlık argmax'ı
          -> "Anladım: '...'. Karakter tahmini: 'm'."  (sabit şablon)

Bu sürümde sohbet şöyledir:
    sistem prompt + benzer örnekler + hafıza + son 2 konuşma turu + kullanıcı mesajı
          -> sıfırdan eğitilmiş yerel GPT modeli
          -> autoregressive üretim (top-k, temperature, EOS, tekrar cezası, timeout)
          -> temizleme / doğrulama / güvenli fallback

Hazır model, Ollama, API anahtarı veya internet kullanılmaz.
`/api/tokenize`, `/api/detokenize`, `/api/predict`, `/api/train` demo
endpoint'leri olduğu gibi korunmuştur.
"""

import math
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

# Paketlenmiş --windowed sürümde konsol yoktur; hataları kullanıcı klasörüne yaz.
if getattr(sys, "frozen", False):
    _log_path = (
        Path(os.environ.get("LOCALAPPDATA", str(Path.home())))
        / "YerelAI"
        / "uygulama.log"
    )
    _log_path.parent.mkdir(parents=True, exist_ok=True)
    sys.stdout = sys.stderr = open(_log_path, "a", encoding="utf-8")

import torch
import torch.nn as nn
from flask import Flask, jsonify, render_template, request

from local_chat_core import LocalChatEngine, SYSTEM_PROMPT

app = Flask(__name__)

# Arayüz açıkken tarayıcı her 2 saniyede /api/ping çağırır.
# Sinyal kesilirse (pencere kapanırsa) paketlenmiş uygulama kendini kapatır.
_last_ping = time.monotonic()

# ============================================================
# 1. SİSTEM AYARLARI VE TOKENIZER (demo endpoint'leri için)
# ============================================================

# Karakter-level vocab — özel token'lar karakterlerle ÇAKIŞMAYACAK şekilde
# önce karakterleri ekleyip sonra özel token'ları ekliyoruz.
vocab = {}
CHARS = "abcdefghijklmnopqrstuvwxyz0123456789,.;! "
for i, c in enumerate(CHARS):
    vocab[c] = i

_next_id = len(CHARS)
for special in ["<UNK>", "<PAD>", "<START>", "<END>"]:
    vocab[special] = _next_id
    _next_id += 1

rev_vocab = {v: k for k, v in vocab.items()}


def simple_encode(text):
    return [vocab.get(ch, vocab["<UNK>"]) for ch in text]


def simple_decode(ids):
    return "".join(rev_vocab.get(i, "?") for i in ids)


# Sohbet geçmişi (sistem, kullanıcı ve asistan mesajları)
# Not: Gerçek sohbet oturumları _conversations sözlüğünde tutulur.
# `messages` değişkeni geriye uyumluluk için varsayılan oturumun adresidir.
messages = [{"role": "system", "content": SYSTEM_PROMPT}]
_conversations = {"default": list(messages)}


def _session_key():
    """İstemci başına sohbet geçmişi; başlık verilirse o oturum kullanılır."""
    try:
        explicit = request.headers.get("X-Session-Id")
    except RuntimeError:
        explicit = None  # Flask isteği dışında doğrudan çağrı
    if explicit:
        return "session:" + explicit[:80]
    return "default"


def _get_conversation(key=None):
    key = key or _session_key()
    if key not in _conversations:
        _conversations[key] = [{"role": "system", "content": SYSTEM_PROMPT}]
    return _conversations[key]


def _trim_conversation(conversation, max_messages=24):
    """Bağlamı sınırlı tut: sistem mesajı + son 11 tur."""
    system = [m for m in conversation if m.get("role") == "system"]
    rest = [m for m in conversation if m.get("role") != "system"]
    if len(rest) > max_messages:
        rest = rest[-max_messages:]
    conversation[:] = system[:1] + rest


# ============================================================
# 2. DEMO TRANSFORMER (yalnızca /api/predict ve /api/train için)
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Cihaz: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

V = len(vocab)
D = 64
H = 4
N = 3
MAX_SEQ = 32


def causal_mask(seq_len):
    mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1)
    return mask.masked_fill(mask == 1, float("-inf")).masked_fill(mask == 0, 0.0)


class GELU(nn.Module):
    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), GELU(), nn.Linear(d_ff, d_model))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=mask)
        x = x + self.dropout(attn_out)
        h = self.norm2(x)
        return x + self.dropout(self.ff(h))


class GPTModel(nn.Module):
    def __init__(self, vocab_size, max_seq_len, n_layers, n_heads, d_model, d_ff):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.layers = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, input_ids, labels=None, mask=None):
        seq_len = input_ids.shape[1]
        positions = torch.arange(0, seq_len, device=input_ids.device).unsqueeze(0)
        x = self.token_emb(input_ids) * math.sqrt(D) + self.pos_emb(positions)
        attn_mask = causal_mask(seq_len).to(input_ids.device)
        for layer in self.layers:
            x = layer(x, mask=attn_mask)
        logits = self.head(self.norm(x))

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = nn.CrossEntropyLoss()(
                shift_logits.reshape(-1, shift_logits.shape[-1]),
                shift_labels.reshape(-1),
            )
        return logits, loss


model = GPTModel(V, MAX_SEQ, N, H, D, D * 4).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

# ============================================================
# 3. GERÇEK SOHBET MOTORU (sıfırdan eğitilmiş yerel model)
# ============================================================

chat_engine = LocalChatEngine()
print(f"Sohbet motoru: {'hazır' if chat_engine.ready else 'retrieval modu'}")
if chat_engine.error:
    print(f"  Not: {chat_engine.error}")


def get_chat_response_with_meta(user_message, session=None):
    """
    Kullanıcı mesajını alır, geçmişle birlikte yerel modele verir,
    doğal cevabı döndürür ve sohbet geçmişini günceller.
    """
    conversation = _get_conversation(session)
    history = [m for m in conversation if m.get("role") != "system"]

    response, meta = chat_engine.respond(user_message, history=history)

    conversation.append({"role": "user", "content": user_message})
    conversation.append({"role": "assistant", "content": response})
    _trim_conversation(conversation)

    # Geriye uyumluluk: varsayılan oturum `messages` üzerinden görülebilsin.
    if conversation is _conversations.get("default"):
        messages[:] = conversation

    return response, meta


def get_chat_response(user_message, session=None):
    """Eski çağrı biçimiyle uyumlu: sadece cevap metnini döndürür."""
    response, _ = get_chat_response_with_meta(user_message, session=session)
    return response


# ============================================================
# 4. FLASK ROUTES (ROUTER'LAR)
# ============================================================

@app.route("/")
def index():
    """Ana sayfa - ChatGPT tarzı sohbet arayüzü"""
    return render_template("chat.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    """Chat endpoint - kullanıcı mesajı al, yerel modelden yanıt üret."""
    data = request.get_json(silent=True) or {}
    user_message = data.get("message", "")
    if not isinstance(user_message, str):
        return jsonify({"error": "Mesaj metin olmalı", "status": "error"}), 400

    user_message = user_message.strip()
    if not user_message:
        return jsonify({"error": "Mesaj boş bırakılamaz", "status": "error"}), 400
    if len(user_message) > 2000:
        return jsonify({"error": "Mesaj çok uzun (en fazla 2000 karakter)", "status": "error"}), 400

    try:
        response, meta = get_chat_response_with_meta(user_message)
    except Exception as exc:
        # Model hatası kullanıcıya ham hata olarak yansımaz.
        return jsonify({
            "error": "Yanıt üretilirken bir sorun oluştu.",
            "status": "error",
            "detail": str(exc)[:200],
        }), 500

    # "Düşünme" modu: adım adım akıl yürütme istenirse ayrıca döndürülür.
    thinking = data.get("thinking", True)
    reasoning = meta.get("reasoning")
    full_response = response
    if thinking and reasoning:
        full_response = f"{reasoning}\n\n{response}"

    return jsonify({
        "response": response,
        "full_response": full_response,
        "reasoning": reasoning if thinking else None,
        "status": "success",
        "messages_count": len(_get_conversation()),
        "model": meta["backend"],
        "fallback": meta.get("fallback"),
        "source": meta.get("source"),
        "source_label": meta.get("source_label"),
    })


@app.route("/api/ping", methods=["POST"])
def ping():
    """Arayüzün hâlâ açık olduğunu bildirir (uygulama kapanış algılama)."""
    global _last_ping
    _last_ping = time.monotonic()
    return jsonify({"status": "ok"})


@app.route("/api/reset", methods=["POST"])
def reset_chat():
    """Geçerli oturumun sohbet geçmişini sıfırla."""
    key = _session_key()
    _conversations[key] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if key == "default":
        messages[:] = _conversations[key]
    return jsonify({"status": "reset", "messages_count": len(_conversations[key])})


@app.route("/api/model_info", methods=["GET"])
def model_info():
    """Yerel modelin durumunu göster (arayüzü bozmayan ek bilgi)."""
    return jsonify({
        "backend": "local-scratch-gpt" if chat_engine.ready else "retrieval-only",
        "ready": chat_engine.ready,
        "error": chat_engine.error,
        "vocab_size": chat_engine.tokenizer.vocab_size if chat_engine.tokenizer else 0,
        "parameters": (
            sum(p.numel() for p in chat_engine.model.parameters())
            if chat_engine.model else 0
        ),
        "api_key_required": False,
        "uses_internet": True,
        "internet_usage": "Yalnızca yerel cevap bulunamadığında Wikipedia araması",
        "data_sources": [
            "yerel diyaloglar",
            "Türkçe Wikipedia",
            "Vikisözlük",
            "Vikisöz",
            "Vikigezgin",
            "Vikikitap",
        ],
        "dialogue_count": len(chat_engine.corpus),
        "external_examples": sum(
            1
            for item in chat_engine.corpus
            if len(item) > 2
            and isinstance(item[2], dict)
            and item[2].get("source")
        ),
        "math_examples": sum(
            1
            for item in chat_engine.corpus
            if len(item) > 1 and str(item[1]).startswith("Düşünüyorum:")
        ),
        "features": [
            "adım adım matematik çözümü",
            "düşünme (adım adım akıl yürütme) modu",
            "kullanıcıdan öğrenen kalıcı hafıza",
            "bilinmeyende Wikipedia araştırması",
        ],
        "learned_facts": len(getattr(chat_engine, "_memory", {})),
    })


@app.route("/api/tokenize", methods=["POST"])
def tokenize():
    """Metni tokenize et (demo tokenizer)"""
    data = request.get_json(silent=True) or {}
    text = data.get("text", "")
    if not isinstance(text, str):
        return jsonify({"error": "Metin olmalı", "status": "error"}), 400
    ids = simple_encode(text)
    return jsonify({"text": text, "tokens": ids, "token_count": len(ids)})


@app.route("/api/detokenize", methods=["POST"])
def detokenize():
    """Tokenları metne çevir (demo tokenizer)"""
    data = request.get_json(silent=True) or {}
    ids = data.get("ids", [])
    if not isinstance(ids, list):
        return jsonify({"error": "ids bir liste olmalı", "status": "error"}), 400
    text = simple_decode(ids)
    return jsonify({"ids": ids, "text": text})


@app.route("/api/predict", methods=["POST"])
def predict():
    """Next-token prediction (demo model)"""
    data = request.get_json(silent=True) or {}
    text = data.get("text", "")
    if not isinstance(text, str):
        return jsonify({"error": "Metin olmalı", "status": "error"}), 400

    ids = simple_encode(text)
    if len(ids) < MAX_SEQ:
        ids = ids + [vocab["<PAD>"]] * (MAX_SEQ - len(ids))
    else:
        ids = ids[:MAX_SEQ]

    input_tensor = torch.tensor([ids], dtype=torch.long).to(device)
    model.eval()
    with torch.no_grad():
        try:
            logits, _ = model(input_tensor)
        except Exception as exc:
            return jsonify({"error": str(exc), "status": "error"}), 500

    next_token_id = torch.argmax(logits[:, -1, :], dim=-1).item()
    next_char = rev_vocab.get(next_token_id, "?")

    return jsonify({
        "input_text": text,
        "next_token_id": next_token_id,
        "next_char": next_char,
        "all_vocab_tokens": list(vocab.keys()),
        "all_vocab_ids": list(vocab.values()),
    })


@app.route("/api/train", methods=["POST"])
def train():
    """Tek epoch training - demo model için (sohbet modelini etkilemez)."""
    test_texts = ["hello world", "deep learning", "neural networks"]

    class Dataset:
        def __init__(self, texts, vocab, max_seq):
            self.examples = []
            for text in texts:
                ids = simple_encode(text)
                ids = ids[:max_seq]
                ids += [vocab["<PAD>"]] * (max_seq - len(ids))
                self.examples.append(torch.tensor(ids, dtype=torch.long))

        def __len__(self):
            return len(self.examples)

        def __getitem__(self, idx):
            return self.examples[idx]

    dataset = Dataset(test_texts, vocab, MAX_SEQ)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=True)

    model.train()
    epoch_loss, num_batches = 0.0, 0
    for batch in dataloader:
        batch = batch.to(device)
        optimizer.zero_grad()
        _, loss = model(batch, labels=batch)
        if loss is not None:
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            num_batches += 1

    return jsonify({
        "epoch_loss": epoch_loss / num_batches if num_batches else 0,
        "status": "completed",
    })


# ============================================================
# 5. UYGULAMA PENCERESİ
# ============================================================

def _find_app_browser():
    """Adres çubuğusuz uygulama penceresi için Edge/Chrome yolunu bulur."""
    candidates = [
        os.environ.get("YERELAI_BROWSER"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "Google", "Chrome",
                     "Application", "chrome.exe"),
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    for name in ("msedge", "chrome"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _launch_app_window(url):
    """Web arayüzünü uygulama penceresi olarak açar; süreç nesnesini döndürür."""
    browser = _find_app_browser()
    if not browser:
        return None
    # Her açılışta temiz profil: önceki oturumdan kalan kilitleri önler.
    temp_root = Path(os.environ.get("TEMP", str(Path.home())))
    for stale in temp_root.glob("YerelAI-profil-*"):
        shutil.rmtree(stale, ignore_errors=True)
    profile = temp_root / f"YerelAI-profil-{os.getpid()}"
    args = [
        f"--app={url}",
        f"--user-data-dir={profile}",
        "--window-size=1000,780",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-extensions",
        "--disable-background-networking",
    ]
    try:
        return subprocess.Popen(
            [browser] + args,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return None


def _watch_ui():
    """Arayüz sinyali kesilince (pencere kapanınca) uygulamayı kapatır."""
    print("[watch] başladı", flush=True)
    # Açılışta model yüklenirken sayfa henüz sinyal gönderemez; 30 sn tolerans.
    deadline = time.monotonic() + 30
    while True:
        time.sleep(2)
        if time.monotonic() < deadline:
            continue
        silent_for = time.monotonic() - _last_ping
        if silent_for > 12:
            print(f"[watch] arayüz sinyali {silent_for:.0f} sn kesik, kapanıyor",
                  flush=True)
            os._exit(0)


# ============================================================
# 6. ANA İŞLEM
# ============================================================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    frozen = bool(getattr(sys, "frozen", False))
    url = f"http://127.0.0.1:{port}/"
    print("=" * 60)
    print("  Yerel AI Asistanı")
    print(f"  Adres: http://localhost:{port}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    print("  Çıkmak için Ctrl+C")
    print("=" * 60)

    if frozen:
        # Uygulama penceresi açılır; sunucu arka planda çalışır.
        if _launch_app_window(url) is None:
            # Edge/Chrome yoksa normal tarayıcıya düş.
            import webbrowser

            webbrowser.open(url)
        threading.Thread(target=_watch_ui, daemon=True).start()
        app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False)
    else:
        app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False)
