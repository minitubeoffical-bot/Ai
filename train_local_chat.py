#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Yerel sohbet modelini SIFIRDAN eğitir.

Kullanım:
    python train_local_chat.py --epochs 40 --batch-size 24

Çıktı:
    output/local_chat_model.pt   (tokenizer + model ağırlıkları)

Hazır model veya API anahtarı kullanılmaz. Eğitim sırasında internet gerekmez;
Wikipedia verisi build_wiki_corpus.py ile önceden toplanır.
"""

import argparse
import gc
import os
import random
import time
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from chat_corpus import build_augmented_dialogues
from local_chat_core import (
    BOS_ID, EOS_ID, SYSTEM_PROMPT, CharTokenizer, GPTChatModel,
    build_prompt, clean_response, DEFAULT_CHECKPOINT,
)

# ---------------------------------------------------------------------------
# Varsayılan hiperparametreler (RX 580 8GB / CPU dostu)
# ---------------------------------------------------------------------------

DEFAULTS = dict(
    max_seq=512,
    d_model=64,
    n_heads=2,
    n_layers=2,
    d_ff=128,
    dropout=0.05,
    batch_size=4,
    epochs=35,
    lr=3e-4,
    weight_decay=0.01,
    seed=1337,
)


def truncate_response(text, limit=280):
    """Çok uzun cevapları cümle sınırında kısaltır (eğitim seq'i sığdırmak için).

    "Sonuç:" satırı olan adım adım çözümlerde sonuç satırı korunur; sadece
    ara adımlar kısaltılır.
    """
    if len(text) <= limit:
        return text

    if "\nSonuç:" in text:
        head, tail = text.split("\nSonuç:", 1)
        tail = "Sonuç:" + tail
        keep = max(40, limit - len(tail) - 1)
        cut = head[:keep]
        for sep in (". ", "! ", "? ", "\n"):
            idx = cut.rfind(sep)
            if idx > keep // 2:
                cut = cut[:idx + 1]
                break
        return cut.rstrip() + "\n" + tail

    cut = text[:limit]
    for sep in (". ", "! ", "? ", "\n"):
        idx = cut.rfind(sep)
        if idx > limit // 2:
            return cut[:idx + 1].rstrip()
    return cut.rstrip() + "."


def build_training_examples(dialogues, tokenizer, max_seq):
    """
    Her diyalog için birkaç varyant üretir:
      1) çıplak soru
      2) aynı soru + <REF> örneği (retrieval kullanımını öğretir)
      3) yapay sohbet geçmişi <CTX> (bağlam kullanımını öğretir)
      4) korpus içinde verilmiş <MEM> bilgisi
    """
    rng = random.Random(2026)
    examples = []

    for item in dialogues:
        question, answer, *extra = item
        answer = truncate_response(answer)
        memory = extra[0].get("memory") if extra and isinstance(extra[0], dict) else None

        question_ids = tokenizer.encode(question)
        answer_ids = tokenizer.encode(answer) + [EOS_ID]
        if len(answer_ids) < 4:
            continue

        variants = []

        # 1) Temel örnek
        variants.append(build_prompt(question, memory=memory))

        # 2) Retrieval örneği (sorunun kendisi referans olarak verilir)
        if rng.random() < 0.35:
            variants.append(
                build_prompt(question, memory=memory,
                             refs=[(question, answer, 1.0)])
            )

        # 3) Sohbet geçmişi örneği
        if rng.random() < 0.25:
            fake_history = [
                {"role": "user", "content": "Merhaba"},
                {"role": "assistant", "content": "Merhaba! Size nasıl yardımcı olabilirim?"},
            ]
            variants.append(build_prompt(question, history=fake_history, memory=memory))

        for prefix in variants:
            prefix_ids = tokenizer.encode(prefix)
            full = prefix_ids + answer_ids
            if len(full) > max_seq:
                continue
            labels = [-100] * len(prefix_ids) + answer_ids
            # int32 tensor olarak sakla: 30 bin+ örnekte RAM tasarrufu sağlar.
            examples.append((
                torch.tensor(full, dtype=torch.int32),
                torch.tensor(labels, dtype=torch.int32),
            ))

    return examples


class ChatDataset(Dataset):
    def __init__(self, examples, pad_id=0):
        self.examples = examples
        self.pad_id = pad_id

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ids, labels = self.examples[idx]
        return {
            "input_ids": ids.long(),
            "labels": labels.long(),
        }


def collate(batch, pad_id=0):
    max_len = max(len(item["input_ids"]) for item in batch)
    input_ids, labels = [], []
    for item in batch:
        n = max_len - len(item["input_ids"])
        input_ids.append(item["input_ids"].tolist() + [pad_id] * n)
        labels.append(item["labels"].tolist() + [-100] * n)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


class LengthGroupedBatchSampler:
    '''Benzer uzunluktaki ornekleri ayni batch'e toplayarak padding kaybini azaltir.'''

    def __init__(self, lengths, batch_size, mega=32, seed=0):
        self.lengths = list(lengths)
        self.batch_size = batch_size
        self.mega = mega
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        import random as _r

        rng = _r.Random(self.seed + self.epoch)
        idx = list(range(len(self.lengths)))
        rng.shuffle(idx)
        chunk = self.batch_size * self.mega
        batches = []
        for i in range(0, len(idx), chunk):
            block = sorted(idx[i:i + chunk], key=lambda j: self.lengths[j])
            for k in range(0, len(block), self.batch_size):
                batches.append(block[k:k + self.batch_size])
        rng.shuffle(batches)
        yield from batches

    def __len__(self):
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def train(args):
    # Thread sayısı komut satırından ayarlanabilir (RAM'e göre düşürülebilir).
    threads = args.threads if args.threads > 0 else max(1, min(4, os.cpu_count() or 1))
    torch.set_num_threads(max(1, min(threads, os.cpu_count() or 1)))
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    dialogues = build_augmented_dialogues()

    # Tokenizer'ı tüm yerel metinden sıfırdan oluştur
    all_text = [SYSTEM_PROMPT]
    for item in dialogues:
        all_text.extend(item[:2])
    tokenizer = CharTokenizer.from_texts(all_text)

    examples = build_training_examples(dialogues, tokenizer, args.max_seq)
    if not examples:
        raise RuntimeError("Eğitim örneği üretilemedi; max_seq çok küçük.")

    print(f"Diyalog sayısı : {len(dialogues)}")
    print(f"Eğitim örneği  : {len(examples)}")
    print(f"Vocab boyutu   : {tokenizer.vocab_size}")

    model = GPTChatModel(
        vocab_size=tokenizer.vocab_size,
        max_seq=args.max_seq,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
    )
    params = sum(p.numel() for p in model.parameters())
    print(f"Parametre      : {params:,}")

    # Uzunluk dağılımı (bilgi amaçlı).
    lengths = [len(ids) for ids, _ in examples]
    print(f"Uzunluk min/ort/max: {min(lengths)}/{sum(lengths)//len(lengths)}/{max(lengths)}")
    print("Length-grouped batching kullanılıyor (padding kaybı azaltılır).")

    dataset = ChatDataset(examples)
    sampler = LengthGroupedBatchSampler(
        lengths, args.batch_size, mega=24, seed=args.seed
    )
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=lambda b: collate(b, 0),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.05
    )

    start_epoch = 0
    if args.resume and DEFAULT_CHECKPOINT.exists():
        try:
            ckpt = torch.load(DEFAULT_CHECKPOINT, map_location="cpu")
            if ckpt.get("token_to_id") == tokenizer.token_to_id:
                model.load_state_dict(ckpt["state_dict"])
                if "optimizer" in ckpt:
                    optimizer.load_state_dict(ckpt["optimizer"])
                if "scheduler" in ckpt:
                    scheduler.load_state_dict(ckpt["scheduler"])
                start_epoch = int(ckpt.get("epoch", 0))
                print(f"Resume: epoch {start_epoch} checkpoint'inden devam "
                      f"(loss={ckpt.get('loss', float('nan')):.4f})")
            else:
                print("Resume: tokenizer uyuşmuyor, sıfırdan başlanıyor.")
        except Exception as exc:
            print(f"Resume başarısız ({exc}), sıfırdan başlanıyor.")

    for _ in range(start_epoch):
        scheduler.step()

    def save_checkpoint(epoch, loss):
        """Düzenli kayıt: RAM hatası veya kesinti durumunda ilerleme korunur."""
        DEFAULT_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": model.state_dict(),
            "config": model.config(),
            "token_to_id": tokenizer.token_to_id,
            "epoch": epoch + 1,
            "loss": loss,
            "system_prompt": SYSTEM_PROMPT,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        }, DEFAULT_CHECKPOINT)

    model.train()
    started = time.monotonic()
    final_loss = 0.0

    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        total, count = 0.0, 0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            try:
                _, loss = model(batch["input_ids"], labels=batch["labels"])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total += loss.item()
                count += 1
            except RuntimeError as exc:
                msg = str(exc).lower()
                if "not enough memory" not in msg and "out of memory" not in msg:
                    raise
                # Sistem RAM'i geçici olarak doluysa bu batch'i atla, eğitimi sürdür.
                optimizer.zero_grad(set_to_none=True)
                gc.collect()
                continue
        final_loss = total / max(count, 1)
        scheduler.step()
        if (epoch + 1) % 5 == 0 or epoch == start_epoch:
            print(
                f"Epoch {epoch + 1:03d}/{args.epochs} "
                f"loss={final_loss:.4f} "
                f"lr={scheduler.get_last_lr()[0]:.2e} "
                f"elapsed={time.monotonic() - started:.0f}s",
                flush=True,
            )
        if (epoch + 1) % args.save_every == 0:
            save_checkpoint(epoch, final_loss)

    save_checkpoint(args.epochs - 1, final_loss)
    print(f"\nCheckpoint kaydedildi: {DEFAULT_CHECKPOINT}")

    # Hızlı üretim testi
    from local_chat_core import LocalChatEngine
    engine = LocalChatEngine(DEFAULT_CHECKPOINT)
    for soru in ["Merhaba", "Naber?", "10 + 90 kaç?", "Yapay zekâ nasıl çalışır?"]:
        cevap, meta = engine.respond(soru)
        print(f"  {soru!r} -> {cevap!r} [{meta['backend']}, {meta['elapsed_ms']}ms]")


def parse_args():
    p = argparse.ArgumentParser(description="Yerel sohbet modelini sıfırdan eğit")
    p.add_argument("--max-seq", type=int, default=DEFAULTS["max_seq"])
    p.add_argument("--d-model", type=int, default=DEFAULTS["d_model"])
    p.add_argument("--n-heads", type=int, default=DEFAULTS["n_heads"])
    p.add_argument("--n-layers", type=int, default=DEFAULTS["n_layers"])
    p.add_argument("--d-ff", type=int, default=DEFAULTS["d_ff"])
    p.add_argument("--dropout", type=float, default=DEFAULTS["dropout"])
    p.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    p.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    p.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    p.add_argument("--weight-decay", type=float, default=DEFAULTS["weight_decay"])
    p.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    p.add_argument("--save-every", type=int, default=1,
                   help="Checkpoint'i kaç epoch'da bir kaydet")
    p.add_argument("--threads", type=int, default=0,
                   help="torch thread sayısı (0 = otomatik)")
    p.add_argument("--resume", action="store_true",
                   help="Mevcut checkpoint'ten kaldığı yerden devam et")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
