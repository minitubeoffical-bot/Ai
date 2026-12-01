#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Deterministik matematik motoru: adım adım çözüm üretir.

Özellikler:
  * Aritmetik ifadeler (AST whitelist ile güvenli değerlendirme)
  * Yüzde, oran, ortalama, denklem
  * İki sayının toplam/fark problemleri
  * Dikdörtgen, kare, üçgen, daire alan/çevre
  * Hız, mesafe, süre problemleri
  * İndirim, zam, faiz benzeri yüzde problemleri
  * Aritmetik dizilerde toplam, en büyük/en küçük
  * Orantı problemleri
  * Saat/dakika, km/m, kg/g birim dönüşümleri
  * Üs, karekök, mod, asal sayı

Her çözüm "Düşünüyorum" adımları ve net bir "Sonuç" döndürür; böylece model
adım adım düşünmeyi öğrenebilir (ChatGPT/Claude tarzı akıl yürütme).

Kullanım:
    python math_solver.py "2x + 3 = 11"
"""

import ast
import math
import re

__all__ = ["solve", "format_reasoning", "MATH_WORDS"]

NUMBER_WORDS = {
    "sıfır": 0, "bir": 1, "iki": 2, "üç": 3, "dört": 4, "beş": 5, "altı": 6,
    "yedi": 7, "sekiz": 8, "dokuz": 9, "on": 10, "yirmi": 20, "otuz": 30,
    "kırk": 40, "elli": 50, "altmış": 60, "yetmiş": 70, "seksen": 80,
    "doksan": 90, "yüz": 100, "bin": 1000,
}

MATH_WORDS = (
    "kaç", "hesapla", "sonuç", "topla", "çarp", "böl", "çıkar", "yüzde",
    "ortalama", "denklem", "üçgen", "dikdörtgen", "kare", "daire", "alan",
    "çevre", "hız", "kaç saat", "kaç dakika", "indirim", "en büyük",
    "en küçük", "toplamı", "farkı", "oran", "karekök", "üslü", "mod",
    "kaç kilometre", "kaç gram", "kaç litre",
)

_TR_NUMBER_WORDS = re.compile(
    r"\b(" + "|".join(sorted(NUMBER_WORDS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------

def _tr_number(text):
    """Yazıyla yazılmış sayıları rakama çevirir.

    Dikkat: "bir kenarı", "iki kez" gibi ifadelerdeki sayı kelimeleri
    ölçü birimine karışabileceği için yalnızca operatör içeren kısa
    ifadelerde çevrilir.
    """
    stripped = text.strip()
    if len(stripped) > 40 or not re.search(r"\b(artı|eksi|çarpı|bölü|topla)\b",
                                          stripped, re.IGNORECASE):
        return text

    def repl(match):
        word = match.group(0)
        if not word.islower():
            return word
        return str(NUMBER_WORDS[word.lower()])
    return _TR_NUMBER_WORDS.sub(repl, text)


def _fmt(value):
    """Sayıyı okunur biçimde yazar (ondalık varsa kısaltır)."""
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return f"{round(value, 4):g}"
    return str(value)


def _steps_text(steps):
    lines = ["Düşünüyorum:"]
    for i, step in enumerate(steps, 1):
        lines.append(f"{i}) {step}")
    return "\n".join(lines)


def format_reasoning(steps, final):
    """Adımları ve sonucu GPT/Claude tarzı biçimde birleştirir."""
    return f"{_steps_text(steps)}\nSonuç: {final}"


_ALLOWED_NODES = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.Pow,
    ast.UAdd, ast.USub,
)


def _safe_eval(expr):
    """İfadeyi güvenli AST kontrolüyle değerlendirir."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None

    def check(node):
        if isinstance(node, ast.Constant):
            return isinstance(node.value, (int, float))
        if not isinstance(node, _ALLOWED_NODES):
            return False
        return all(check(child) for child in ast.iter_child_nodes(node))

    if not check(tree):
        return None
    try:
        value = eval(compile(tree, "<math_solver>", "eval"), {"__builtins__": {}}, {})
    except Exception:
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return value


# ---------------------------------------------------------------------------
# Çözücüler
# ---------------------------------------------------------------------------

_EXPR_RE = re.compile(
    r"(-?\d+(?:[.,]\d+)?(?:\s*[+\-*/×÷^]\s*-?\d+(?:[.,]\d+)?)+)"
)


def _solve_expression(text):
    match = _EXPR_RE.search(text)
    if not match:
        return None
    low = text.lower()
    cues = ("kaç", "hesapla", "sonuç", "topla", "çarp", "böl", "çıkar",
            "eşittir", "=", "?", "ne kadar")
    outside = (text[:match.start()] + text[match.end():]).strip()
    if not any(cue in low for cue in cues) and re.search(r"[a-zçğıöşü]{2,}", outside, re.I):
        return None
    raw = match.group(1)
    expr = raw.replace("×", "*").replace("÷", "/").replace(",", ".")
    expr = re.sub(r"\s+", "", expr)
    if len(expr) > 60 or expr.count("+") + expr.count("-") + expr.count("*") \
            + expr.count("/") < 1:
        return None
    # Üs işareti ^ -> ** (Python'da XOR olduğu için çeviriyoruz)
    expr = expr.replace("^", "**")
    value = _safe_eval(expr)
    if value is None:
        return None
    pretty = re.sub(r"(?<=[\d)])\*(?=[\d(])", " × ", raw)
    pretty = re.sub(r"(?<=[\d)])/(?=[\d(])", " ÷ ", pretty)
    steps = [
        f"İfadeyi yazıyorum: {pretty}",
        "Öncelik sırasına göre işlemleri uyguluyorum.",
        f"Hesap sonucu: {_fmt(value)}",
    ]
    final = f"{pretty} = {_fmt(value)}"
    return {"kind": "expression", "steps": steps, "final": final, "value": value}


_PERCENT_RE = re.compile(
    r"(?:yüzde\s*)?%?\s*(\d+(?:[.,]\d+)?)\s*(?:'nin|'nun|'ün|'un)?\s*"
    r"(?:yüzde\s*)?(?:i|si)?\s*"
    r"(?:kaç|ne kadar|tutar|kaçtır)?",
    re.IGNORECASE,
)


def _solve_percent(text):
    """'X'in %Y'si kaç', 'yüzde Y kaç' gibi yüzde soruları."""
    low = text.lower()
    if "yüzde" not in low and "%" not in text:
        return None
    # Önce taban sayıyı bul: "240'ın %25'i" / "250 sayısının yüzde 20'si"
    base_match = re.search(r"(\d+(?:[.,]\d+)?)", text)
    pct_match = re.search(r"(?:yüzde\s*(\d+(?:[.,]\d+)?))|(?:%\s*(\d+(?:[.,]\d+)?))",
                           low)
    if not base_match or not pct_match:
        return None
    base = float(base_match.group(1).replace(",", "."))
    pct_raw = pct_match.group(1) or pct_match.group(2)
    pct = float(pct_raw.replace(",", "."))
    if base <= 0 or pct < 0:
        return None
    is_increase = any(word in low for word in
                       ("artış", "artan", "zam", "fazla", "üzerine"))
    is_decrease = any(word in low for word in
                       ("azalış", "düşüş", "indirim", "eksilen", "indirilmiş"))
    part = base * pct / 100.0
    if is_increase:
        result = base + part
        steps = [
            f"Artış oranını buluyorum: %{_fmt(pct)}",
            f"Artış miktarı: {_fmt(base)} × {_fmt(pct)} / 100 = {_fmt(part)}",
            f"Yeni değer: {_fmt(base)} + {_fmt(part)} = {_fmt(result)}",
        ]
        final = f"{_fmt(result)}"
    elif is_decrease:
        result = base - part
        steps = [
            f"Azalış oranını buluyorum: %{_fmt(pct)}",
            f"Azalış miktarı: {_fmt(base)} × {_fmt(pct)} / 100 = {_fmt(part)}",
            f"Yeni değer: {_fmt(base)} - {_fmt(part)} = {_fmt(result)}",
        ]
        final = f"{_fmt(result)}"
    else:
        result = part
        steps = [
            f"Yüzdeyi sayıya çeviriyorum: %{_fmt(pct)} = {_fmt(pct)} / 100",
            f"Çarpıyorum: {_fmt(base)} × {_fmt(pct)} / 100 = {_fmt(result)}",
        ]
        final = f"{_fmt(result)}"
    return {"kind": "percent", "steps": steps, "final": final, "value": result}


_AVG_RE = re.compile(
    r"(\d+(?:\s*,\s*\d+)*)\s*(?:sayı\w*|değer\w*)?\s*"
    r"(?:ortalama\w*|aritmetik ortalaması)\s*(?:kaç|nedir)?",
    re.IGNORECASE,
)


def _solve_average(text):
    match = _AVG_RE.search(text)
    if not match:
        return None
    numbers = [float(n.replace(",", ".")) for n in
               re.findall(r"\d+(?:\.\d+)?", match.group(1).replace(",", " "))]
    if len(numbers) < 2:
        return None
    total = sum(numbers)
    avg = total / len(numbers)
    listed = ", ".join(_fmt(n) for n in numbers)
    steps = [
        f"Değerleri topluyorum: {listed} toplamı {_fmt(total)}",
        f"Adedi sayıyorum: {len(numbers)} sayı",
        f"Bölüyorum: {_fmt(total)} / {len(numbers)} = {_fmt(avg)}",
    ]
    return {"kind": "average", "steps": steps, "final": _fmt(avg), "value": avg}


_EQ_RE = re.compile(
    r"(-?\d*)\s*([a-zçğıöşü])\s*([+\-])\s*(\d+)\s*=\s*(-?\d+)"
    r"(?:\s*([+\-])\s*(\d+))?",
    re.IGNORECASE,
)
_EQ_SIMPLE_RE = re.compile(
    r"(-?\d*)\s*([a-zçğıöşü])\s*=\s*(-?\d+)", re.IGNORECASE
)


def _solve_equation(text):
    """'2x + 3 = 11', 'x + 5 = 12', '3x = 15' gibi denklemler."""
    match = _EQ_RE.search(text)
    if match:
        coef_raw, var, sign, const, right, sign2, const2 = match.groups()
        coef = float(coef_raw) if coef_raw not in ("", "-") else (
            -1.0 if coef_raw == "-" else 1.0
        )
        left_const = float(const)
        right_value = float(right)
        steps = [
            f"Denklemi yazıyorum: {coef_raw or ''}{var} {sign} {const} = {right}"
            + (f" {sign2} {const2}" if sign2 else ""),
            f"Bilinmeyeni yalnız bırakıyorum: {coef_raw or ''}{var} = "
            f"{_fmt(right_value)} {sign if sign == '-' else '-'} {_fmt(left_const)}",
        ]
        rhs = right_value - left_const if sign == "+" else right_value + left_const
        if sign2:
            rhs = rhs - float(const2) if sign2 == "+" else rhs + float(const2)
        steps.append(
            f"{coef_raw or ''}{var} = {_fmt(rhs)}"
        )
        if coef == 0:
            return None
        value = rhs / coef
        steps.append(f"{var} = {_fmt(rhs)} / {_fmt(coef)} = {_fmt(value)}")
        return {"kind": "equation", "steps": steps, "final": f"{var} = {_fmt(value)}",
                "value": value}

    match = _EQ_SIMPLE_RE.search(text)
    if match:
        coef_raw, var, right = match.groups()
        coef = float(coef_raw) if coef_raw not in ("", "-") else (
            -1.0 if coef_raw == "-" else 1.0
        )
        right_value = float(right)
        value = right_value / coef
        steps = [
            f"Denklemi yazıyorum: {coef_raw or ''}{var} = {right}",
            f"Bilinmeyeni yalnız bırakıyorum: {var} = {_fmt(right_value)} / {_fmt(coef)}",
            f"{var} = {_fmt(value)}",
        ]
        return {"kind": "equation", "steps": steps, "final": f"{var} = {_fmt(value)}",
                "value": value}
    return None


_SUM_DIFF_RE = re.compile(
    r"toplam(?:ı)?\s*(\d+).*?fark(?:ı)?\s*(\d+)", re.IGNORECASE
)


def _solve_sum_diff(text):
    """'Toplamı 30, farkı 4 olan iki sayıdan büyüğü kaç?'"""
    match = _SUM_DIFF_RE.search(text)
    if not match:
        return None
    total = float(match.group(1))
    diff = float(match.group(2))
    big = (total + diff) / 2
    small = (total - diff) / 2
    wants_big = "büyük" in text.lower()
    steps = [
        f"Toplam: {_fmt(total)}, fark: {_fmt(diff)}",
        f"Büyük sayı = (toplam + fark) / 2 = ({_fmt(total)} + {_fmt(diff)}) / 2 = {_fmt(big)}",
        f"Küçük sayı = (toplam - fark) / 2 = ({_fmt(total)} - {_fmt(diff)}) / 2 = {_fmt(small)}",
    ]
    final = f"{_fmt(big)}" if wants_big else f"{_fmt(small)}"
    return {"kind": "sum_diff", "steps": steps, "final": final, "value": big}


_RECT_RE = re.compile(
    r"(?:(\d+(?:[.,]\d+)?)\s*(?:metre|m|cm|santim)?\s*[x×]\s*"
    r"(\d+(?:[.,]\d+)?)\s*(?:metre|m|cm|santim)?)", re.IGNORECASE
)


def _solve_geometry(text):
    low = text.lower()
    nums = [float(n.replace(",", ".")) for n in
            re.findall(r"\d+(?:[.,]\d+)?", text)]
    square = "kare" in low
    circle = "daire" in low and ("yarıçap" in low or "r =" in low)
    if not nums:
        return None
    if (square or circle) and len(nums) >= 1:
        a = b = nums[0]
    elif len(nums) >= 2:
        a, b = nums[0], nums[1]
    else:
        return None

    if circle:
        r = a
        if "çevre" in low:
            value = 2 * math.pi * r
            steps = [
                f"Dairenin yarıçapı: {_fmt(r)}",
                f"Çevre = 2 × π × r = 2 × 3,14 × {_fmt(r)} = {_fmt(value)}",
            ]
            return {"kind": "geometry", "steps": steps, "final": _fmt(value),
                    "value": value}
        if "alan" in low:
            value = math.pi * r * r
            steps = [
                f"Dairenin yarıçapı: {_fmt(r)}",
                f"Alan = π × r² = 3,14 × {_fmt(r)}² = {_fmt(value)}",
            ]
            return {"kind": "geometry", "steps": steps, "final": _fmt(value),
                    "value": value}

    if "üçgen" in low and len(nums) >= 2:
        base, height = nums[-2], nums[-1]
        if "çevre" in low and len(nums) >= 3:
            value = nums[0] + nums[1] + nums[2]
            steps = [
                f"Üçgenin kenarları: {_fmt(nums[0])}, {_fmt(nums[1])}, {_fmt(nums[2])}",
                f"Çevre = {_fmt(nums[0])} + {_fmt(nums[1])} + {_fmt(nums[2])} = {_fmt(value)}",
            ]
            return {"kind": "geometry", "steps": steps, "final": _fmt(value),
                    "value": value}
        value = base * height / 2
        steps = [
            f"Üçgenin tabanı: {_fmt(base)}, yüksekliği: {_fmt(height)}",
            f"Alan = (taban × yükseklik) / 2 = ({_fmt(base)} × {_fmt(height)}) / 2 = {_fmt(value)}",
        ]
        return {"kind": "geometry", "steps": steps, "final": _fmt(value),
                "value": value}

    if any(word in low for word in ("dikdörtgen", "kare", "dikdortgen")):
        if "çevre" in low:
            value = 4 * a if square else 2 * (a + b)
            steps = [
                (f"Karenin bir kenarı: {_fmt(a)}"
                 if square else
                 f"Dikdörtgenin kenarları: {_fmt(a)} ve {_fmt(b)}"),
                (f"Çevre = 4 × {_fmt(a)} = {_fmt(value)}" if square else
                 f"Çevre = 2 × ({_fmt(a)} + {_fmt(b)}) = {_fmt(value)}"),
            ]
            return {"kind": "geometry", "steps": steps, "final": _fmt(value),
                    "value": value}
        if "alan" in low:
            value = a * a if square else a * b
            steps = [
                (f"Karenin bir kenarı: {_fmt(a)}" if square else
                 f"Dikdörtgenin kenarları: {_fmt(a)} ve {_fmt(b)}"),
                (f"Alan = {_fmt(a)}² = {_fmt(value)}" if square else
                 f"Alan = {_fmt(a)} × {_fmt(b)} = {_fmt(value)}"),
            ]
            return {"kind": "geometry", "steps": steps, "final": _fmt(value),
                    "value": value}
    return None


_SPEED_RE = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(?:km|kilometre|m)\s*/\s*(?:saat|sa)\b", re.IGNORECASE
)


def _solve_speed(text):
    low = text.lower()
    match = _SPEED_RE.search(text)
    if not match:
        return None
    speed = float(match.group(1).replace(",", "."))
    nums = [float(n.replace(",", ".")) for n in
            re.findall(r"\d+(?:[.,]\d+)?", text)]
    if len(nums) < 2:
        return None
    other = nums[1] if nums[0] == speed else nums[0]
    asks_distance = "kaç km" in low or "kaç kilometre" in low or "mesafe" in low
    if asks_distance:
        hours = other
        distance = speed * hours
        steps = [
            f"Hız: {_fmt(speed)} km/sa, süre: {_fmt(hours)} saat",
            f"Mesafe = hız × süre = {_fmt(speed)} × {_fmt(hours)} = {_fmt(distance)} km",
        ]
        return {"kind": "speed", "steps": steps, "final": f"{_fmt(distance)} km",
                "value": distance}
    asks_time = "kaç saat" in low or "ne kadar sürer" in low or "süre" in low
    if asks_time and speed:
        distance = other
        hours = distance / speed
        steps = [
            f"Hız: {_fmt(speed)} km/sa, mesafe: {_fmt(distance)} km",
            f"Süre = mesafe / hız = {_fmt(distance)} / {_fmt(speed)} = {_fmt(hours)} saat",
        ]
        return {"kind": "speed", "steps": steps, "final": f"{_fmt(hours)} saat",
                "value": hours}
    return None


_DISCOUNT_RE = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(?:tl|₺|lira)?\s*(?:lık|lik|lu|lu)?\s*"
    r".*?%(\d+(?:[.,]\d+)?)", re.IGNORECASE
)


def _solve_discount(text):
    low = text.lower()
    if "indirim" not in low and "zam" not in low and "üzerine" not in low:
        return None
    match = _DISCOUNT_RE.search(text)
    if not match:
        nums = [float(n.replace(",", ".")) for n in
                re.findall(r"\d+(?:[.,]\d+)?", text)]
        if len(nums) < 2:
            return None
        price, pct = nums[0], nums[1]
    else:
        price = float(match.group(1).replace(",", "."))
        pct = float(match.group(2).replace(",", "."))
    discount = price * pct / 100
    is_discount = "indirim" in low
    if is_discount:
        final_price = price - discount
        steps = [
            f"İndirim tutarı: {_fmt(price)} × {_fmt(pct)} / 100 = {_fmt(discount)}",
            f"Ödeme: {_fmt(price)} - {_fmt(discount)} = {_fmt(final_price)}",
        ]
        final = f"{_fmt(final_price)} TL"
    else:
        final_price = price + discount
        steps = [
            f"Eklenen tutar: {_fmt(price)} × {_fmt(pct)} / 100 = {_fmt(discount)}",
            f"Yeni fiyat: {_fmt(price)} + {_fmt(discount)} = {_fmt(final_price)}",
        ]
        final = f"{_fmt(final_price)} TL"
    return {"kind": "discount", "steps": steps, "final": final, "value": final_price}


_SEQ_RE = re.compile(
    r"(\d+)\s*['’]?\s*(?:den|ile|dan)\s*(\d+)\s*['’]?\s*(?:e|a)?\s*"
    r"(?:arasındaki|arasindaki)?\s*(?:kadar)?\s*"
    r"(?:tamamı|tamami|toplamı|toplami)?", re.IGNORECASE
)


def _solve_sequence_sum(text):
    low = text.lower()
    if "toplam" not in low and "toplamı" not in low:
        return None
    match = _SEQ_RE.search(text)
    if not match:
        return None
    start, end = int(match.group(1)), int(match.group(2))
    if end < start or end - start > 20000:
        return None
    count = end - start + 1
    total = (start + end) * count / 2
    steps = [
        f"Başlangıç: {_fmt(start)}, bitiş: {_fmt(end)}",
        f"Terim sayısı: {_fmt(end)} - {_fmt(start)} + 1 = {_fmt(count)}",
        f"Toplam = (ilk + son) × adet / 2 = ({_fmt(start)} + {_fmt(end)}) × {_fmt(count)} / 2 = {_fmt(total)}",
    ]
    return {"kind": "sequence", "steps": steps, "final": _fmt(total), "value": total}


_MINMAX_RE = re.compile(
    r"(\d+(?:\s*,\s*\d+){2,})\s*(?:değer(?:in)?|sayı(?:ların)?)?\s*"
    r"(?:en büyüğü|en küçüğü)?",
    re.IGNORECASE,
)


def _solve_minmax(text):
    low = text.lower()
    if "en büyü" not in low and "en küçü" not in low:
        return None
    match = _MINMAX_RE.search(text)
    if not match:
        return None
    numbers = [float(n) for n in re.findall(r"\d+", match.group(1))]
    if len(numbers) < 2:
        return None
    if "en büyü" in low:
        value = max(numbers)
        label = "En büyük"
    elif "en küçü" in low:
        value = min(numbers)
        label = "En küçük"
    else:
        return None
    listed = ", ".join(_fmt(n) for n in numbers)
    steps = [
        f"Değerleri karşılaştırıyorum: {listed}",
        f"{label} değer: {_fmt(value)}",
    ]
    return {"kind": "minmax", "steps": steps, "final": _fmt(value), "value": value}


_RATIO_RE = re.compile(
    r"(\d+)\s*(?:kişi|kişiden|kişinin)?\s*.*?(\d+)\s*"
    r"(?:gün|saat)(?:de|da|te|te|ler|ün|i)?",
    re.IGNORECASE,
)


def _solve_proportion(text):
    low = text.lower()
    if "oran" not in low and "kaç gün" not in low and "kaç saat" not in low:
        return None
    match = _RATIO_RE.search(text)
    if not match:
        return None
    a, b = int(match.group(1)), int(match.group(2))
    nums = [int(n) for n in re.findall(r"\d+", text)]
    if len(nums) < 3:
        return None
    target = nums[2]
    # a kişi b sürede, target kişi kaç sürede?
    result = a * b / target if target else None
    if result is None:
        return None
    unit = "gün" if "gün" in low else "saat"
    steps = [
        f"{a} kişi {b} {unit}de işi bitiriyor",
        f"1 kişi {b} × {a} = {a * b} birim sürede yapar",
        f"{target} kişi {a * b} / {target} = {_fmt(result)} {unit}de bitirir",
    ]
    return {"kind": "proportion", "steps": steps, "final": f"{_fmt(result)}",
            "value": result}


_UNIT_RE = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(km|kilometre|m|metre|kg|kilogram|gr|gram|"
    r"l|litre|saat|dk|dakika|sa)\b",
    re.IGNORECASE,
)


def _solve_units(text):
    low = text.lower()
    if "kaç" not in low:
        return None
    match = _UNIT_RE.search(text)
    if not match:
        return None
    value = float(match.group(1).replace(",", "."))
    unit = match.group(2).lower()
    table = {
        "km": ("kilometre", 1000, "metre"),
        "kilometre": ("kilometre", 1000, "metre"),
        "m": ("metre", 100, "santimetre"),
        "metre": ("metre", 100, "santimetre"),
        "kg": ("kilogram", 1000, "gram"),
        "kilogram": ("kilogram", 1000, "gram"),
        "gr": ("gram", 1000, "miligram"),
        "gram": ("gram", 1000, "miligram"),
        "l": ("litre", 1000, "mililitre"),
        "litre": ("litre", 1000, "mililitre"),
        "saat": ("saat", 60, "dakika"),
        "sa": ("saat", 60, "dakika"),
        "dk": ("dakika", 60, "saniye"),
        "dakika": ("dakika", 60, "saniye"),
    }
    if unit not in table:
        return None
    name, factor, target = table[unit]
    result = value * factor
    steps = [
        f"1 {name} = {factor} {target}",
        f"{_fmt(value)} × {factor} = {_fmt(result)} {target}",
    ]
    return {"kind": "unit", "steps": steps, "final": f"{_fmt(result)} {target}",
            "value": result}


_POWER_RE = re.compile(
    r"(\d+)\s*(?:\^|\*\*|üslü|üzeri|kuvveti|\bin\s?c\ti\b|\bin\s?kare\b)\s*(\d+)",
    re.IGNORECASE,
)
_SQRT_RE = re.compile(
    r"(?:(\d+)\s*sayısının\s*karekök(?:ü)?|karekök(?:ü)?\s*(\d+)|√\s*(\d+))",
    re.IGNORECASE,
)
_MOD_RE = re.compile(
    r"(\d+)\s*sayısının\s*(\d+)\s*ile\s*bölümünden\s*kalan"
    r"|(\d+)\s*(?:mod|modulo|kalanı|kalan|kalır)\s*(\d+)",
    re.IGNORECASE,
)


def _solve_power(text):
    match = _POWER_RE.search(text)
    if match:
        base, exp = int(match.group(1)), int(match.group(2))
        if exp > 12:
            return None
        value = base ** exp
        steps = [
            f"Üssü yazıyorum: {base}^{exp}",
            f"{base} sayısını {exp} kez çarpıyorum: {_fmt(value)}",
        ]
        return {"kind": "power", "steps": steps, "final": _fmt(value), "value": value}
    match = _SQRT_RE.search(text)
    if match:
        number = int(match.group(1) or match.group(2) or match.group(3))
        root = math.isqrt(number)
        exact = root * root == number
        steps = [
            f"{number} sayısının kareköküne bakıyorum",
            f"{root} × {root} = {root * root}",
        ]
        final = _fmt(root) if exact else f"yaklaşık {_fmt(round(root, 2))}"
        return {"kind": "power", "steps": steps, "final": final, "value": root}
    match = _MOD_RE.search(text)
    if match:
        if match.group(1) and match.group(2):
            a, b = int(match.group(1)), int(match.group(2))
        else:
            a, b = int(match.group(3)), int(match.group(4))
        if b == 0:
            return None
        value = a % b
        steps = [
            f"{a} sayısını {b} ile bölüyorum",
            f"Kalan: {_fmt(value)}",
        ]
        return {"kind": "power", "steps": steps, "final": _fmt(value), "value": value}
    return None


_AGE_RE = re.compile(
    r"(\d+)\s*yaşında.*?(\d+)\s*yıl", re.IGNORECASE
)


def _solve_age(text):
    low = text.lower()
    if "yaş" not in low:
        return None
    match = _AGE_RE.search(text)
    if not match:
        return None
    current, years = int(match.group(1)), int(match.group(2))
    future = current + years
    steps = [
        f"Şu anki yaş: {current}",
        f"{years} yıl sonra: {current} + {years} = {future}",
    ]
    return {"kind": "age", "steps": steps, "final": f"{future}", "value": future}


# ---------------------------------------------------------------------------
# Ana giriş noktası
# ---------------------------------------------------------------------------

_SOLVERS = (
    _solve_expression,
    _solve_equation,
    _solve_sum_diff,
    _solve_average,
    _solve_geometry,
    _solve_speed,
    _solve_discount,
    _solve_sequence_sum,
    _solve_minmax,
    _solve_percent,
    _solve_proportion,
    _solve_units,
    _solve_age,
    _solve_power,
)


def solve(text):
    """Metindeki matematik sorusunu çözer.

    Döndürür: {"kind", "steps", "final", "value"} veya None.
    """
    if not text:
        return None
    normalized = _tr_number(str(text))
    for solver in _SOLVERS:
        try:
            result = solver(normalized)
        except Exception:
            result = None
        if result:
            return result
    return None


if __name__ == "__main__":
    import sys

    samples = [
        "10 + 90 kaç?",
        "2x + 3 = 11",
        "240'ın %25'i kaç?",
        "3, 7, 11 sayılarının ortalaması kaç?",
        "6 dikdörtgenin alanı kaç?",
        "80 km/sa hızla 3 saat kaç km yol alınır?",
        "500 TL'lik ürün %20 indirim kaç TL?",
        "1'den 100'e kadar sayıların toplamı kaç?",
        "12, 5, 9, 3'ün en büyüğü kaç?",
        "2 kilometre kaç metredir?",
    ]
    if len(sys.argv) > 1:
        samples = sys.argv[1:]
    for sample in samples:
        result = solve(sample)
        print("=" * 60)
        print("SORU:", sample)
        if not result:
            print("ÇÖZÜLEMEDİ")
            continue
        print(format_reasoning(result["steps"], result["final"]))
