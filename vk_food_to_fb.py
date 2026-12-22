import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytesseract
import requests
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

DEFAULT_VK_GROUP = "gotovimsdavoi"
DEFAULT_VK_OWNER_ID = "-233024609"
FB_GRAPH_VERSION = "v25.0"
VK_API_VERSION = "5.199"
MAX_POSTED_IDS = 300

GEMINI_MODELS = [
    "gemini-flash-lite-latest",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-latest",
]

CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
# Letters unique to Cyrillic (not Latin homoglyphs like а/е/о/р/с/х) to avoid Tesseract false-positives on English text
UNIQUE_CYRILLIC_RE = re.compile(r"[бвгджзийклмнптфцчшщъыьэюяёБВГДЖЗИЙКЛМНПТФЦЧШЩЪЫЬЭЮЯЁ]")
ENGAGEMENT_BAIT_RE = re.compile(
    r"\b(like|share|comment|follow|subscribe|tag a friend|tag someone|smash that)\b",
    re.IGNORECASE,
)

FONT_CANDIDATES = [
    "/usr/share/fonts/Montserrat-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
]


def redact(text: str, secrets: list[str]) -> str:
    res = text
    for s in secrets:
        if s and len(s) >= 6:
            res = res.replace(s, "[REDACTED]")
    return res


def strip_cyrillic_and_urls(text: str) -> str:
    cleaned = re.sub(r"[\u0400-\u04FF]+", "", text or "")
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def load_bold_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# VK API Monitoring
# ---------------------------------------------------------------------------

def vk_get(endpoint: str, params: dict[str, Any], vk_token: str, secrets: list[str]) -> dict[str, Any]:
    url = f"https://api.vk.com/method/{endpoint}"
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            r = requests.get(
                url,
                params={**params, "access_token": vk_token, "v": VK_API_VERSION},
                timeout=20,
            )
            r.raise_for_status()
            data = r.json()
            if "error" in data:
                err = data["error"]
                raise RuntimeError(f"VK API {err.get('error_code')}: {err.get('error_msg')}")
            return data.get("response") or {}
        except Exception as exc:
            last_err = exc
            if attempt < 2:
                time.sleep(1.5 * (2**attempt))
    raise RuntimeError(redact(f"VK {endpoint} failed: {last_err}", secrets))


def resolve_owner_id(vk_token: str, env_owner: str | None, secrets: list[str]) -> int:
    if env_owner and env_owner.lstrip("-").isdigit():
        val = int(env_owner)
        return val if val < 0 else -val
    resp = vk_get("groups.getById", {"group_id": DEFAULT_VK_GROUP}, vk_token, secrets)
    groups = resp.get("groups") or []
    if not groups:
        raise RuntimeError(f"Could not resolve VK group @{DEFAULT_VK_GROUP}")
    return -int(groups[0]["id"])


def best_photo_url(photo_obj: dict[str, Any]) -> str | None:
    orig = photo_obj.get("orig_photo") or {}
    if isinstance(orig, dict) and orig.get("url"):
        return str(orig["url"])
    sizes = photo_obj.get("sizes") or []
    if not sizes:
        return None
    best = max(sizes, key=lambda s: int(s.get("width", 0)) * int(s.get("height", 0)))
    return str(best.get("url") or "") or None


def fetch_vk_items(owner_id: int, vk_token: str, secrets: list[str]) -> list[dict[str, Any]]:
    wall = vk_get("wall.get", {"owner_id": owner_id, "count": 15}, vk_token, secrets)
    try:
        vids = vk_get("video.get", {"owner_id": owner_id, "count": 15}, vk_token, secrets)
    except Exception as exc:
        print(f"[warn] video.get skipped: {redact(str(exc), secrets)}", file=sys.stderr)
        vids = {"items": []}

    items: list[dict[str, Any]] = []
    seen_video_keys: set[str] = set()

    for post in wall.get("items") or []:
        if post.get("marked_as_ads") == 1 or post.get("is_pinned") == 1:
            continue
        post_id = post.get("id")
        if not post_id:
            continue
        text = (post.get("text") or "").strip()
        date_ts = int(post.get("date") or 0)
        atts = post.get("attachments") or []

        videos = [a["video"] for a in atts if a.get("type") == "video" and isinstance(a.get("video"), dict)]
        photos = [best_photo_url(a["photo"]) for a in atts if a.get("type") == "photo" and isinstance(a.get("photo"), dict)]
        photo_urls = [u for u in photos if u]

        if videos:
            v = videos[0]
            v_owner = v.get("owner_id", owner_id)
            v_id = v.get("id")
            v_key = f"vid_{v_owner}_{v_id}"
            seen_video_keys.add(v_key)
            prefix = "clip" if v.get("type") == "short_video" else "video"
            v_url = f"https://vk.com/{prefix}{v_owner}_{v_id}"
            caption_src = text or (v.get("description") or v.get("title") or "")
            items.append({
                "id": f"wall_{post_id}",
                "alt_ids": [v_key],
                "kind": "video",
                "date": date_ts,
                "url": v_url,
                "player": v.get("player") or "",
                "caption": caption_src,
                "title": (v.get("title") or "").strip(),
            })
        elif photo_urls:
            items.append({
                "id": f"wall_{post_id}",
                "alt_ids": [],
                "kind": "photos",
                "date": date_ts,
                "photo_urls": photo_urls,
                "caption": text,
                "title": "",
            })

    for v in vids.get("items") or []:
        v_owner = v.get("owner_id", owner_id)
        v_id = v.get("id")
        if not v_id:
            continue
        v_key = f"vid_{v_owner}_{v_id}"
        if v_key in seen_video_keys:
            continue
        prefix = "clip" if v.get("type") == "short_video" else "video"
        items.append({
            "id": v_key,
            "alt_ids": [],
            "kind": "video",
            "date": int(v.get("date") or 0),
            "url": f"https://vk.com/{prefix}{v_owner}_{v_id}",
            "player": v.get("player") or "",
            "caption": (v.get("description") or v.get("title") or "").strip(),
            "title": (v.get("title") or "").strip(),
        })

    items.sort(key=lambda x: x["date"])
    return items


# ---------------------------------------------------------------------------
# Gemini Flash Calls (Vision OCR + Text Translation + Food Captioning)
# ---------------------------------------------------------------------------

def call_gemini(parts: list[dict[str, Any]], gemini_key: str | None, secrets: list[str], temp: float = 0.2) -> str | None:
    if not gemini_key:
        return None
    for model in GEMINI_MODELS:
        for attempt in range(2):
            try:
                r = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    headers={"Content-Type": "application/json", "x-goog-api-key": gemini_key},
                    json={
                        "contents": [{"parts": parts}],
                        "generationConfig": {"maxOutputTokens": 1600, "temperature": temp},
                    },
                    timeout=35,
                )
                if r.status_code == 200:
                    cand = (r.json().get("candidates") or [{}])[0]
                    if cand.get("finishReason") == "STOP":
                        text_parts = [
                            p.get("text", "")
                            for p in (cand.get("content") or {}).get("parts") or []
                            if isinstance(p, dict) and not p.get("thought") and p.get("text")
                        ]
                        txt = "".join(text_parts).strip()
                        if txt:
                            return txt
                    break
                if r.status_code in (429, 500, 503):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                break
            except Exception as exc:
                print(f"[warn] Gemini {model} failed: {redact(str(exc), secrets)}", file=sys.stderr)
                break
    return None


def translate_lines_fallback(ru_texts: list[str], gemini_key: str | None, secrets: list[str]) -> list[str]:
    if not ru_texts:
        return []
    prompt = (
        "Translate each Russian food card text snippet into crisp, concise USA English (convert г/мл to oz/lb/cup naturally). "
        "Return ONLY a JSON array of English strings in the same order with ZERO Cyrillic characters:\n"
        f"{json.dumps(ru_texts, ensure_ascii=False)}"
    )
    raw = call_gemini([{"text": prompt}], gemini_key, secrets, temp=0.2)
    if raw:
        m = re.search(r"\[[\s\S]*\]", raw)
        if m:
            try:
                parsed = json.loads(m.group(0))
                if isinstance(parsed, list) and len(parsed) == len(ru_texts):
                    return [strip_cyrillic_and_urls(str(x)) or "Cooking Step" for x in parsed]
            except Exception:
                pass

    out: list[str] = []
    for txt in ru_texts:
        en = ""
        try:
            from deep_translator import GoogleTranslator
            en = GoogleTranslator(source="ru", target="en").translate(txt[:400]) or ""
        except Exception:
            pass
        out.append(strip_cyrillic_and_urls(en) or "Cooking Step")
    return out


def format_food_caption(raw_text: str) -> str:
    cleaned = strip_cyrillic_and_urls(raw_text)
    raw_tags = re.findall(r"#[A-Za-z0-9_]+", cleaned)
    body = re.sub(r"#[A-Za-z0-9_]+", "", cleaned)
    lines = [
        re.sub(r"[ \t]+", " ", ln).strip()
        for ln in body.splitlines()
        if ln.strip() and not ENGAGEMENT_BAIT_RE.search(ln)
    ]
    body_text = "\n".join(lines).strip() or "Rich, comforting homemade dish made simple—tender, savory, and ready to serve!"

    seen: set[str] = set()
    tags: list[str] = []
    for tag in raw_tags:
        low = tag.lower()
        if low not in seen:
            seen.add(low)
            tags.append(tag)
        if len(tags) == 8:
            break
    for fallback_tag in ("#easyrecipes", "#homecooking", "#quickmeals", "#dinnerideas", "#comfortfood", "#foodreels"):
        if len(tags) >= 5:
            break
        if fallback_tag.lower() not in seen:
            seen.add(fallback_tag.lower())
            tags.append(fallback_tag)

    return f"{body_text}\n\n{' '.join(tags[:8])}"[:2000]


def generate_food_caption(ru_caption: str, ocr_en_lines: list[str], gemini_key: str | None, secrets: list[str]) -> str:
    context = "\n".join([ru_caption or "", *ocr_en_lines]).strip()[:2600]
    prompt = (
        "Turn this Russian cooking post/recipe into a warm, appetizing, high-performing English Facebook caption targeting USA & Tier-1 audiences.\n"
        "Requirements:\n"
        "- Strong, relatable opening hook about the dish.\n"
        "- If ingredients or steps are present, include a clean US-friendly summary (convert г/мл naturally).\n"
        "- Blank line followed by 5 to 8 relevant English food hashtags (e.g. #easyrecipes #homecooking #comfortfood #dinnerideas #quickmeals).\n"
        "- Strictly Facebook Policy-Safe: ZERO engagement bait (never ask to like, share, comment, follow, or subscribe).\n"
        "- ZERO Russian/Cyrillic characters and ZERO URLs.\n"
        "Return ONLY the final caption and hashtags.\n\n"
        f"Source content:\n{context or 'Delicious homemade comfort food recipe'}"
    )
    raw = call_gemini([{"text": prompt}], gemini_key, secrets, temp=0.7)
    if raw and len(re.findall(r"#[A-Za-z0-9_]+", raw)) >= 3:
        return format_food_caption(raw)

    translated = ""
    if ru_caption:
        try:
            from deep_translator import GoogleTranslator
            translated = GoogleTranslator(source="auto", target="en").translate(ru_caption[:1200]) or ""
        except Exception:
            pass
    fallback_body = strip_cyrillic_and_urls(translated) or "Savory homemade cooking made easy step by step!"
    return format_food_caption(f"{fallback_body}\n\n#easyrecipes #homecooking #quickmeals #dinnerideas #comfortfood #cookingreels")


# ---------------------------------------------------------------------------
# Seamless Photo Russian -> English Text Replacement (Gemini Vision + Tesseract)
# ---------------------------------------------------------------------------

def hex_to_rgb(hex_str: str | None, default: tuple[int, int, int]) -> tuple[int, int, int]:
    h = (hex_str or "").strip().lstrip("#")
    if len(h) == 6:
        try:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
        except Exception:
            pass
    return default


def sample_local_bg(arr: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> tuple[int, int, int]:
    h, w, _ = arr.shape
    ring: list[np.ndarray] = []
    if y1 >= 2:
        ring.append(arr[max(0, y1 - 3):y1, max(0, x1):min(w, x2)].reshape(-1, 3))
    if y2 + 2 < h:
        ring.append(arr[y2:min(h, y2 + 3), max(0, x1):min(w, x2)].reshape(-1, 3))
    if x1 >= 2:
        ring.append(arr[max(0, y1):min(h, y2), max(0, x1 - 3):x1].reshape(-1, 3))
    if x2 + 2 < w:
        ring.append(arr[max(0, y1):min(h, y2), x2:min(w, x2 + 3)].reshape(-1, 3))
    if not ring:
        patch = arr[max(0, y1):min(h, y2), max(0, x1):min(w, x2)].reshape(-1, 3)
        if len(patch) == 0:
            return (255, 255, 255)
        med = np.median(patch, axis=0)
        return (int(med[0]), int(med[1]), int(med[2]))
    samples = np.concatenate(ring, axis=0)
    lum = samples.mean(axis=1)
    bright = samples[lum >= np.percentile(lum, 70)]
    chosen = np.median(bright if len(bright) > 0 else samples, axis=0)
    rgb = (int(chosen[0]), int(chosen[1]), int(chosen[2]))
    if min(rgb) >= 242:
        return (255, 255, 255)
    return rgb


def refine_white_banner_bounds(arr: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> tuple[int, int, int, int]:
    """Expand/snap box within a bright banner so 100% of dark Russian glyph ascenders/descenders are covered cleanly."""
    h, w, _ = arr.shape
    gray = arr.mean(axis=2)
    # Inspect a tight margin around Gemini's box to capture every line/descender inside the white pill without hitting background props
    sx1, sy1 = max(0, x1 - 10), max(0, y1 - 10)
    sx2, sy2 = min(w, x2 + 10), min(h, y2 + 14)
    sub = gray[sy1:sy2, sx1:sx2]
    if sub.size == 0:
        return x1, y1, x2, y2
    # White banner rows have very bright background (>235) with dark text pixels (<150)
    row_max = np.percentile(sub, 92, axis=1)
    bright_rows = row_max > 225
    if not np.any(bright_rows):
        return x1, y1, x2, y2

    dark_mask = (sub < 160) & bright_rows[:, None]
    ys, xs = np.where(dark_mask)
    if len(ys) == 0:
        return x1, y1, x2, y2

    nx1 = min(x1, sx1 + int(xs.min()) - 8)
    ny1 = min(y1, sy1 + int(ys.min()) - 6)
    nx2 = max(x2, sx1 + int(xs.max()) + 8)
    ny2 = max(y2, sy1 + int(ys.max()) + 8)
    return max(0, nx1), max(0, ny1), min(w, nx2), min(h, ny2)


def wrap_and_fit_text(draw: ImageDraw.ImageDraw, text: str, max_w: int, max_h: int) -> tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, list[str], int, list[int], list[int]]:
    # Preserve explicit line breaks when helpful, or dynamically re-wrap to fill box cleanly at max readable font size
    start_size = max(14, min(74, int(max_h * 0.44)))
    for size in range(start_size, 9, -2):
        font = load_bold_font(size)
        words = text.replace("\n", " ").split()
        if not words:
            return font, [""], 2, [0], [0]
        lines: list[str] = []
        cur = words[0]
        bad = False
        for w in words[1:]:
            test = f"{cur} {w}"
            bb = draw.textbbox((0, 0), test, font=font)
            if (bb[2] - bb[0]) <= max_w:
                cur = test
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)

        widths: list[int] = []
        heights: list[int] = []
        for ln in lines:
            bb = draw.textbbox((0, 0), ln, font=font)
            lw, lh = bb[2] - bb[0], bb[3] - bb[1]
            if lw > max_w:
                bad = True
                break
            widths.append(lw)
            heights.append(lh)
        if bad:
            continue
        spacing = max(3, int(size * 0.24))
        total_h = sum(heights) + spacing * max(0, len(lines) - 1)
        if total_h <= max_h:
            return font, lines, spacing, widths, heights

    font = load_bold_font(10)
    bb = draw.textbbox((0, 0), text, font=font)
    return font, [text], 2, [bb[2] - bb[0]], [bb[3] - bb[1]]


def paint_seamless_replacement(img: Image.Image, box: tuple[int, int, int, int], en_text: str, bg_rgb: tuple[int, int, int], fg_rgb: tuple[int, int, int], kind: str) -> None:
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if bw < 16 or bh < 12:
        return
    draw = ImageDraw.Draw(img)
    rad = max(6, min(20, int(min(bw, bh) * 0.18))) if kind == "banner" else 4
    # Exact matched surface fill with zero jarring gray outline borders
    draw.rounded_rectangle([x1, y1, x2, y2], radius=rad, fill=bg_rgb)
    if not en_text:
        return

    pad_x = max(8, int(bw * 0.03))
    pad_y = max(4, int(bh * 0.06))
    font, lines, spacing, widths, heights = wrap_and_fit_text(draw, en_text, max(12, bw - 2 * pad_x), max(10, bh - 2 * pad_y))
    total_h = sum(heights) + spacing * max(0, len(lines) - 1)
    cy = y1 + (bh - total_h) / 2.0 - 1.0
    for idx, ln in enumerate(lines):
        # Adjust for PIL top-bearing offset so text sits optically centered
        bb = draw.textbbox((0, 0), ln, font=font)
        cx = x1 + (bw - widths[idx]) / 2.0 - bb[0]
        draw.text((cx, cy - bb[1]), ln, font=font, fill=fg_rgb)
        cy += heights[idx] + spacing


def detect_photo_regions_gemini(img_bytes: bytes, gemini_key: str | None, secrets: list[str]) -> list[dict[str, Any]]:
    b64 = base64.b64encode(img_bytes).decode("ascii")
    prompt = (
        "Detect EVERY single region containing Russian/Cyrillic text in this photo (both main recipe banner cards AND any background bottle/package labels).\n"
        "For each distinct Russian text block/card, return a JSON object with:\n"
        '- "box_2d": [ymin, xmin, ymax, xmax] in 0..1000 normalized coordinates covering ALL lines of that Russian text block.\n'
        '- "kind": "banner" or "label"\n'
        '- "bg_hex": exact hex color of the surface immediately behind the Russian text (e.g. "#FFFFFF")\n'
        '- "text_hex": exact hex color of the Russian text (e.g. "#000000")\n'
        '- "ru_text": exact Russian text\n'
        '- "en_text": concise, natural USA English translation matching the length/line count of the Russian text (or short 1-2 word English label for background package/bottle labels).\n'
        "Return ONLY a valid JSON array (or [] if zero Cyrillic text exists)."
    )
    raw = call_gemini(
        [{"inline_data": {"mime_type": "image/jpeg", "data": b64}}, {"text": prompt}],
        gemini_key,
        secrets,
        temp=0.1,
    )
    if not raw:
        return []
    m = re.search(r"\[[\s\S]*\]", raw)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
        if isinstance(data, list):
            return [x for x in data if isinstance(x, dict) and isinstance(x.get("box_2d"), list) and len(x["box_2d"]) == 4]
    except Exception:
        pass
    return []


def tesseract_cyrillic_blocks(img: Image.Image) -> list[dict[str, Any]]:
    """Fast local Russian OCR safety check to catch any missed Cyrillic text anywhere on the image."""
    try:
        data = pytesseract.image_to_data(img, lang="rus", output_type=pytesseract.Output.DICT)
    except Exception as exc:
        print(f"[warn] Tesseract rus check skipped: {exc}", file=sys.stderr)
        return []

    lines_map: dict[tuple[int, int, int], dict[str, Any]] = {}
    n = len(data.get("text") or [])
    for i in range(n):
        word = (data["text"][i] or "").strip()
        try:
            conf = float(data["conf"][i])
        except Exception:
            conf = -1.0
        if not word or conf < 40 or not CYRILLIC_RE.search(word):
            continue
        x, y, bw, bh = int(data["left"][i]), int(data["top"][i]), int(data["width"][i]), int(data["height"][i])
        key = (int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i]))
        if key not in lines_map:
            lines_map[key] = {"x1": x, "y1": y, "x2": x + bw, "y2": y + bh, "words": [word]}
        else:
            entry = lines_map[key]
            entry["x1"] = min(entry["x1"], x)
            entry["y1"] = min(entry["y1"], y)
            entry["x2"] = max(entry["x2"], x + bw)
            entry["y2"] = max(entry["y2"], y + bh)
            entry["words"].append(word)

    # Merge stacked adjacent Russian lines into single clean blocks
    ordered = sorted(lines_map.values(), key=lambda g: (g["y1"], g["x1"]))
    merged: list[dict[str, Any]] = []
    for ln in ordered:
        txt = " ".join(ln["words"])
        lh = max(1, ln["y2"] - ln["y1"])
        lw = max(1, ln["x2"] - ln["x1"])
        cx = (ln["x1"] + ln["x2"]) / 2.0
        placed = False
        for g in merged:
            gh = max(1, g["y2"] - g["y1"])
            gw = max(1, g["x2"] - g["x1"])
            gcx = (g["x1"] + g["x2"]) / 2.0
            overlap_x = min(g["x2"], ln["x2"]) - max(g["x1"], ln["x1"])
            gap_y = ln["y1"] - g["y2"]
            if (overlap_x > 0 or abs(cx - gcx) <= 0.4 * max(lw, gw)) and (-0.3 * max(lh, gh) <= gap_y <= 0.8 * max(lh, gh)):
                g["x1"] = min(g["x1"], ln["x1"])
                g["y1"] = min(g["y1"], ln["y1"])
                g["x2"] = max(g["x2"], ln["x2"])
                g["y2"] = max(g["y2"], ln["y2"])
                g["text"] += " " + txt
                placed = True
                break
        if not placed:
            merged.append({"x1": ln["x1"], "y1": ln["y1"], "x2": ln["x2"], "y2": ln["y2"], "text": txt})
    # Keep only blocks that genuinely contain Cyrillic-specific characters
    return [b for b in merged if UNIQUE_CYRILLIC_RE.search(b["text"])]


def boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return False
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return (inter / area_b) > 0.15


def process_photo(url: str, idx: int, work_dir: Path, gemini_key: str | None, secrets: list[str]) -> tuple[Path, list[str]]:
    raw_path = work_dir / f"raw_{idx:02d}.jpg"
    out_path = work_dir / f"clean_{idx:02d}.jpg"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    raw_path.write_bytes(r.content)

    img = ImageOps.exif_transpose(Image.open(raw_path)).convert("RGB")
    w, h = img.size
    norm_buf_path = work_dir / f"norm_{idx:02d}.jpg"
    img.save(norm_buf_path, format="JPEG", quality=94)

    arr = np.array(img)
    regions = detect_photo_regions_gemini(norm_buf_path.read_bytes(), gemini_key, secrets)
    # Paint background labels BEFORE main recipe banners so bottle labels never clip banner text
    regions.sort(key=lambda r: 0 if str(r.get("kind") or "banner").lower() != "banner" else 1)
    en_collected: list[str] = []
    covered_boxes: list[tuple[int, int, int, int]] = []

    for reg in regions:
        ym1, xm1, ym2, xm2 = [float(v) for v in reg["box_2d"]]
        kind = str(reg.get("kind") or "banner").lower()
        extra_pad_y = max(14, int(h * 0.014)) if kind != "banner" else max(6, int(h * 0.008))
        x1 = max(0, int(xm1 / 1000.0 * w) - max(8, int(w * 0.008)))
        y1 = max(0, int(ym1 / 1000.0 * h) - extra_pad_y)
        x2 = min(w, int(xm2 / 1000.0 * w) + max(8, int(w * 0.008)))
        y2 = min(h, int(ym2 / 1000.0 * h) + extra_pad_y)

        if kind == "banner":
            x1, y1, x2, y2 = refine_white_banner_bounds(arr, x1, y1, x2, y2)

        sampled_bg = sample_local_bg(arr, x1, y1, x2, y2)
        hint_bg = hex_to_rgb(reg.get("bg_hex"), sampled_bg)
        bg_rgb = sampled_bg if sum(sampled_bg) > 640 or kind != "banner" else hint_bg
        fg_rgb = hex_to_rgb(reg.get("text_hex"), (18, 18, 18))
        en = strip_cyrillic_and_urls(str(reg.get("en_text") or ""))
        if not en and reg.get("ru_text"):
            en = translate_lines_fallback([str(reg["ru_text"])], gemini_key, secrets)[0]
        if en:
            en_collected.append(en)
        if kind != "banner" and (x2 - x1) < 120:
            en = ""
        paint_seamless_replacement(img, (x1, y1, x2, y2), en, bg_rgb, fg_rgb, kind)
        covered_boxes.append((x1, y1, x2, y2))

    # Safety pass: only check regions NOT already replaced by Gemini
    arr_after = np.array(img)
    leftover = [
        b for b in tesseract_cyrillic_blocks(img)
        if not any(boxes_overlap(cb, (int(b["x1"]), int(b["y1"]), int(b["x2"]), int(b["y2"]))) for cb in covered_boxes)
    ]
    if leftover:
        leftover_en = translate_lines_fallback([b["text"] for b in leftover], gemini_key, secrets)
        for b, en in zip(leftover, leftover_en):
            px1 = max(0, int(b["x1"]) - 10)
            py1 = max(0, int(b["y1"]) - 8)
            px2 = min(w, int(b["x2"]) + 10)
            py2 = min(h, int(b["y2"]) + 8)
            bg_rgb = sample_local_bg(arr_after, px1, py1, px2, py2)
            fg_rgb = (18, 18, 18) if sum(bg_rgb) > 380 else (255, 255, 255)
            en_collected.append(en)
            paint_seamless_replacement(img, (px1, py1, px2, py2), en, bg_rgb, fg_rgb, "label")

    # Subtle appetizing food color polish + 100% EXIF strip
    img = ImageEnhance.Contrast(img).enhance(1.04)
    img = ImageEnhance.Color(img).enhance(1.08)
    r_ch, g_ch, b_ch = img.split()
    r_ch = r_ch.point(lambda p: min(255, int(p * 1.02)))
    b_ch = b_ch.point(lambda p: max(0, int(p * 0.98)))
    img = Image.merge("RGB", (r_ch, g_ch, b_ch)).filter(ImageFilter.UnsharpMask(radius=1.1, percent=55, threshold=2))
    img.save(out_path, format="JPEG", quality=93, optimize=True)

    exif_len = len(Image.open(out_path).getexif())
    print(f"[info] Photo {idx}: size={w}x{h} gemini_regions={len(regions)} safety_fixes={len(leftover)} exif_tags={exif_len}")
    return out_path, en_collected


# ---------------------------------------------------------------------------
# Fast Video Processing (NO OCR/Text Change, Subtle Zoom + Color + Metadata Strip)
# ---------------------------------------------------------------------------

def probe_media(path: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "stream=codec_type,width,height:stream_tags:format=duration:format_tags",
            "-of", "json", str(path),
        ],
        capture_output=True, text=True, timeout=30,
    )
    info: dict[str, Any] = {"duration": 0.0, "width": 0, "height": 0, "has_audio": False, "format_tags": {}, "stream_tags": []}
    if proc.returncode != 0:
        return info
    try:
        data = json.loads(proc.stdout)
        fmt = data.get("format") or {}
        info["duration"] = float(fmt.get("duration") or 0.0)
        info["format_tags"] = fmt.get("tags") or {}
        for st in data.get("streams") or []:
            if st.get("tags"):
                info["stream_tags"].append({st.get("codec_type"): st.get("tags")})
            if st.get("codec_type") == "video" and not info["width"]:
                info["width"] = int(st.get("width") or 0)
                info["height"] = int(st.get("height") or 0)
            elif st.get("codec_type") == "audio":
                info["has_audio"] = True
    except Exception:
        pass
    return info


def download_vk_video(item: dict[str, Any], work_dir: Path, cookies_path: Path | None) -> Path:
    out_tmpl = str(work_dir / "raw.%(ext)s")
    fmt = "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b"
    urls = [u for u in (item["url"], item.get("player")) if u]
    last_err = ""
    for url in dict.fromkeys(urls):
        for f in work_dir.glob("raw.*"):
            f.unlink(missing_ok=True)
        cmd = [
            sys.executable, "-m", "yt_dlp",
            "--no-playlist", "--no-write-subs", "--no-write-auto-subs",
            "--merge-output-format", "mp4",
            "-f", fmt, "--retries", "3", "--socket-timeout", "25",
            "-o", out_tmpl,
        ]
        if cookies_path and cookies_path.exists():
            cmd.extend(["--cookies", str(cookies_path)])
        cmd.append(url)
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if proc.returncode == 0:
            files = sorted(work_dir.glob("raw.*"), key=lambda p: p.stat().st_size, reverse=True)
            for f in files:
                if f.suffix.lower() in (".mp4", ".mkv", ".webm", ".mov") and f.stat().st_size > 0:
                    return f
        last_err = (proc.stderr or proc.stdout or "yt-dlp failed")[-350:]
        time.sleep(1.5)
    raise RuntimeError(f"Failed to download VK video {item['id']}: {last_err}")


def process_video_fast(item: dict[str, Any], work_dir: Path, cookies_path: Path | None) -> tuple[Path, dict[str, Any]]:
    raw_mp4 = download_vk_video(item, work_dir, cookies_path)
    meta = probe_media(raw_mp4)
    w, h = meta["width"] or 1080, meta["height"] or 1920
    out_w, out_h = (w // 2) * 2, (h // 2) * 2
    zoom_w, zoom_h = int(round(out_w * 1.04 / 2.0)) * 2, int(round(out_h * 1.04 / 2.0)) * 2

    out_path = work_dir / "final_video.mp4"
    vf = (
        f"scale={zoom_w}:{zoom_h}:flags=lanczos,"
        f"crop={out_w}:{out_h},"
        "eq=contrast=1.05:saturation=1.10:brightness=0.01,"
        "unsharp=3:3:0.35"
    )
    cmd = [
        "ffmpeg", "-y", "-i", str(raw_mp4),
        "-map", "0:v:0",
        "-map", "0:a:0?",
        "-dn", "-sn",
        "-map_metadata", "-1",
        "-map_metadata:s:v", "-1",
        "-map_metadata:s:a", "-1",
        "-map_chapters", "-1",
        "-fflags", "+bitexact",
        "-flags:v", "+bitexact",
        "-flags:a", "+bitexact",
        "-vf", vf,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        *(["-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-c:a", "aac", "-b:a", "192k"] if meta["has_audio"] else ["-an"]),
        "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=420)
    if proc.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError(f"FFmpeg video encode failed: {(proc.stderr or '')[-350:]}")

    final_meta = probe_media(out_path)
    print(
        f"[info] Fast video ready={final_meta['width']}x{final_meta['height']} "
        f"format_tags={final_meta['format_tags']} stream_tags={final_meta['stream_tags']}"
    )
    return out_path, final_meta


# ---------------------------------------------------------------------------
# Facebook Graph API v25.0 Publishing (lyano deva)
# ---------------------------------------------------------------------------

def rewind_kwargs(kwargs: dict[str, Any]) -> None:
    d = kwargs.get("data")
    if hasattr(d, "seek"):
        d.seek(0)
    f = kwargs.get("files")
    if isinstance(f, dict):
        for val in f.values():
            if isinstance(val, tuple) and len(val) >= 2 and hasattr(val[1], "seek"):
                val[1].seek(0)
            elif hasattr(val, "seek"):
                val.seek(0)


def fb_post(url: str, secrets: list[str], **kwargs: Any) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            rewind_kwargs(kwargs)
            r = requests.post(url, **kwargs)
            data = r.json() if r.content else {}
            if r.status_code >= 400 or "error" in data:
                raise RuntimeError(f"FB API HTTP {r.status_code}: {data.get('error', {}).get('message') or r.text[:250]}")
            return data
        except Exception as exc:
            last_err = exc
            if attempt < 2:
                time.sleep(2 * (2**attempt))
    raise RuntimeError(redact(str(last_err), secrets))


def publish_video_to_fb(page_id: str, page_token: str, mp4_path: Path, caption: str, meta: dict[str, Any], secrets: list[str]) -> tuple[str, str]:
    dur = meta.get("duration") or 0.0
    w, h = meta.get("width") or 0, meta.get("height") or 0
    if dur <= 90.0 and (h >= w or w == 0):
        try:
            start = fb_post(
                f"https://graph.facebook.com/{FB_GRAPH_VERSION}/{page_id}/video_reels",
                secrets,
                data={"upload_phase": "start", "access_token": page_token},
                timeout=30,
            )
            vid = start["video_id"]
            up_url = start.get("upload_url") or f"https://rupload.facebook.com/video-upload/{FB_GRAPH_VERSION}/{vid}"
            with mp4_path.open("rb") as fh:
                up = fb_post(
                    up_url,
                    secrets,
                    headers={"Authorization": f"OAuth {page_token}", "offset": "0", "file_size": str(mp4_path.stat().st_size)},
                    data=fh,
                    timeout=300,
                )
            if up.get("success") is False:
                raise RuntimeError(f"Reels upload failed: {up}")
            fin = fb_post(
                f"https://graph.facebook.com/{FB_GRAPH_VERSION}/{page_id}/video_reels",
                secrets,
                data={"upload_phase": "finish", "video_id": str(vid), "video_state": "PUBLISHED", "description": caption, "access_token": page_token},
                timeout=60,
            )
            if fin.get("success") is False:
                raise RuntimeError(f"Reels finish failed: {fin}")
            return str(vid), f"https://www.facebook.com/reel/{vid}"
        except Exception as exc:
            print(f"[warn] Reels API fallback ({redact(str(exc), secrets)})", file=sys.stderr)

    with mp4_path.open("rb") as fh:
        res = fb_post(
            f"https://graph.facebook.com/{FB_GRAPH_VERSION}/{page_id}/videos",
            secrets,
            data={"description": caption, "access_token": page_token},
            files={"source": (mp4_path.name, fh, "video/mp4")},
            timeout=300,
        )
    vid = str(res.get("id") or "published")
    return vid, f"https://www.facebook.com/{page_id}/videos/{vid}"


def publish_photos_to_fb(page_id: str, page_token: str, photo_paths: list[Path], caption: str, secrets: list[str]) -> tuple[str, str]:
    if len(photo_paths) == 1:
        with photo_paths[0].open("rb") as fh:
            res = fb_post(
                f"https://graph.facebook.com/{FB_GRAPH_VERSION}/{page_id}/photos",
                secrets,
                data={"message": caption, "published": "true", "access_token": page_token},
                files={"source": (photo_paths[0].name, fh, "image/jpeg")},
                timeout=120,
            )
        pid = str(res.get("post_id") or res.get("id") or "published")
        return pid, f"https://www.facebook.com/{pid.replace('_', '/posts/')}"

    attached: list[dict[str, str]] = []
    for p in photo_paths[:10]:
        with p.open("rb") as fh:
            res = fb_post(
                f"https://graph.facebook.com/{FB_GRAPH_VERSION}/{page_id}/photos",
                secrets,
                data={"published": "false", "access_token": page_token},
                files={"source": (p.name, fh, "image/jpeg")},
                timeout=120,
            )
        attached.append({"media_fbid": str(res["id"])})

    feed_res = fb_post(
        f"https://graph.facebook.com/{FB_GRAPH_VERSION}/{page_id}/feed",
        secrets,
        data={
            "message": caption,
            "attached_media": json.dumps(attached),
            "access_token": page_token,
        },
        timeout=60,
    )
    post_id = str(feed_res.get("id") or "published")
    return post_id, f"https://www.facebook.com/{post_id.replace('_', '/posts/')}"


# ---------------------------------------------------------------------------
# State & Orchestration
# ---------------------------------------------------------------------------

def load_posted_ids(path: Path) -> list[str]:
    if not path.exists():
        return []
    try:
        return [str(x) for x in json.loads(path.read_text(encoding="utf-8")).get("posted_ids", []) if x]
    except Exception:
        return []


def save_posted_ids(path: Path, ids: list[str]) -> None:
    path.write_text(json.dumps({"posted_ids": ids[-MAX_POSTED_IDS:]}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def deliver_item(
    item: dict[str, Any],
    page_id: str,
    page_token: str,
    gemini_key: str | None,
    cookies_path: Path | None,
    secrets: list[str],
) -> None:
    with tempfile.TemporaryDirectory(prefix="vk_food_") as tmp:
        work_dir = Path(tmp)
        if item["kind"] == "video":
            mp4_path, meta = process_video_fast(item, work_dir, cookies_path)
            caption = generate_food_caption(item["caption"] or item["title"], [], gemini_key, secrets)
            fb_id, fb_url = publish_video_to_fb(page_id, page_token, mp4_path, caption, meta, secrets)
            print(f"[ok] Published VK {item['id']} (video {meta['width']}x{meta['height']}) -> FB {fb_id} ({fb_url})")
        else:
            photo_paths: list[Path] = []
            all_ocr_en: list[str] = []
            for idx, p_url in enumerate(item["photo_urls"][:10]):
                p_path, en_lines = process_photo(p_url, idx, work_dir, gemini_key, secrets)
                photo_paths.append(p_path)
                all_ocr_en.extend(en_lines)
            caption = generate_food_caption(item["caption"], all_ocr_en, gemini_key, secrets)
            fb_id, fb_url = publish_photos_to_fb(page_id, page_token, photo_paths, caption, secrets)
            print(f"[ok] Published VK {item['id']} ({len(photo_paths)} photos) -> FB {fb_id} ({fb_url})")


def mark_item_ids(posted: list[str], item: dict[str, Any]) -> list[str]:
    for key in [item["id"], *(item.get("alt_ids") or [])]:
        if key not in posted:
            posted.append(key)
    return posted


def main() -> int:
    vk_token = os.environ.get("VK_TOKEN", "").strip()
    env_owner = os.environ.get("VK_OWNER_ID", DEFAULT_VK_OWNER_ID).strip()
    vk_cookies = os.environ.get("VK_COOKIES", "").strip() or None
    page_id = os.environ.get("FB_PAGE_ID", "").strip()
    page_token = os.environ.get("FB_PAGE_TOKEN", "").strip()
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip() or None
    force_test_latest = os.environ.get("FORCE_TEST_LATEST", "").strip().lower() in ("1", "true", "yes")
    posted_path = Path(os.environ.get("POSTED_IDS_FILE", Path(__file__).resolve().parent / "posted_ids.json"))

    if not vk_token or not page_id or not page_token:
        print("Error: VK_TOKEN, FB_PAGE_ID, and FB_PAGE_TOKEN are required.", file=sys.stderr)
        return 1

    secrets = [vk_token, page_token, gemini_key or "", vk_cookies or ""]
    cookies_file: Path | None = None
    try:
        if vk_cookies:
            fd, tmp_name = tempfile.mkstemp(prefix="vk_cookies_", suffix=".txt")
            os.close(fd)
            cookies_file = Path(tmp_name)
            cookies_file.write_text(vk_cookies, encoding="utf-8")

        owner_id = resolve_owner_id(vk_token, env_owner, secrets)
        items = fetch_vk_items(owner_id, vk_token, secrets)
        if not items:
            print("[info] No VK posts/videos found.")
            return 0

        posted_ids = load_posted_ids(posted_path)
        seen = set(posted_ids)

        if force_test_latest:
            newest = items[-1]
            print(f"[info] force_test_latest: delivering newest {newest['id']} ({newest['kind']}) and marking {len(items)} seen.")
            deliver_item(newest, page_id, page_token, gemini_key, cookies_file, secrets)
            for it in items:
                posted_ids = mark_item_ids(posted_ids, it)
            save_posted_ids(posted_path, posted_ids)
            return 0

        if not posted_ids:
            newest = items[-1]
            print(f"[info] First-run bootstrap: delivering {newest['id']} ({newest['kind']}) and marking older seen.")
            deliver_item(newest, page_id, page_token, gemini_key, cookies_file, secrets)
            for it in items:
                if it["id"] != newest["id"]:
                    posted_ids = mark_item_ids(posted_ids, it)
            posted_ids = mark_item_ids(posted_ids, newest)
            save_posted_ids(posted_path, posted_ids)
            return 0

        unseen = [
            it for it in items
            if it["id"] not in seen and not any(a in seen for a in (it.get("alt_ids") or []))
        ]
        if not unseen:
            print(f"[info] No new VK posts/videos (checked {len(items)}).")
            return 0

        print(f"[info] Found {len(unseen)} new VK item(s).")
        for entry in unseen:
            deliver_item(entry, page_id, page_token, gemini_key, cookies_file, secrets)
            posted_ids = mark_item_ids(posted_ids, entry)
            save_posted_ids(posted_path, posted_ids)

        return 0
    finally:
        if cookies_file and cookies_file.exists():
            cookies_file.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
