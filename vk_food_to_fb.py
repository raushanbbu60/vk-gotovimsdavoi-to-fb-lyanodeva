import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Prevent PaddlePaddle 3.x PIR/OneDNN NotImplementedError on GitHub Linux CPUs
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("FLAGS_enable_pir_api", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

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
# OCR (PaddleOCR CPU primary, EasyOCR fallback)
# ---------------------------------------------------------------------------

class OcrEngine:
    def __init__(self) -> None:
        self.backend = ""
        self.engine: Any = None
        self._init_engine()

    def _init_engine(self) -> None:
        try:
            from paddleocr import PaddleOCR
            for kwargs in (
                {"use_textline_orientation": True, "lang": "ru", "enable_mkldnn": False},
                {"use_textline_orientation": True, "lang": "ru"},
                {"use_angle_cls": True, "lang": "ru", "use_gpu": False, "enable_mkldnn": False, "show_log": False},
                {"use_angle_cls": True, "lang": "ru", "show_log": False},
                {"lang": "ru"},
            ):
                try:
                    self.engine = PaddleOCR(**kwargs)
                    self.backend = "paddle"
                    print(f"[info] Initialized PaddleOCR ({kwargs})")
                    return
                except (TypeError, ValueError):
                    continue
        except Exception as exc:
            print(f"[warn] PaddleOCR init failed ({exc}); trying EasyOCR...", file=sys.stderr)

        self._init_easyocr()

    def _init_easyocr(self) -> None:
        try:
            import easyocr
            self.engine = easyocr.Reader(["ru", "en"], gpu=False, verbose=False)
            self.backend = "easyocr"
            print("[info] Initialized EasyOCR CPU fallback")
        except Exception as exc:
            raise RuntimeError(f"Both PaddleOCR and EasyOCR failed to initialize: {exc}")

    def detect_cyrillic_lines(self, image_path: Path) -> list[dict[str, Any]]:
        raw_boxes: list[dict[str, Any]] = []
        if self.backend == "paddle":
            try:
                raw_boxes = self._run_paddle(image_path)
            except Exception as exc:
                print(f"[warn] PaddleOCR inference failed ({exc}); switching to EasyOCR fallback...", file=sys.stderr)
                self._init_easyocr()
                raw_boxes = self._run_easyocr(image_path)
        elif self.backend == "easyocr":
            raw_boxes = self._run_easyocr(image_path)

        filtered = [
            b for b in raw_boxes
            if b["conf"] >= 0.40 and CYRILLIC_RE.search(b["text"])
        ]
        return merge_text_blocks(filtered)

    def _run_paddle(self, image_path: Path) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        try:
            res = self.engine.predict(str(image_path)) if hasattr(self.engine, "predict") else self.engine.ocr(str(image_path))
        except Exception:
            res = self.engine.ocr(str(image_path))

        if not res:
            return out

        for item in res:
            # PaddleOCR v3 dict/object style
            if isinstance(item, dict) or (hasattr(item, "get") and hasattr(item, "keys")):
                polys = item.get("rec_polys") or item.get("dt_polys") or []
                texts = item.get("rec_texts") or []
                scores = item.get("rec_scores") or []
                for idx, text in enumerate(texts):
                    if idx >= len(polys):
                        break
                    poly = polys[idx]
                    conf = float(scores[idx]) if idx < len(scores) else 0.9
                    xs = [float(p[0]) for p in poly]
                    ys = [float(p[1]) for p in poly]
                    out.append({"x1": min(xs), "y1": min(ys), "x2": max(xs), "y2": max(ys), "text": str(text).strip(), "conf": conf})
            # PaddleOCR v2 nested list style
            elif isinstance(item, list):
                for row in item:
                    if not isinstance(row, (list, tuple)) or len(row) < 2:
                        continue
                    poly, rec = row[0], row[1]
                    if not isinstance(rec, (list, tuple)) or len(rec) < 2:
                        continue
                    text, conf = str(rec[0]).strip(), float(rec[1])
                    xs = [float(p[0]) for p in poly]
                    ys = [float(p[1]) for p in poly]
                    out.append({"x1": min(xs), "y1": min(ys), "x2": max(xs), "y2": max(ys), "text": text, "conf": conf})
        return out

    def _run_easyocr(self, image_path: Path) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        res = self.engine.readtext(str(image_path))
        for poly, text, conf in res:
            xs = [float(p[0]) for p in poly]
            ys = [float(p[1]) for p in poly]
            out.append({"x1": min(xs), "y1": min(ys), "x2": max(xs), "y2": max(ys), "text": str(text).strip(), "conf": float(conf)})
        return out


def merge_text_blocks(boxes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not boxes:
        return []
    ordered = sorted(boxes, key=lambda b: (b["y1"], b["x1"]))
    groups: list[dict[str, Any]] = []

    for b in ordered:
        placed = False
        bw = max(b["x2"] - b["x1"], 1.0)
        bh = max(b["y2"] - b["y1"], 1.0)
        bcx = (b["x1"] + b["x2"]) / 2.0

        for g in groups:
            gw = max(g["x2"] - g["x1"], 1.0)
            gh = max(g["y2"] - g["y1"], 1.0)
            gcx = (g["x1"] + g["x2"]) / 2.0
            overlap_x = min(g["x2"], b["x2"]) - max(g["x1"], b["x1"])
            horiz_close = overlap_x > -0.15 * max(bw, gw) or abs(bcx - gcx) <= 0.45 * max(bw, gw)
            gap_y = b["y1"] - g["y2"]
            vert_close = -0.35 * max(bh, gh) <= gap_y <= 0.85 * max(bh, gh)
            if horiz_close and vert_close:
                g["x1"] = min(g["x1"], b["x1"])
                g["y1"] = min(g["y1"], b["y1"])
                g["x2"] = max(g["x2"], b["x2"])
                g["y2"] = max(g["y2"], b["y2"])
                g["lines"].append(b["text"])
                placed = True
                break
        if not placed:
            groups.append({
                "x1": b["x1"], "y1": b["y1"], "x2": b["x2"], "y2": b["y2"],
                "lines": [b["text"]],
            })

    return [
        {
            "x1": g["x1"], "y1": g["y1"], "x2": g["x2"], "y2": g["y2"],
            "text": " ".join(g["lines"]).strip(),
        }
        for g in groups
    ]


# ---------------------------------------------------------------------------
# Gemini Flash Translation & Food Captioning
# ---------------------------------------------------------------------------

def call_gemini(prompt: str, gemini_key: str | None, secrets: list[str], temp: float = 0.5) -> str | None:
    if not gemini_key:
        return None
    for model in GEMINI_MODELS:
        for attempt in range(2):
            try:
                r = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    headers={"Content-Type": "application/json", "x-goog-api-key": gemini_key},
                    json={
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {"maxOutputTokens": 1200, "temperature": temp},
                    },
                    timeout=30,
                )
                if r.status_code == 200:
                    cand = (r.json().get("candidates") or [{}])[0]
                    if cand.get("finishReason") == "STOP":
                        parts = [
                            p.get("text", "")
                            for p in (cand.get("content") or {}).get("parts") or []
                            if isinstance(p, dict) and not p.get("thought") and p.get("text")
                        ]
                        txt = "".join(parts).strip()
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


def translate_russian_banners(ru_texts: list[str], gemini_key: str | None, secrets: list[str]) -> list[str]:
    if not ru_texts:
        return []
    prompt = (
        "Translate each Russian cooking card/overlay snippet below into crisp, appetizing, concise USA English.\n"
        "Rules:\n"
        "- Keep each item short so it fits cleanly inside the original on-screen pill box.\n"
        "- Convert Russian metric units naturally when helpful (e.g. '450 г' -> '1 lb' or '16 oz', '200 мл' -> '3/4 cup', 'ст. л.' -> 'tbsp').\n"
        "- ZERO Cyrillic characters.\n"
        "Return ONLY a valid JSON array of English strings with the exact same length and order.\n\n"
        f"Input JSON:\n{json.dumps(ru_texts, ensure_ascii=False)}"
    )
    raw = call_gemini(prompt, gemini_key, secrets, temp=0.3)
    if raw:
        m = re.search(r"\[[\s\S]*\]", raw)
        if m:
            try:
                parsed = json.loads(m.group(0))
                if isinstance(parsed, list) and len(parsed) == len(ru_texts):
                    cleaned = [strip_cyrillic_and_urls(str(x)) or "Fresh Step" for x in parsed]
                    if all(not CYRILLIC_RE.search(c) for c in cleaned):
                        return cleaned
            except Exception:
                pass

    results: list[str] = []
    for txt in ru_texts:
        en = ""
        try:
            from deep_translator import GoogleTranslator
            en = GoogleTranslator(source="ru", target="en").translate(txt[:500]) or ""
        except Exception:
            pass
        results.append(strip_cyrillic_and_urls(en) or "Next Cooking Step")
    return results


def format_food_caption(raw_text: str) -> str:
    cleaned = strip_cyrillic_and_urls(raw_text)
    raw_tags = re.findall(r"#[A-Za-z0-9_]+", cleaned)
    body = re.sub(r"#[A-Za-z0-9_]+", "", cleaned)
    lines = [
        re.sub(r"[ \t]+", " ", ln).strip()
        for ln in body.splitlines()
        if ln.strip() and not ENGAGEMENT_BAIT_RE.search(ln)
    ]
    body_text = "\n".join(lines).strip() or "Homemade comfort food made easy in one pot—rich, tender, and full of flavor!"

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
    context = "\n".join([ru_caption or "", *ocr_en_lines]).strip()[:2500]
    prompt = (
        "Turn this Russian cooking post/recipe into a warm, appetizing, high-performing 100% USA English Facebook food caption.\n"
        "Requirements:\n"
        "- Warm, punchy opening hook about the dish.\n"
        "- If ingredients or recipe steps are present, include a clean, concise US-friendly summary (convert г/мл naturally).\n"
        "- Blank line followed by 5 to 8 relevant English food hashtags (e.g. #easyrecipes #homecooking #quickmeals #dinnerideas #comfortfood).\n"
        "- Strictly Facebook Policy-Safe: NO engagement bait (never ask to like, share, comment, follow, or subscribe).\n"
        "- ZERO Russian/Cyrillic characters and ZERO URLs.\n"
        "Return ONLY the final caption and hashtags.\n\n"
        f"Source content:\n{context or 'Delicious homemade cooking recipe'}"
    )
    raw = call_gemini(prompt, gemini_key, secrets, temp=0.7)
    if raw and len(re.findall(r"#[A-Za-z0-9_]+", raw)) >= 3:
        return format_food_caption(raw)

    translated = ""
    if ru_caption:
        try:
            from deep_translator import GoogleTranslator
            translated = GoogleTranslator(source="auto", target="en").translate(ru_caption[:1200]) or ""
        except Exception:
            pass
    fallback_body = strip_cyrillic_and_urls(translated) or (
        "Savory homemade comfort cooking made simple step by step!"
    )
    return format_food_caption(f"{fallback_body}\n\n#easyrecipes #homecooking #quickmeals #dinnerideas #comfortfood #cookingreels")


# ---------------------------------------------------------------------------
# Pill Card Rendering & Media Polish
# ---------------------------------------------------------------------------

def wrap_and_fit_text(draw: ImageDraw.ImageDraw, text: str, max_w: int, max_h: int) -> tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, list[str], int]:
    start_size = max(14, min(68, int(max_h * 0.45)))
    for size in range(start_size, 11, -2):
        font = load_bold_font(size)
        words = text.split()
        if not words:
            return font, [""], size
        lines: list[str] = []
        cur = words[0]
        too_wide = False
        for w in words[1:]:
            test = f"{cur} {w}"
            bbox = draw.textbbox((0, 0), test, font=font)
            if (bbox[2] - bbox[0]) <= max_w:
                cur = test
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)

        line_heights: list[int] = []
        for ln in lines:
            bb = draw.textbbox((0, 0), ln, font=font)
            if (bb[2] - bb[0]) > max_w:
                too_wide = True
                break
            line_heights.append(bb[3] - bb[1])
        if too_wide:
            continue
        spacing = max(3, int(size * 0.22))
        total_h = sum(line_heights) + spacing * max(0, len(lines) - 1)
        if total_h <= max_h:
            return font, lines, spacing

    font = load_bold_font(12)
    return font, [text], 2


def render_pill_onto_image(img: Image.Image, box: tuple[int, int, int, int], en_text: str) -> None:
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if w < 20 or h < 14:
        return
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    radius = max(10, min(28, int(min(w, h) * 0.28)))
    draw.rounded_rectangle(
        [x1, y1, x2, y2],
        radius=radius,
        fill=(255, 252, 245, 246),
        outline=(225, 220, 210, 255),
        width=2,
    )
    pad_x = max(10, int(w * 0.06))
    pad_y = max(6, int(h * 0.10))
    font, lines, spacing = wrap_and_fit_text(draw, en_text, max(20, w - 2 * pad_x), max(12, h - 2 * pad_y))

    heights = []
    widths = []
    for ln in lines:
        bb = draw.textbbox((0, 0), ln, font=font)
        widths.append(bb[2] - bb[0])
        heights.append(bb[3] - bb[1])
    total_h = sum(heights) + spacing * max(0, len(lines) - 1)
    cur_y = y1 + (h - total_h) / 2.0

    for idx, ln in enumerate(lines):
        cur_x = x1 + (w - widths[idx]) / 2.0
        draw.text((cur_x, cur_y), ln, font=font, fill=(24, 24, 24, 255))
        cur_y += heights[idx] + spacing

    combined = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    img.paste(combined)


def process_photo(url: str, idx: int, work_dir: Path, ocr: OcrEngine, gemini_key: str | None, secrets: list[str]) -> tuple[Path, list[str]]:
    raw_path = work_dir / f"raw_{idx:02d}.jpg"
    out_path = work_dir / f"clean_{idx:02d}.jpg"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    raw_path.write_bytes(r.content)

    img = ImageOps.exif_transpose(Image.open(raw_path)).convert("RGB")
    w, h = img.size
    clean_input = work_dir / f"norm_{idx:02d}.jpg"
    img.save(clean_input, format="JPEG", quality=95)

    blocks = ocr.detect_cyrillic_lines(clean_input)
    ru_texts = [b["text"] for b in blocks]
    en_texts = translate_russian_banners(ru_texts, gemini_key, secrets)

    for b, en in zip(blocks, en_texts):
        bw = b["x2"] - b["x1"]
        bh = b["y2"] - b["y1"]
        pad_x = max(14, int(bw * 0.08))
        pad_y = max(10, int(bh * 0.16))
        box = (
            max(0, int(b["x1"]) - pad_x),
            max(0, int(b["y1"]) - pad_y),
            min(w, int(b["x2"]) + pad_x),
            min(h, int(b["y2"]) + pad_y),
        )
        render_pill_onto_image(img, box, en)

    # Appetizing food color polish + 100% EXIF strip (no exif/icc saved)
    img = ImageEnhance.Contrast(img).enhance(1.04)
    img = ImageEnhance.Color(img).enhance(1.08)
    r_ch, g_ch, b_ch = img.split()
    r_ch = r_ch.point(lambda p: min(255, int(p * 1.02)))
    b_ch = b_ch.point(lambda p: max(0, int(p * 0.98)))
    img = Image.merge("RGB", (r_ch, g_ch, b_ch)).filter(ImageFilter.UnsharpMask(radius=1.1, percent=55, threshold=2))
    img.save(out_path, format="JPEG", quality=93, optimize=True)

    exif_len = len(Image.open(out_path).getexif())
    print(f"[info] Photo {idx}: size={w}x{h} ocr_blocks={len(blocks)} exif_tags={exif_len}")
    return out_path, en_texts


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


def detect_video_text_tracks(raw_mp4: Path, work_dir: Path, meta: dict[str, Any], ocr: OcrEngine) -> list[dict[str, Any]]:
    dur = max(meta["duration"], 1.0)
    timestamps: list[tuple[float, float]] = []
    t = 0.25
    while t < min(dur, 8.0):
        timestamps.append((t, 0.5))
        t += 0.5
    t = max(8.0, t)
    while t < dur - 0.1:
        timestamps.append((t, 1.0))
        t += 1.0
    if not timestamps:
        timestamps = [(0.1, min(1.0, dur))]

    tracks: list[dict[str, Any]] = []
    active: list[dict[str, Any]] = []

    for ts, step in timestamps[:90]:
        jpg = work_dir / "sample.jpg"
        proc = subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", str(raw_mp4), "-frames:v", "1", "-vf", "scale='min(720,iw)':-2", "-q:v", "4", str(jpg)],
            capture_output=True, text=True, timeout=20,
        )
        if proc.returncode != 0 or not jpg.exists():
            continue
        sw, sh = Image.open(jpg).size
        blocks = ocr.detect_cyrillic_lines(jpg)

        matched_active: set[int] = set()
        for b in blocks:
            nx1, ny1, nx2, ny2 = b["x1"] / sw, b["y1"] / sh, b["x2"] / sw, b["y2"] / sh
            ncx, ncy = (nx1 + nx2) / 2.0, (ny1 + ny2) / 2.0
            best_idx = -1
            for idx, tr in enumerate(active):
                if idx in matched_active:
                    continue
                tcx = (tr["nx1"] + tr["nx2"]) / 2.0
                tcy = (tr["ny1"] + tr["ny2"]) / 2.0
                if abs(ncx - tcx) <= 0.14 and abs(ncy - tcy) <= 0.10:
                    best_idx = idx
                    break
            if best_idx >= 0:
                tr = active[best_idx]
                tr["nx1"] = min(tr["nx1"], nx1)
                tr["ny1"] = min(tr["ny1"], ny1)
                tr["nx2"] = max(tr["nx2"], nx2)
                tr["ny2"] = max(tr["ny2"], ny2)
                tr["end_t"] = min(dur, ts + step * 0.65)
                if len(b["text"]) > len(tr["text"]):
                    tr["text"] = b["text"]
                matched_active.add(best_idx)
            else:
                active.append({
                    "nx1": nx1, "ny1": ny1, "nx2": nx2, "ny2": ny2,
                    "start_t": max(0.0, ts - step * 0.6),
                    "end_t": min(dur, ts + step * 0.65),
                    "text": b["text"],
                })
                matched_active.add(len(active) - 1)

        still_active: list[dict[str, Any]] = []
        for idx, tr in enumerate(active):
            if idx in matched_active or (ts - tr["end_t"]) <= 0.6:
                still_active.append(tr)
            else:
                tracks.append(tr)
        active = still_active

    tracks.extend(active)
    return tracks


def process_video(item: dict[str, Any], work_dir: Path, ocr: OcrEngine, gemini_key: str | None, cookies_path: Path | None, secrets: list[str]) -> tuple[Path, dict[str, Any], list[str]]:
    raw_mp4 = download_vk_video(item, work_dir, cookies_path)
    meta = probe_media(raw_mp4)
    w, h = meta["width"] or 1080, meta["height"] or 1920
    out_w, out_h = (w // 2) * 2, (h // 2) * 2
    zoom_w, zoom_h = int(round(out_w * 1.04 / 2.0)) * 2, int(round(out_h * 1.04 / 2.0)) * 2

    tracks = detect_video_text_tracks(raw_mp4, work_dir, meta, ocr)
    ru_texts = [tr["text"] for tr in tracks]
    en_texts = translate_russian_banners(ru_texts, gemini_key, secrets)

    out_path = work_dir / "final_video.mp4"
    filter_parts = [
        f"[0:v]scale={zoom_w}:{zoom_h}:flags=lanczos,crop={out_w}:{out_h},"
        "eq=contrast=1.05:saturation=1.10:brightness=0.01,unsharp=3:3:0.35[v0]"
    ]
    input_args = ["-i", str(raw_mp4)]
    last_label = "v0"

    for idx, (tr, en) in enumerate(zip(tracks, en_texts)):
        # Project normalized coords after 4% center zoom + generous padding
        def zoom_coord(n: float) -> float:
            return max(0.0, min(1.0, 0.5 + (n - 0.5) * 1.04))

        x1 = int(zoom_coord(tr["nx1"]) * out_w)
        y1 = int(zoom_coord(tr["ny1"]) * out_h)
        x2 = int(zoom_coord(tr["nx2"]) * out_w)
        y2 = int(zoom_coord(tr["ny2"]) * out_h)
        bw, bh = max(20, x2 - x1), max(16, y2 - y1)
        pad_x = max(16, int(bw * 0.12))
        pad_y = max(12, int(bh * 0.22))
        px1 = max(0, x1 - pad_x)
        py1 = max(0, y1 - pad_y)
        px2 = min(out_w, x2 + pad_x)
        py2 = min(out_h, y2 + pad_y)
        pw, ph = px2 - px1, py2 - py1
        if pw < 24 or ph < 18:
            continue

        pill_canvas = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
        d = ImageDraw.Draw(pill_canvas)
        radius = max(10, min(28, int(min(pw, ph) * 0.28)))
        d.rounded_rectangle([0, 0, pw - 1, ph - 1], radius=radius, fill=(255, 252, 245, 246), outline=(225, 220, 210, 255), width=2)
        font, lines, spacing = wrap_and_fit_text(d, en, max(20, pw - 20), max(12, ph - 12))
        heights = [d.textbbox((0, 0), ln, font=font)[3] - d.textbbox((0, 0), ln, font=font)[1] for ln in lines]
        widths = [d.textbbox((0, 0), ln, font=font)[2] - d.textbbox((0, 0), ln, font=font)[0] for ln in lines]
        total_h = sum(heights) + spacing * max(0, len(lines) - 1)
        cy = (ph - total_h) / 2.0
        for l_idx, ln in enumerate(lines):
            cx = (pw - widths[l_idx]) / 2.0
            d.text((cx, cy), ln, font=font, fill=(24, 24, 24, 255))
            cy += heights[l_idx] + spacing

        pill_png = work_dir / f"pill_{idx:02d}.png"
        pill_canvas.save(pill_png, format="PNG")
        in_idx = (len(input_args) // 2)
        input_args.extend(["-i", str(pill_png)])
        next_label = f"v{idx + 1}"
        st, et = max(0.0, tr["start_t"]), max(tr["start_t"] + 0.4, tr["end_t"])
        filter_parts.append(
            f"[{last_label}][{in_idx}:v]overlay={px1}:{py1}:enable='between(t,{st:.2f},{et:.2f})'[{next_label}]"
        )
        last_label = next_label

    cmd = [
        "ffmpeg", "-y",
        *input_args,
        "-filter_complex", ";".join(filter_parts),
        "-map", f"[{last_label}]",
        "-map", "0:a:0?",
        "-dn", "-sn",
        "-map_metadata", "-1",
        "-map_metadata:s:v", "-1",
        "-map_metadata:s:a", "-1",
        "-map_chapters", "-1",
        "-fflags", "+bitexact",
        "-flags:v", "+bitexact",
        "-flags:a", "+bitexact",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        *(["-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-c:a", "aac", "-b:a", "192k"] if meta["has_audio"] else ["-an"]),
        "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=480)
    if proc.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
        raise RuntimeError(f"FFmpeg video encode failed: {(proc.stderr or '')[-350:]}")

    final_meta = probe_media(out_path)
    print(
        f"[info] Video ready={final_meta['width']}x{final_meta['height']} tracks={len(tracks)} "
        f"format_tags={final_meta['format_tags']} stream_tags={final_meta['stream_tags']}"
    )
    return out_path, final_meta, en_texts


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
    ocr: OcrEngine,
    page_id: str,
    page_token: str,
    gemini_key: str | None,
    cookies_path: Path | None,
    secrets: list[str],
) -> None:
    with tempfile.TemporaryDirectory(prefix="vk_food_") as tmp:
        work_dir = Path(tmp)
        if item["kind"] == "video":
            mp4_path, meta, en_ocr = process_video(item, work_dir, ocr, gemini_key, cookies_path, secrets)
            caption = generate_food_caption(item["caption"], en_ocr, gemini_key, secrets)
            fb_id, fb_url = publish_video_to_fb(page_id, page_token, mp4_path, caption, meta, secrets)
            print(f"[ok] Published VK {item['id']} (video {meta['width']}x{meta['height']}) -> FB {fb_id} ({fb_url})")
        else:
            photo_paths: list[Path] = []
            all_ocr_en: list[str] = []
            for idx, p_url in enumerate(item["photo_urls"][:10]):
                p_path, en_lines = process_photo(p_url, idx, work_dir, ocr, gemini_key, secrets)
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
            ocr = OcrEngine()
            deliver_item(newest, ocr, page_id, page_token, gemini_key, cookies_file, secrets)
            for it in items:
                posted_ids = mark_item_ids(posted_ids, it)
            save_posted_ids(posted_path, posted_ids)
            return 0

        if not posted_ids:
            newest = items[-1]
            print(f"[info] First-run bootstrap: delivering {newest['id']} ({newest['kind']}) and marking older seen.")
            ocr = OcrEngine()
            deliver_item(newest, ocr, page_id, page_token, gemini_key, cookies_file, secrets)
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
        ocr = OcrEngine()
        for entry in unseen:
            deliver_item(entry, ocr, page_id, page_token, gemini_key, cookies_file, secrets)
            posted_ids = mark_item_ids(posted_ids, entry)
            save_posted_ids(posted_path, posted_ids)

        return 0
    finally:
        if cookies_file and cookies_file.exists():
            cookies_file.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
