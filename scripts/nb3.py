"""Minimal Gemini Nano Banana 3 client (Interactions API).

Only needs GEMINI_API_KEY. One call can return several RGBA PNG images.
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/interactions"
API_REVISION = "2026-05-20"
DEFAULT_MODEL = "gemini-nano-banana-3"


class NB3Error(RuntimeError):
    pass


KEY_FILE = Path.home() / ".config" / "live2d-skill" / "gemini_key"


def _key() -> str:
    """GEMINI_API_KEY from the environment, else from ~/.config/live2d-skill/gemini_key (chmod 600)."""
    k = os.environ.get("GEMINI_API_KEY", "").strip()
    if not k and KEY_FILE.exists():
        k = KEY_FILE.read_text().strip()
    if not k:
        raise NB3Error("缺少 GEMINI_API_KEY：在终端 export GEMINI_API_KEY=你的key，或写入 ~/.config/live2d-skill/gemini_key")
    return k


def _mime(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def call(
    prompt: str,
    images: list[tuple[str, bytes]] | None = None,
    image_size: str = "2K",
    thinking: str = "medium",
    tag: str = "nb3",
    log_dir: Path | None = None,
    retries: int = 3,
) -> list[bytes]:
    """Send labelled images + prompt, return decoded PNG bytes of every output image."""
    inputs: list[dict] = []
    for label, data in images or []:
        if label:
            inputs.append({"type": "text", "text": label})
        inputs.append({"type": "image", "mime_type": _mime(data), "data": base64.b64encode(data).decode()})
    inputs.append({"type": "text", "text": prompt})
    payload = {
        "model": os.environ.get("NB3_MODEL", "").strip() or DEFAULT_MODEL,
        "input": inputs,
        "generation_config": {"thinking_level": thinking},
        "response_format": {
            "type": "image",
            "aspect_ratio": "1:1",
            "mime_type": "image/png",
            "image_size": image_size,
        },
    }
    body = json.dumps(payload).encode()
    last_err = ""
    for attempt in range(1, retries + 1):
        t0 = time.time()
        req = urllib.request.Request(
            ENDPOINT,
            data=body,
            method="POST",
            headers={
                "x-goog-api-key": _key(),
                "Content-Type": "application/json",
                "Api-Revision": API_REVISION,
            },
        )
        status = 0
        try:
            with urllib.request.urlopen(req, timeout=420) as r:
                status = r.status
                doc = json.loads(r.read())
        except urllib.error.HTTPError as e:
            status = e.code
            last_err = f"HTTP {e.code}: {e.read()[:400].decode(errors='replace')}"
            doc = None
        except Exception as e:  # network / timeout
            last_err = f"{type(e).__name__}: {e}"
            doc = None
        imgs = _extract_images(doc) if doc else []
        _log(log_dir, tag, attempt, status, len(imgs), time.time() - t0, last_err if not imgs else "")
        if imgs:
            return imgs
        if doc is not None and not last_err:
            last_err = f"返回 0 张图（status={doc.get('status')}）"
        if status == 402:
            raise NB3Error(f"[{tag}] Gemini 项目预付费额度已用完（HTTP 402），请到 https://ai.studio/projects 充值或换有余额的项目后重跑。")
        if status in (400, 401, 403, 404):
            break  # 不可重试：key / 模型名 / 请求格式问题
        time.sleep(4 * attempt)
    raise NB3Error(f"[{tag}] NB3 调用失败：{last_err}")


def _extract_images(doc: dict) -> list[bytes]:
    out: list[str] = []
    for step in doc.get("steps") or []:
        if step.get("type") != "model_output":
            continue
        for block in step.get("content") or []:
            if block.get("type") == "image":
                d = block.get("data") or ""
                if len(d) > 100 and (not out or out[-1] != d):
                    out.append(d)
    return [base64.b64decode(d) for d in out]


def _log(log_dir, tag, attempt, status, n, secs, err):
    if not log_dir:
        return
    log_dir.mkdir(parents=True, exist_ok=True)
    rec = {"tag": tag, "attempt": attempt, "http": status, "images": n, "seconds": round(secs, 1)}
    if err:
        rec["error"] = err[:300]
    with open(log_dir / "calls.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"  [{tag}] http={status} images={n} {secs:.0f}s" + (f" err={err[:120]}" if err else ""), flush=True)
