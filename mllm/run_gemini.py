"""Zero-shot Gemini on OV-AVEBench. The API key is read from GEMINI_API_KEY.

    python mllm/run_gemini.py --out mllm/answers/gemini-3-flash_test.jsonl

Videos already in the output file are skipped.
"""
import argparse
import io
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import soundfile as sf
from google import genai
from google.genai import types

from prompt import PROMPT, audio_path, frame_paths, parse, videos


def mono_wav(path):
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    buf = io.BytesIO()
    sf.write(buf, audio.mean(axis=1), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gemini-3-flash-preview")
    parser.add_argument("--split", default="test")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    done = {json.loads(l)["vid_name"] for l in open(args.out)} if os.path.exists(args.out) else set()
    todo = [r for r in videos(args.split) if r["vid_name"] not in done]
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    config = types.GenerateContentConfig(temperature=0.0, max_output_tokens=2048)
    lock = threading.Lock()

    def work(r):
        parts = [types.Part.from_bytes(data=open(p, "rb").read(), mime_type="image/jpeg")
                 for p in frame_paths(args.split, r)]
        parts.append(types.Part.from_bytes(data=mono_wav(audio_path(args.split, r)), mime_type="audio/wav"))
        parts.append(types.Part.from_text(text=PROMPT))
        for attempt in range(8):
            try:
                resp = client.models.generate_content(model=args.model, contents=parts, config=config)
                break
            except Exception as e:  # rate limit or server error
                if attempt == 7:
                    print(f"failed {r['vid_name']}: {str(e)[:200]}", flush=True)
                    return
                time.sleep(min(60, 2 ** attempt))
        cls, seconds = parse(resp.text)
        rec = dict(vid_name=r["vid_name"], cls_name=r["cls_name"], answer=resp.text, pred_class=cls, seconds=seconds)
        with lock, open(args.out, "a") as f:
            f.write(json.dumps(rec) + "\n")

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(work, todo))


if __name__ == "__main__":
    main()
