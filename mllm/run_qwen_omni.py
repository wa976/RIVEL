"""Zero-shot Qwen2.5-Omni and Qwen3-Omni on OV-AVEBench.

    python mllm/run_qwen_omni.py --family qwen25 --model Qwen/Qwen2.5-Omni-7B --out mllm/answers/qwen2.5-omni-7b_test.jsonl
    python mllm/run_qwen_omni.py --family qwen3 --model Qwen/Qwen3-Omni-30B-A3B-Instruct --load_4bit --out mllm/answers/qwen3-omni-30b-a3b_test.jsonl

Videos already in the output file are skipped.
"""
import argparse
import json
import os
import time

import torch
import transformers
from qwen_omni_utils import process_mm_info

from prompt import PROMPT, audio_path, frame_paths, parse, videos

SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving "
          "auditory and visual inputs, as well as generating text and speech.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", default="qwen25", choices=["qwen25", "qwen3"])
    parser.add_argument("--model", default="Qwen/Qwen2.5-Omni-7B")
    parser.add_argument("--load_4bit", action="store_true", help="4-bit NF4 for the language model only")
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    done = {json.loads(l)["vid_name"] for l in open(args.out)} if os.path.exists(args.out) else set()
    todo = [r for r in videos(args.split) if r["vid_name"] not in done]
    if args.family == "qwen25":
        model_cls, proc_cls = transformers.Qwen2_5OmniThinkerForConditionalGeneration, transformers.Qwen2_5OmniProcessor
    else:
        model_cls, proc_cls = transformers.Qwen3OmniMoeThinkerForConditionalGeneration, transformers.Qwen3OmniMoeProcessor
    kwargs = dict(torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    if args.load_4bit:
        kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["audio_tower", "visual", "lm_head"])
    model = model_cls.from_pretrained(args.model, **kwargs)
    processor = proc_cls.from_pretrained(args.model)

    t0 = time.time()
    with open(args.out, "a") as f:
        for n, r in enumerate(todo, 1):
            conv = [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                {"role": "user", "content": [
                    {"type": "video", "video": [f"file://{p}" for p in frame_paths(args.split, r)], "sample_fps": 1.0},
                    {"type": "audio", "audio": audio_path(args.split, r)},
                    {"type": "text", "text": PROMPT},
                ]},
            ]
            text = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
            audios, images, vids = process_mm_info(conv, use_audio_in_video=False)
            inputs = processor(text=text, audio=audios, images=images, videos=vids, return_tensors="pt",
                               padding=True, use_audio_in_video=False, fps=1.0)
            inputs = inputs.to(model.device).to(torch.bfloat16)
            with torch.no_grad():
                ids = model.generate(**inputs, use_audio_in_video=False, max_new_tokens=40, do_sample=False,
                                     stop_strings=["\n"], tokenizer=processor.tokenizer)
            answer = processor.batch_decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            cls, seconds = parse(answer)
            f.write(json.dumps(dict(vid_name=r["vid_name"], cls_name=r["cls_name"], answer=answer,
                                    pred_class=cls, seconds=seconds)) + "\n")
            f.flush()
            if n % 100 == 0:
                print(f"{n}/{len(todo)} videos, {(time.time() - t0) / n:.2f} s/video", flush=True)


if __name__ == "__main__":
    main()
