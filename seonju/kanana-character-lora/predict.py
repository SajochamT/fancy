"""캐릭터 번호, 관계, 앞 대화, 내 말을 넣으면 직접 학습한 모델의 답 하나가 나온다. 윈도우, 맥, 리눅스에서 쓴다.

    python predict.py                                         example_input.json으로 실행
    python predict.py --character 남03 --stage 썸 --chat       캐릭터를 골라 이어서 대화하기 (끝내려면 q)
    python predict.py --base 폴더                             이미 받아 둔 원본 모델 폴더 쓰기

처음 한 번은 카카오의 원본 모델(약 7GB)을 내려받는다.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "kakaocorp/kanana-2-3b-instruct"
REVISION = "6a5d7889964c4c590299d16e309eabab1f73f8a9"      # 학습에 쓴 원본의 판
MAX_INPUT = 360                                             # 시험할 때와 같은 입력 길이(토큰). 넘으면 오래된 대화부터 뺀다
STAGES = ("썸", "연인")                                      # 학습한 관계 두 가지
CHARACTERS = json.loads((HERE / "characters.json").read_text(encoding="utf-8"))


def load_model(base: str | None = None):
    """(모델, 토크나이저). 엔비디아 그래픽카드나 애플 칩이 있으면 쓰고, 없으면 CPU로 한다."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    where = {"pretrained_model_name_or_path": base or BASE, **({} if base else {"revision": REVISION})}
    tokenizer = AutoTokenizer.from_pretrained(**where)
    model = AutoModelForCausalLM.from_pretrained(**where, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, str(HERE)).to(device).eval()      # LoRA 세기는 adapter_config.json (80 ÷ 8 = 10)
    return model, tokenizer


def system_text(character: str, stage: str) -> str:
    """학습할 때와 같은 꼴의 설정문."""
    if character not in CHARACTERS or stage not in STAGES:
        raise ValueError(f"character는 {', '.join(CHARACTERS)} 가운데 하나, stage는 {' 또는 '.join(STAGES)}")
    return CHARACTERS[character]["설정문"] + f"\n관계: {stage}"


def predict(character: str, stage: str, history: list[dict], message: str, seed: int | None = 42, loaded=None) -> dict:
    """답 하나: {"answer": 캐릭터의 답}. 여러 번 부를 때는 loaded=load_model()을 넘기면 빠르다."""
    import torch

    model, tokenizer = loaded or load_model()
    past = list(history)
    while True:
        messages = [{"role": "system", "content": system_text(character, stage)}, *past, {"role": "user", "content": message}]
        x = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        if x["input_ids"].shape[1] <= MAX_INPUT or not past:
            break
        past = past[2:]
    if seed is not None:
        torch.manual_seed(seed)
    x = x.to(model.device)
    with torch.inference_mode():
        out = model.generate(**x, max_new_tokens=150, do_sample=True, temperature=0.7, top_p=0.9, top_k=0, pad_token_id=tokenizer.pad_token_id)
    return {"answer": tokenizer.decode(out[0, x["input_ids"].shape[1]:], skip_special_tokens=True).strip()}


def chat(character: str, stage: str, loaded):
    name, history = CHARACTERS[character]["이름"], []
    print(f"{name} · {stage} · 끝내려면 q")
    while (said := input("나> ").strip()) != "q":
        if not said:
            continue
        t0 = time.time()
        answer = predict(character, stage, history, said, seed=None, loaded=loaded)["answer"]
        history += [{"role": "user", "content": said}, {"role": "assistant", "content": answer}]
        print(f"{name}> {answer}   ({time.time() - t0:.1f}초)")


def main():
    parser = argparse.ArgumentParser(description="직접 학습한 캐릭터 대화 모델의 답을 만든다")
    parser.add_argument("--input", default="example_input.json", help="입력 파일 (이 폴더 기준 경로)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base", default=None, help="이미 받아 둔 원본 모델 폴더")
    parser.add_argument("--chat", action="store_true", help="이어서 대화하기")
    parser.add_argument("--character", default="여01", choices=list(CHARACTERS))
    parser.add_argument("--stage", default="썸", choices=STAGES)
    args = parser.parse_args()
    for stream in (sys.stdin, sys.stdout):
        stream.reconfigure(encoding="utf-8")
    loaded = load_model(args.base)
    if args.chat:
        return chat(args.character, args.stage, loaded)
    data = json.loads((HERE / args.input).read_text(encoding="utf-8"))
    print(json.dumps(predict(data["character"], data["stage"], data["history"], data["message"], seed=args.seed, loaded=loaded), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
