"""캐릭터 설정, 앞 대화, 내 말을 넣으면 직접 학습한 모델(Kanana-Dialogue-LoRA)의 답 하나가 나온다.

    python3 predict.py                     example_input.json으로 실행
    python3 predict.py --input 파일.json   다른 입력 파일 쓰기 (이 폴더 기준 경로)

애플 칩(M1 이상) 맥에서만 된다. 처음 한 번은 카카오의 원본 모델을 내려받아 8비트로 바꾸므로 오래 걸린다.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "kakaocorp/kanana-2-3b-instruct"
REVISION = "6a5d7889964c4c590299d16e309eabab1f73f8a9"      # 학습에 쓴 원본의 판
BASE_8BIT = HERE / "base-8bit"                              # 바꾼 원본을 두는 곳 (깃에 올리지 않는다)


def load_model():
    from mlx_lm import convert, load

    if not (BASE_8BIT / "config.json").exists():
        print("원본 모델을 내려받아 8비트로 바꿉니다. 처음 한 번만 합니다.", file=sys.stderr)
        convert(hf_path=BASE, mlx_path=str(BASE_8BIT), quantize=True, q_bits=8, revision=REVISION)
    return load(str(BASE_8BIT), adapter_path=str(HERE))     # LoRA 세기(scale 10)는 adapter_config.json에 적혀 있다


def predict(system: str, history: list[dict], message: str, seed: int = 42, loaded=None) -> dict:
    """답 하나: {"answer": 캐릭터의 답}. 여러 번 부를 때는 loaded=load_model()을 넘기면 빠르다."""
    import mlx.core as mx
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = loaded or load_model()
    messages = [{"role": "system", "content": system}, *history, {"role": "user", "content": message}]
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    mx.random.seed(seed)
    text = generate(model, tokenizer, prompt, max_tokens=150, sampler=make_sampler(temp=0.7, top_p=0.9))
    return {"answer": text.strip()}


def main():
    parser = argparse.ArgumentParser(description="직접 학습한 대화 모델의 답 하나를 만든다")
    parser.add_argument("--input", default="example_input.json", help="입력 파일 (이 폴더 기준 경로)")
    parser.add_argument("--seed", type=int, default=42, help="같은 수를 넣으면 같은 답이 나온다")
    args = parser.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        sys.exit("이 모델은 애플 칩(M1 이상) 맥에서만 실행할 수 있습니다.")

    data = json.loads((HERE / args.input).read_text(encoding="utf-8"))
    result = predict(data["system"], data["history"], data["message"], seed=args.seed)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
