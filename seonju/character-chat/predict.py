"""캐릭터 설정, 앞 대화, 내 말을 넣으면 캐릭터의 답 하나가 나온다.

    python3 predict.py --fake              키 없이 가짜 답으로 실행
    python3 predict.py                     GPT-6 Luna가 답한다 (환경 변수 OPENAI_API_KEY 필요)
    python3 predict.py --input 파일.json   다른 입력 파일 쓰기 (이 폴더 기준 경로)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = "gpt-6-luna"

GUIDE = """너는 아래 설정의 가상 인물이고, 상대와 메신저로 대화하고 있다.

[설정]
{character}

[대화 방법]
- 한두 문장으로 짧게, 설정의 말투로 답한다.
- 앞 대화를 이어받는다. 상대가 이미 알려 준 것은 다시 묻지 않는다.
- 상대가 말하지 않은 일을 아는 척하지 않는다.
- 설정을 그대로 읽어 주지 않고 자연스럽게 드러낸다.
- 상대가 진지하게 사람인지 물으면 AI 캐릭터라고 답한다."""


def predict(character: dict, history: list[dict], message: str, fake: bool = False) -> dict:
    """답 하나: {"answer": 캐릭터의 답, "model": 답한 모델}"""
    if fake:
        return {"answer": f"(가짜 답) {character['이름']}: \"{message}\"라고 하셨네요.", "model": "fake"}

    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        sys.exit("환경 변수 OPENAI_API_KEY가 없습니다. 키 없이 실행하려면 --fake를 붙이세요.")

    from openai import OpenAI, OpenAIError      # --fake는 설치 없이도 실행되도록 여기서 불러온다

    try:
        response = OpenAI(api_key=key, timeout=30, max_retries=0).responses.create(
            model=MODEL,
            instructions=GUIDE.format(character="\n".join(f"{k}: {v}" for k, v in character.items())),
            input=[*history, {"role": "user", "content": message}],
            reasoning={"effort": "none"},
            temperature=0.7,
            top_p=0.9,
            max_output_tokens=150,
            store=False,                        # OpenAI에 대화를 저장하지 않는 설정
        )
    except OpenAIError as e:
        sys.exit(f"답을 받지 못했습니다 ({type(e).__name__}).")
    answer = response.output_text.strip()
    if not answer:
        sys.exit("빈 답이 왔습니다. 다시 실행해 주세요.")
    return {"answer": answer, "model": response.model}


def main():
    parser = argparse.ArgumentParser(description="캐릭터의 답 하나를 만든다")
    parser.add_argument("--input", default="example_input.json", help="입력 파일 (이 폴더 기준 경로)")
    parser.add_argument("--fake", action="store_true", help="키 없이 가짜 답으로 실행")
    args = parser.parse_args()

    data = json.loads((HERE / args.input).read_text(encoding="utf-8"))
    result = predict(data["character"], data["history"], data["message"], fake=args.fake)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
