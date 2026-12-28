"""업종별로 쓴 금액을 넣으면 소비 유형(외식형, 꾸미기형, 집형) 하나를 알려 줍니다.

사용: python predict.py                 (example_input.json을 씀)
      python predict.py 입력.json
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent


def predict(amounts, model_path=HERE / "lifestyle_kmeans.joblib"):
    """amounts: {업종 이름: 쓴 금액(원)}. 안 쓴 업종은 빼도 됩니다."""
    saved = joblib.load(model_path)
    group_of = {c: g for g, names in saved["categories"].items() for c in names}
    unknown = [c for c in amounts if c not in group_of]
    if unknown:
        raise ValueError(f"모르는 업종: {unknown}\n쓸 수 있는 업종: {list(group_of)}")

    total = dict.fromkeys(saved["groups"], 0.0)
    for category, amount in amounts.items():
        if not np.isfinite(amount) or amount < 0:
            raise ValueError(f"금액은 0 이상의 숫자여야 합니다: {category} {amount}")
        total[group_of[category]] += amount
    spent = sum(total.values())
    if spent == 0:
        raise ValueError("쓴 금액이 모두 0입니다.")

    share = {g: v / spent for g, v in total.items()}
    label = int(saved["kmeans"].predict(np.array([list(share.values())]))[0])
    return {
        "유형": saved["types"][label],
        "묶음별_비중_%": {g: round(100 * v, 1) for g, v in share.items()},
        "전체_평균의_몇_배": {g: round(v / saved["average"][g], 2) for g, v in share.items()},
    }


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "example_input.json"
    try:
        result = predict(json.loads(source.read_text(encoding="utf-8")))
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(str(e))
    print(json.dumps(result, ensure_ascii=False, indent=1))
