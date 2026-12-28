"""서울의 한 동네와 업종에서 20·30대 주말 결제 건수를 예측합니다.

사용: python predict.py                    (example_input.json을 씀)
      python predict.py 입력.json 모델.txt
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def predict(row, model_path=HERE / "date_demand_lgbm.txt"):
    """row: 입력 34칸(dict). 돌려주는 값: 분기 전체의 20·30대 주말 결제 건수"""
    if not Path(model_path).exists():
        raise FileNotFoundError(f"모델 파일이 없습니다: {model_path}\n이재혁에게 받아 predict.py와 같은 폴더에 두세요.")
    model = lgb.Booster(model_str=Path(model_path).read_text(encoding="utf-8"))
    missing = [c for c in model.feature_name() if c not in row]
    if missing:
        raise ValueError(f"입력에 없는 칸: {missing}")
    x = pd.DataFrame([row])[model.feature_name()]
    known = model.pandas_categorical[0]
    if row["biz"] not in known:
        raise ValueError(f"모르는 업종: {row['biz']}. 쓸 수 있는 업종: {known}")
    x["biz"] = pd.Categorical(x["biz"], categories=known)
    x = x.astype({c: float for c in x.columns if c != "biz"})
    change = float(model.predict(x)[0])  # 작년 같은 분기와의 차이(로그)
    return {
        "업종": row["biz"],
        "예측_건수": round(float(np.expm1(row["same"] + change))),
        "작년_같은_분기_건수": round(float(np.expm1(row["same"]))),
        "작년보다_%": round(float(np.expm1(change)) * 100, 1),
    }


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "example_input.json"
    model = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "date_demand_lgbm.txt"
    try:
        result = predict(json.loads(source.read_text(encoding="utf-8")), model)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(str(e))
    print(json.dumps(result, ensure_ascii=False, indent=2))
