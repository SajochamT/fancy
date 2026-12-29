"""팀 연동용 창구. 인물 번호나 소비 유형을 넣으면 데이트 추천을 돌려줍니다.
사용: from date_api import 추천하기;  추천하기({"인물": "여02", "내성향": "외식형", "예산": 100000, "시간대": "저녁"})"""
import json
from pathlib import Path
from recommend import Recommender

HERE = Path(__file__).resolve().parent
별명 = {"맛집형": "외식형", "분위기형": "꾸미기형", "집데이트형": "집형", "장보기형": "집형"}  # 기획서와 화면의 이름 → 소비 유형
인물표 = json.loads((HERE / "characters.json").read_text(encoding="utf-8"))
처음값 = json.loads((HERE / "character_start.json").read_text(encoding="utf-8"))  # 이태우 담당이 정한 인물별 처음 값(값이 있는 인물만)
인물음식 = json.loads((HERE / "character_food.json").read_text(encoding="utf-8"))  # 인물이 좋아하는 음식(정해진 인물만)
인물이름 = json.loads((HERE / "character_name.json").read_text(encoding="utf-8"))  # 캐릭터 이름과 얼굴 파일(20명)
칸 = {"인물", "성향", "내성향", "예산", "시간대", "n", "놀거리", "날짜", "개인선택", "제외", "싫어요"}
R = Recommender()

def 번호(인물):
    """영어 번호를 원래 번호로 바꿈: f06 → 여06, m02 → 남02. 원래 번호는 그대로 둠"""
    return {"f": "여", "m": "남"}.get(인물[:1].lower(), 인물[:1]) + 인물[1:] if isinstance(인물, str) else 인물

def 누구(인물):
    """결과 맨 앞에 붙이는 인물의 번호, 이름, 얼굴 파일 이름. 정해지지 않았으면 None"""
    x = 인물이름.get(번호(인물), {}); return {"인물": 인물, "이름": x.get("이름"), "얼굴파일": x.get("얼굴파일")}

def 추천하기(요청):
    """잘못된 값이면 ValueError. 결과는 example.json과 같고, 인물 칸과 추천마다 고르면_더할값 칸이 더 있습니다."""
    if not isinstance(요청, dict): raise ValueError("요청은 {\"예산\": 100000, ...} 모양이어야 합니다")
    if 모름 := set(요청) - 칸: raise ValueError(f"모르는 칸입니다: {sorted(모름)}. 쓸 수 있는 칸: {sorted(칸)}")
    q = {k: v for k, v in 요청.items() if v is not None}
    인물, 성향 = q.pop("인물", None), q.pop("성향", None)
    if (인물 is None) == (성향 is None): raise ValueError("인물과 성향 가운데 하나만 넣어 주세요")
    if 인물 is not None:
        if not isinstance(인물, str) or 번호(인물) not in 인물표: raise ValueError(f"인물은 {list(인물표)} 가운데 하나이거나 f01~f10, m01~m10입니다: {인물}")
        성향 = 인물표[번호(인물)]
    for k in ("예산", "n"):
        if k in q and (isinstance(q[k], bool) or not isinstance(q[k], int) or q[k] <= 0): raise ValueError(f"{k}은(는) 0보다 큰 정수여야 합니다")
    if "예산" not in q: raise ValueError("예산(두 사람, 원)이 필요합니다")
    for k in ("개인선택", "싫어요"):
        if k in q and not isinstance(q[k], dict): raise ValueError(f'{k}은(는) {{"카페": 1}}처럼 이름과 횟수로 주세요')
    if "제외" in q and not (isinstance(q["제외"], list) and all(isinstance(x, str) for x in q["제외"])): raise ValueError('제외는 ["술"]처럼 목록으로 주세요')
    if not isinstance(성향, str): raise ValueError("성향은 글자로 주세요")
    if "내성향" in q:
        if not isinstance(q["내성향"], str): raise ValueError("내성향은 글자로 주세요")
        q["내성향"] = 별명.get(q["내성향"], q["내성향"])
    out = R.recommend(별명.get(성향, 성향), q.pop("예산"), 인물값=처음값.get(번호(인물)), **q)
    for r in out["추천"]: r["고르면_더할값"] = R.picked(r)
    return {**누구(인물), **out}

def 세코스(요청):
    """궁합 점수를 위한 고르기. 맛집·분위기·집 코스를 하나씩 묶어 횟수만큼 돌려줍니다. 예: 세코스({"인물": "여02", "내음식": "양식", "예산": 50000, "시간대": "낮"})
    사용자가 고른 코스의 유형을 세면 됩니다. 첫 차례는 상대, 둘째는 내가 좋아하는 음식을 세 코스에 똑같이 넣습니다. 상대음식을 넣으면 인물표보다 먼저 씁니다.
    다음 데이트에서는 앞 결과의 본동네를 그대로 넘기면 새 동네가 나옵니다."""
    if not isinstance(요청, dict): raise ValueError("요청은 {\"예산\": 50000, ...} 모양이어야 합니다")
    if 모름 := set(요청) - {"인물", "상대음식", "내음식", "예산", "시간대", "횟수", "날짜", "제외", "본동네"}: raise ValueError(f"모르는 칸입니다: {sorted(모름)}. 쓸 수 있는 칸: 인물, 상대음식, 내음식, 예산, 시간대, 횟수, 날짜, 제외, 본동네")
    q = {k: v for k, v in 요청.items() if v is not None}
    if isinstance(q.get("예산"), bool) or not isinstance(q.get("예산"), int) or q["예산"] <= 0: raise ValueError("예산(두 사람, 원)은 0보다 큰 정수여야 합니다")
    if "제외" in q and not (isinstance(q["제외"], list) and all(isinstance(x, str) for x in q["제외"])): raise ValueError('제외는 ["술"]처럼 목록으로 주세요')
    if (인물 := q.pop("인물", None)) is not None:
        if not isinstance(인물, str) or 번호(인물) not in 인물표: raise ValueError(f"인물은 {list(인물표)} 가운데 하나이거나 f01~f10, m01~m10입니다: {인물}")
        if "상대음식" not in q and 번호(인물) in 인물음식: q["상대음식"] = 인물음식[번호(인물)]
    return {**누구(인물), **R.choices(q.pop("예산"), **q)}

def 더하기(개인선택, 더할값):
    """사용자가 추천 하나를 고르면 그 추천의 고르면_더할값을 지금까지의 개인선택에 더합니다."""
    out = dict(개인선택 or {})
    for k, v in 더할값.items(): out[k] = out.get(k, 0) + v
    return out
