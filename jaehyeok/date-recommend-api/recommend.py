"""소비 성향·예산·시간대를 넣으면 데이트 코스와 두 사람 예상 비용을 돌려줍니다.
사용: python recommend.py 외식형 100000 저녁      (팀 연동: from recommend import Recommender)"""
import json, sys
from datetime import date
from itertools import permutations, product
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ORDER = ["쇼핑", "식사", "카페", "놀거리", "술"]
PLAY = {"낮": ["영화", "전시", "공연", "체험", "산책", "축제"], "저녁": ["영화", "공연", "야경", "산책", "전시", "축제"]}
SAME = 2  # 한 번에 보여 주는 추천에서 같은 식사·놀거리·쇼핑 업종이 나올 수 있는 횟수(정한 값)
TRUST = 5  # 유형(집단) 정보를 개인이 고른 활동 몇 번어치로 칠지(정한 값, experiments/개인화_시험.py에서 비교)
HALF = .5  # 싫어요 한 번마다 가중치에 곱하는 값(정한 값)
NEAR = .8  # 고른 놀거리 종류가 있는 동을 먼저 고르되, 점수가 1위의 80%는 되어야 함(정한 값)
GROCERY = ["육류판매", "청과상", "반찬가게"]  # 집 코스의 장보기에서 고르는 가게. 슈퍼마켓은 늘 함께 들름
# 세 코스에 똑같이 넣을 음식: (식당 업종, 집 코스에서 장을 볼 가게). 장 볼 가게는 정한 값
FOOD = {"한식": ("한식음식점", ["육류판매", "반찬가게"]), "양식": ("양식음식점", ["육류판매", "청과상"]), "일식": ("일식음식점", ["육류판매", "청과상"]),
        "중식": ("중식음식점", ["육류판매", "청과상"]), "분식": ("분식전문점", ["청과상", "반찬가게"]), "치킨": ("치킨전문점", ["육류판매"])}
SHOW = {"집형": "장보기형"}  # 화면에 보이는 유형 이름. 계산과 코드에서는 집형을 그대로 씀
CARD = {"외식형": "맛집 코스", "꾸미기형": "분위기 코스", "집형": "집 코스"}
WALK = 1000  # 동 가운데에서 직선 1km 안의 장소만 붙임(정한 값)

def eul(w):
    """받침에 맞춰 을/를을 붙임"""
    return w + ("을" if (ord(w[-1]) - 0xAC00) % 28 else "를")

def eun(w):
    """받침에 맞춰 은/는을 붙임"""
    return w + ("은" if (ord(w[-1]) - 0xAC00) % 28 else "는")

def gwa(w):
    """받침에 맞춰 과/와를 붙임"""
    return w + ("과" if (ord(w[-1]) - 0xAC00) % 28 else "와")

class Recommender:
    def __init__(self, pred=None, mix=(.6, .2, .2)):
        """mix: 업종 안 순위(0~1)로 바꾼 수요·주말 비중·시간대 비중을 섞는 비율. 정한 값이며 None이면 수요×시간대 비중(비교용)"""
        self.cfg = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
        self.shops = pd.read_parquet(HERE / "out/shops.parquet")
        p = pd.read_parquet(HERE / "out/pred.parquet") if pred is None else pred.copy()
        p["biz"] = p.biz.astype(str)
        if pred is None and (HERE / "out/pay.parquet").exists():  # 화면용 비용은 최근 4분기 결제액. 없으면 예측에 쓴 직전 분기 금액
            new = pd.read_parquet(HERE / "out/pay.parquet").set_index(["code", "biz"]).P
            p["P"] = pd.Series(pd.MultiIndex.from_frame(p[["code", "biz"]]).map(new), p.index).astype(float).fillna(p.P)
        z = pd.read_csv(HERE / "out/biz.csv").set_index("biz")  # 식사·술은 낮과 저녁의 1건 금액이 크게 달라 업종 평균 배수로 맞춤
        self.hour = {b: {"낮": r["낮1건"] / r["1건금액"], "저녁": r["저녁1건"] / r["1건금액"]} for b, r in z.iterrows() if self.cfg["업종"][b][0] in ("식사", "술")}
        p["act"] = p.biz.map(lambda b: self.cfg["업종"][b][0])
        p["cost"] = p.P * p.biz.map(lambda b: self.cfg["업종"][b][1])
        mid = p.groupby("biz").P.transform("median")
        p = p[p.P.between(mid / 3, mid * 3)]  # 도매·단체 결제가 섞인 듯한 금액은 추천에서 뺌
        r = p.groupby("biz")[["N", "rw", "re", "rd"]].rank(pct=True)
        for t, c in (("저녁", "re"), ("낮", "rd")):
            p[t] = mix[0] * r.N + mix[1] * r.rw + mix[2] * r[c] if mix else (p.N * p[c]).groupby(p.biz).rank(pct=True)
        p["비쌈"] = p.cost.rank(pct=True)
        d = pd.read_parquet(HERE / "out/dong.parquet")
        self.dong, self.by = d, {}
        self.play = pd.read_parquet(HERE / "out/activities.parquet") if (HERE / "out/activities.parquet").exists() else None
        self.memo = {}
        self.mid = self.shops.groupby("code")[["lat", "lon"]].median()
        장, 장가게 = HERE / "out/grocery.parquet", HERE / "out/grocery_shops.parquet"  # 집 코스의 장보기. 없으면 세코스를 쓸 수 없음
        self.장 = {c: a.set_index("biz") for c, a in pd.read_parquet(장).groupby("code")} if 장.exists() else {}
        self.장가게 = pd.concat([pd.read_parquet(장가게), self.shops[self.shops.biz == "제과점"]]) if 장가게.exists() else None
        p["lo"], p["hi"] = p.cost * np.exp(p.lo), p.cost * np.exp(p.hi)
        for x in p[p.code.isin(d.index)].itertuples():
            self.by.setdefault(x.code, {}).setdefault(x.act, []).append((x.biz, {"낮": x.낮, "저녁": x.저녁}, x.비쌈, x.cost, x.lo, x.hi))

    def acts(self, 성향, 시간대):
        """코스에 넣을 활동과 가중치. 성향은 유형 이름이거나, 두 사람을 함께 볼 때의 (상대 유형, 내 유형 또는 None, 인물값)"""
        if isinstance(성향, tuple): return self.pair(성향, 시간대)[:2]
        return self.third(self.cfg["성향"][성향], 시간대)

    def pair(self, 성향, 시간대):
        """상대와 나의 활동을 하나씩 넣은 코스. 돌려주는 값: 활동, 가중치, (상대다운 활동, 나다운 활동) 또는 None(두 사람의 활동이 겹쳐 나눌 수 없을 때)
        인물값: 이태우 담당이 정한 인물별 처음 값. 사용자의 선택과 섞이지 않게 상대의 가중치에 먼저 더합니다."""
        상대, 나, 값 = 성향; p = self.personal(상대, 시간대, dict(값))[1] if 값 else self.cfg["성향"][상대]
        base = self.third(p, 시간대)[0]
        if 나 is None: return base, p, None
        m = self.cfg["성향"][나]; mine = self.third(m, 시간대)[0]; P, M = (sum(x[a] for a in ORDER) for x in (p, m))
        gap = {a: p[a] / P - m[a] / M for a in ORDER}
        설정 = [a for a in base if a != "식사" and dict(값).get(a)]  # 인물 설정이 가리키는 활동이 있으면 그것을 상대의 활동으로
        a, b = max(((a, b) for a in 설정 or base for b in mine if a != b and "식사" not in (a, b)), key=lambda x: gap[x[0]] - gap[x[1]])
        fit = {k: (p.get("업종맞음", {}).get(k, 1) + m.get("업종맞음", {}).get(k, 1)) / 2 for k in self.cfg["업종"]}
        w = {**p, **{k: (p[k] / P + m[k] / M) / 2 for k in ORDER}, "가격민감": (p["가격민감"] + m["가격민감"]) / 2, "업종맞음": fit}
        return sorted(["식사", a, b], key=ORDER.index), w, (a, b) if gap[a] > 0 > gap[b] else None

    def third(self, w, 시간대):
        rest = {a: w[a] for a in (["쇼핑", "놀거리"] if 시간대 == "낮" else ["술", "놀거리", "쇼핑"])}
        third = max(rest, key=rest.get)
        return sorted(["식사", "카페"] + ([third] if rest[third] > 0 else []), key=ORDER.index), w

    def act_of(self, k, 칸):
        """활동·업종·놀거리 종류의 이름이 어느 활동인지"""
        kinds = sorted({k for v in PLAY.values() for k in v}); biz = self.cfg["업종"]
        a = k if k in ORDER else biz[k][0] if k in biz else "놀거리" if k in kinds else None
        if a is None: raise ValueError(f"{칸}에는 활동 {ORDER}, 업종 {list(biz)}, 놀거리 종류 {kinds}만 쓸 수 있습니다: {k}")
        return a

    def counts(self, 횟수, 칸):
        """이름별 횟수를 확인하고 {활동: 횟수}와 {업종·종류: 횟수}로 나눔"""
        n, sub = dict.fromkeys(ORDER, 0), {}
        for k, v in (횟수 or {}).items():
            a = self.act_of(k, 칸)
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 0: raise ValueError(f"{칸}의 값은 0 이상의 정수여야 합니다: {k}={v}")
            if k in ORDER: n[a] += v
            elif v: sub[k] = v
        return n, sub

    def banned(self, 제외):
        """제외한 이름을 (활동, 업종, 놀거리 종류)로 펼침. 활동의 업종이 모두 빠지면 그 활동도 뺌"""
        if isinstance(제외, str): raise ValueError('제외는 ["술"]처럼 목록으로 주세요')
        biz, kinds = self.cfg["업종"], {k for v in PLAY.values() for k in v}; no = set(제외 or ())
        for k in no: self.act_of(k, "제외")
        업종 = {b for b in biz if b in no or biz[b][0] in no}
        활동 = {a for a in ORDER if all(b in 업종 for b in biz if biz[b][0] == a)}
        return 활동, 업종, kinds if "놀거리" in no else kinds & no

    def personal(self, 성향, 시간대, 개인선택, 제외=None, 싫어요=None):
        """유형의 가중치에서 시작해 개인이 고른 횟수로 고칩니다. 돌려주는 값: 코스 활동, 가중치(업종맞음 포함), 활동별 횟수, 세부 횟수.
        개인선택: {"놀거리": 3, "전시": 1, "양식음식점": 2}처럼 활동·업종·놀거리 종류의 횟수. 업종과 종류는 그 활동을 고른 것으로도 셉니다.
        싫어요: 같은 모양. 한 번마다 가중치를 HALF배로 낮춤. 업종이나 종류를 싫어해도 활동 전체를 낮추지는 않습니다."""
        base, w = self.acts(성향, 시간대); biz = self.cfg["업종"]
        n, sub = self.counts(개인선택, "개인선택"); 싫, 싫세부 = self.counts(싫어요, "싫어요"); no = self.banned(제외)[0]
        for k, v in sub.items(): n[self.act_of(k, "개인선택")] += v
        tot, W = sum(n.values()), sum(w[a] for a in ORDER)
        new = {**w, **{a: (TRUST * w[a] / W + n[a]) / (TRUST + tot) for a in ORDER}}
        if no or any(싫.values()):
            cut = {a: 0 if a in no else new[a] * HALF ** 싫[a] for a in ORDER}; s = sum(cut.values())
            new.update({a: v / s if s else 0 for a, v in cut.items()})
        fit = dict(w.get("업종맞음", {}))
        for a in ORDER:  # 같은 활동 안에서도 고른 업종은 1에, 고르지 않은 업종은 0에 가까워짐
            m = {b: sub[b] for b in sub if b in biz and biz[b][0] == a}
            if m:
                M, top = sum(m.values()), max(m.values())
                for b in biz:
                    if biz[b][0] == a: fit[b] = (TRUST * fit.get(b, 1) + M * m.get(b, 0) / top) / (TRUST + M)
        for b, v in 싫세부.items():
            if b in biz: fit[b] = fit.get(b, 1) * HALF ** v
        new["업종맞음"] = fit
        # 식사는 늘 넣고(제외했을 때만 뺌), 남은 자리는 (유형의 기본 코스 = TRUST번을 활동 셋에 나눈 것) + 고른 횟수가 많은 활동. 싫다고 한 활동은 기본 코스의 몫을 잃고, 대신할 활동이 있으면 빠짐
        rest = [a for a in ORDER if a != "식사" and a not in no and not (a == "술" and 시간대 == "낮")]
        keep = lambda a: a in base and not 싫[a]
        first = [] if "식사" in no else ["식사"]
        seat = sorted(rest, key=lambda a: (TRUST / len(base) * keep(a) + n[a] * HALF ** 싫[a], keep(a), not 싫[a], new[a]), reverse=True)[:len(base) - len(first)]
        return sorted(first + seat, key=ORDER.index), new, n, sub

    @staticmethod
    def picked(추천):
        """사용자가 고른 추천 한 곳을 개인선택에 더할 횟수로 바꿉니다."""
        return {c["업종"]: 1 for c in 추천["코스"]}

    def near(self, 시간대, 날짜):
        """동마다 걸어갈 만한 놀거리. 그 날짜에 열리는 행사만 넣고, 요금을 아는 곳과 가까운 곳을 앞에 둡니다."""
        a, d = self.play, pd.Timestamp(날짜 or date.today())
        if (시간대, d) in self.memo: return self.memo[시간대, d]
        a = a[a[시간대] & a.종류.isin(PLAY[시간대]) & ~(a.시작 > d) & ~(a.끝 < d)].reset_index(drop=True)
        m = self.mid.loc[[c for c in self.by if c in self.mid.index]]
        hit = cKDTree(np.c_[a.lon * 88300, a.lat * 111000]).query_ball_point(np.c_[m.lon * 88300, m.lat * 111000], WALK)
        n = [len(i) for i in hit]; x = a.iloc[np.concatenate(hit).astype(int)].assign(code=np.repeat(m.index, n))
        x["거리"] = np.hypot((x.lon - np.repeat(m.lon.to_numpy(), n)) * 88300, (x.lat - np.repeat(m.lat.to_numpy(), n)) * 111000)
        out = dict(list(x.assign(모름=x.비용1인.isna()).sort_values(["모름", "거리"]).groupby("code")))
        self.memo = {(시간대, d): out, **dict(list(self.memo.items())[:7])}  # 최근 8가지만 기억
        return out

    def unit(self, biz, 시간대):
        """1건 금액을 두 사람 비용으로 바꾸는 배수: 결제 횟수(가정) × 시간대"""
        return self.cfg["업종"][biz][1] * self.hour.get(biz, {}).get(시간대, 1)

    def rank(self, 성향, 예산, 시간대="저녁", 붙임=None, 막음=(), 활동=None, 가중치=None):
        """동마다 예산 안에서 가장 잘 맞는 업종 조합 하나를 골라 점수순으로 돌려줍니다.
        붙임: {동: 놀거리 비용}. 주면 식사·카페만 고르고 그 동들에서 놀거리 비용을 뺀 예산을 씁니다. 막음: 고르지 않을 업종.
        활동, 가중치: 개인의 선택을 반영한 값(personal). 주지 않으면 유형의 값을 그대로 씁니다."""
        acts, w = self.acts(성향, 시간대); out = []
        acts, w = 활동 or acts, 가중치 or w
        if 붙임 is not None: acts = [a for a in ("식사", "카페") if w[a] > 0]  # 제외한 활동은 가중치가 0
        h = lambda b: self.hour.get(b, {}).get(시간대, 1)
        tot, fit = sum(w[a] for a in acts), w.get("업종맞음", {})
        for code, g in self.by.items():
            if 붙임 is not None and code not in 붙임: continue
            한도 = 예산 - (붙임[code] if 붙임 is not None else 0)
            opt = [[(b, w[a] / tot * (s[시간대] * fit.get(b, 1) - w["가격민감"] * dear), c * h(b), lo * h(b), hi * h(b)) for b, s, dear, c, lo, hi in g.get(a, []) if b not in 막음] for a in acts]
            ok = [c for c in product(*opt) if sum(i[2] for i in c) <= 한도]
            if ok:
                c = max(ok, key=lambda c: sum(i[1] for i in c))
                out.append((code, sum(i[1] for i in c), [i[0] for i in c], [i[2] for i in c], sum(i[3] for i in c), sum(i[4] for i in c)))
        r = pd.DataFrame(out, columns=["code", "점수", "업종", "비용", "최소", "최대"]).sort_values("점수", ascending=False)
        return r.reset_index(drop=True), acts

    def places(self, code, biz, n=2, 곁=None, shops=None):
        """그 동에서 서로 가장 가까운 가게 묶음. 가게의 맛이나 분위기를 평가한 것은 아닙니다."""
        shops = self.shops if shops is None else shops
        s = shops[(shops.code == code) & (shops["상호명"] != "(이름 확인 필요)")]
        g = [s[s.biz == b] for b in biz]
        if not g or any(x.empty for x in g): return []
        xy = [np.c_[x.lon * 88300, x.lat * 111000] for x in g]  # 서울 위도에서 미터로 어림
        far, idx = np.zeros(len(g[0])), []
        if 곁 is not None: far += np.hypot(*(xy[0] - [곁.lon * 88300, 곁.lat * 111000]).T)  # 놀거리 장소에서 가까운 가게부터
        for q in xy[1:]:
            dist, i = cKDTree(q).query(xy[0]); far += np.where(dist < 15, 200, dist); idx.append(i)  # 같은 자리 겹침은 피함
        out, used = [], set()
        for k in np.argsort(far):
            rows = [g[0].iloc[k]] + [g[j + 1].iloc[i[k]] for j, i in enumerate(idx)]
            names = [r["상호명"] for r in rows]
            if used & set(names): continue
            used |= set(names)
            out.append([{"업종": b, "가게": r["상호명"], "주소": r["도로명주소"], "위도": float(r.lat), "경도": float(r.lon)} for b, r in zip(biz, rows)])
            if len(out) == n: break
        return out

    def recommend(self, 성향, 예산, 시간대="저녁", n=5, 구당최대=2, 놀거리=None, 날짜=None, 개인선택=None, 제외=None, 싫어요=None, 내성향=None, 인물값=None, 뺄동=()):
        """뺄동: 추천하지 않을 행정동 코드(choices가 이미 보여 준 동네를 뺄 때 씀).
        내성향: 사용자가 고른 자기 유형. 주면 성향은 상대의 유형이 되고, 한 코스에 식사와 두 사람의 활동을 하나씩 넣습니다. 인물값: 상대 인물의 처음 값. 예: {"놀거리": 1}
        개인선택: 지금까지 고른 활동·업종의 횟수. 주면(빈 {}도 됨) 유형에서 시작해 개인에 맞추고, 마지막 한 곳은 다른 활동을 넣어 취향을 더 알아봅니다.
        제외: ["술", "치킨전문점"]처럼 절대 넣지 않을 활동·업종·놀거리 종류. 좋아하는 것과 겹쳐도 제외가 이깁니다. 싫어요: {"쇼핑": 1}처럼 덜 나오게 할 것의 횟수.
        놀거리: 영화·전시·공연·체험·산책·야경·축제 가운데 하나를 주면 식사·카페에 그 장소를 붙인 코스를 만듭니다.
        주지 않으면 성향에 맞춘 코스를 그대로 쓰되, 낮의 노래방·당구장·PC방은 걸어갈 영화관이 있고 예산이 되면 영화로 바꿉니다(노래방 결제는 낮이 16%뿐)."""
        if 성향 not in self.cfg["성향"] or 시간대 not in ("낮", "저녁") or 예산 <= 0:
            raise ValueError(f"성향은 {list(self.cfg['성향'])}, 시간대는 낮/저녁, 예산은 0보다 커야 합니다")
        if 내성향 is not None and 내성향 not in self.cfg["성향"]: raise ValueError(f"내성향은 {list(self.cfg['성향'])} 가운데 하나입니다")
        if 놀거리 is not None and 놀거리 not in PLAY[시간대]:
            raise ValueError(f"{시간대}에 고를 수 있는 놀거리는 {PLAY[시간대]}입니다")
        뺀활동, 뺀업종, 뺀종류 = self.banned(제외); 싫 = self.counts(싫어요, "싫어요"); 싫 = {**싫[0], **싫[1]}
        out = {"성향": 성향, "내성향": 내성향, "예산": 예산, "시간대": 시간대, "놀거리": 놀거리, "개인선택": 개인선택, "제외": list(제외) if 제외 else None, "싫어요": 싫어요 or None}
        if 내성향 or 인물값: self.counts(인물값, "인물값"); 성향 = (성향, 내성향, tuple(sorted((인물값 or {}).items())))
        if 놀거리 in 뺀종류: return {**out, "추천": [], "안내": f"{eun(놀거리)} 제외한 놀거리예요. 제외를 풀거나 다른 놀거리를 골라 주세요."}
        near = self.near(시간대, 날짜) if self.play is not None else {}
        if 뺀종류: near = {c: a for c, a in ((c, a[~a.종류.isin(뺀종류)]) for c, a in near.items()) if len(a)}
        cost = lambda p: 0 if np.isnan(p.비용1인) else p.비용1인 * 2
        pick = {}
        if 놀거리:
            x = pd.concat(near.values()) if near else self.play.iloc[:0]
            pick = {p.code: p for p in x[(x.종류 == 놀거리) & ~(x.비용1인 * 2 > 예산)].drop_duplicates("code").itertuples()}
        붙임 = {c: cost(p) for c, p in pick.items()} if 놀거리 else None
        res, cnt, used, done, 막음 = [], {}, {}, set(뺄동), set()
        mine = 개인선택 is not None or bool(제외) or any(싫.values())
        base = self.acts(성향, 시간대)[0]
        acts, w, 횟수, 세부 = self.personal(성향, 시간대, 개인선택 or {}, 제외, 싫어요) if mine else (*self.acts(성향, 시간대), {}, {})
        kinds = sorted((k for k in 세부 if k in PLAY[시간대] and k not in 뺀종류 and 세부[k] > 싫.get(k, 0)), key=lambda k: -세부[k])  # 고른 놀거리 종류
        if any(세부[k] > 세부[kinds[0]] for k in 세부 if k not in 뺀업종 and self.cfg["업종"].get(k, [""])[0] == "놀거리") if kinds else False: kinds = []  # 노래방 등을 더 골랐으면 그대로
        rank = lambda: self.rank(성향, 예산, 시간대, 붙임, 막음 | 뺀업종, acts, w)
        if not acts and not 놀거리: return {**out, "추천": [], "안내": "제외한 것이 많아 코스를 만들 수 없습니다. 제외를 줄여 주세요."}
        r, acts = rank(); 탐색 = ""
        if mine and r.empty and (기본 := [a for a in base if a not in 뺀활동]) and acts != 기본: acts = 기본; r, acts = rank()  # 고른 활동이 예산에 안 맞으면 유형의 기본 코스로
        if 시간대 == "낮" and mine: 횟수 = {**횟수, "술": 0}  # 낮 코스에는 술이 없어 이유로도 말하지 않음
        while len(res) < n:
            if 개인선택 is not None and not 놀거리 and not 탐색 and n >= 3 and len(res) == n - 1:  # 마지막 한 곳: 식사가 아닌 활동 하나를 코스에 없던 활동으로 바꿈. 이미 고른 적 있는 활동을 먼저, 없으면 번갈아
                다른 = [a for a in ORDER if a not in acts and a not in 뺀활동 and not 싫.get(a) and not (a == "술" and 시간대 == "낮")]  # 제외하거나 싫다고 한 활동은 다시 권하지 않음
                바꿀 = [a for a in acts if a != "식사"]; 전 = acts, r; 탐색 = " "
                if 다른 and 바꿀:
                    m = sum(횟수.values()) % len(다른); 탐색 = max(다른[m:] + 다른[:m], key=횟수.get); 뺌 = min(바꿀, key=lambda a: w[a])
                    acts = sorted([a for a in acts if a != 뺌] + [탐색], key=ORDER.index); r, acts = rank()
                    if not any(x.code in self.mid.index and x.code not in done and cnt.get(self.dong.gu[x.code], 0) < 구당최대 for x in r.itertuples()): 탐색 = " "; acts, r = 전
            # 가게 자료와 코드가 이어지는 동(3곳은 행정동 코드가 바뀌어 빠짐)에서, 아직 안 쓴 동(같은 구는 구당최대까지, 같은 놀거리 장소는 한 번) 가운데 1위를 고르고, 업종이 SAME번 나오면 그 업종을 막고 다시 순위를 매김
            ok = [x for x in r.itertuples() if x.code in self.mid.index and x.code not in done and cnt.get(self.dong.gu[x.code], 0) < 구당최대 and not (놀거리 and pick[x.code].이름 in done)]
            def spot(x, 종류):
                """놀거리 업종 대신 붙일 장소. 예산이 되고, 개인화에서는 이미 보여 준 장소가 아닌 것"""
                a = near.get(x.code); k = acts.index("놀거리")
                if a is None: return None
                m = a[a.종류 == 종류]
                if mine: m = m[~m.이름.isin(done)]
                return m.iloc[0] if len(m) and sum(x.비용) - x.비용[k] + cost(m.iloc[0]) <= 예산 else None
            swap = "놀거리" in acts and not 놀거리
            x = next((x for x in ok if x.점수 >= NEAR * ok[0].점수 and spot(x, kinds[0]) is not None), None) if swap and kinds else None  # 고른 종류의 장소가 있는 동을 먼저
            x = x if x is not None else ok[0] if ok else None
            if x is None:
                if not 막음: break
                막음 = set(); used = {}; r, acts = rank(); continue  # 후보가 모자라면 막은 업종을 다시 풂
            d = self.dong.loc[x.code]; cnt[d.gu] = cnt.get(d.gu, 0) + 1; done.add(x.code)
            if 놀거리: done.add(pick[x.code].이름)
            stop, extra = list(zip(acts, x.업종, x.비용)), pick.get(x.code)
            lo, hi, around = x.최소, x.최대, near.get(x.code)
            if swap:
                m = next((m for m in (spot(x, k) for k in kinds + ["영화"] * (시간대 == "낮" and "영화" not in kinds and not 싫.get("영화"))) if m is not None), None)
                if m is not None:
                    k = acts.index("놀거리"); extra = m; done.add(m.이름) if mine else None
                    old = next(o for o in self.by[x.code]["놀거리"] if o[0] == x.업종[k])
                    stop.pop(k); lo, hi = lo - old[4], hi - old[5]
            shops = self.places(x.code, [b for _, b, _ in stop], 곁=extra)
            course = [{"활동": a, "업종": b, "두사람_예상비용": int(round(c, -2))} for a, b, c in stop]
            total, note = sum(c for _, _, c in stop), ""
            if extra is not None:
                known = not np.isnan(extra.비용1인); total += cost(extra); lo += cost(extra); hi += cost(extra)
                course.append({"활동": "놀거리", "업종": extra.종류, "두사람_예상비용": int(round(cost(extra), -2)) if known else None, "장소": self.card(extra)})
                note = "" if known else f"{extra.종류} 요금은 자료에 없어 합계에서 뺐습니다. 확인이 필요합니다."
            res.append({"동": d.dong, "구": d.gu, "상권유형": d["상권유형"], "점수": round(x.점수, 3), "코스": course,
                "합계": int(round(total, -2)), "오차범위": [int(round(lo, -2)), int(round(hi, -2))], "합계_안내": note, "추천이유": self.why(성향, 시간대, course, base, 횟수, 세부, w, 탐색.strip(), 놀거리, 뺀활동, list(제외 or []), 싫), "가게후보": shops,
                "근처놀거리": [] if around is None else [{"종류": p.종류, **self.card(p)} for p in around.drop_duplicates("종류").itertuples()]})
            for c in course:
                if c["활동"] in ("식사", "쇼핑", "놀거리") and "장소" not in c: used[c["업종"]] = used.get(c["업종"], 0) + 1
            if (new := {b for b, k in used.items() if k >= SAME}) - 막음: 막음 = new; r, acts = rank()
        msg = "" if res else "이 예산으로 만들 수 있는 코스가 없습니다. 예산을 올려 주세요." if not 놀거리 or pick else f"이 날짜와 예산에 맞는 {놀거리} 장소를 찾지 못했습니다."
        if not res and 제외 and not (놀거리 and not pick): msg = "제외한 것과 예산에 맞는 코스가 없습니다. 예산을 올리거나 제외를 줄여 주세요."
        if 0 < len(res) < n: msg = "이 조건으로 갈 수 있는 동네가 적습니다. 예산을 올리면 더 많이 추천할 수 있습니다."
        return {**out, "추천": res, "안내": msg}

    def why(self, 성향, 시간대, course, base, 횟수, 세부, w, 탐색, 놀거리, 뺀활동, 제외, 싫):
        """코스가 이렇게 나온 까닭. 실제로 계산에 쓴 것만 말합니다."""
        상대, 나, 값 = 성향 if isinstance(성향, tuple) else (성향, None, ()); 둘 = self.pair(성향, 시간대)[2] if 나 else None
        출발 = "두 사람의" if 나 else f"{상대}의"
        name = {c["활동"]: c["업종"] if c["활동"] == "놀거리" else c["활동"] for c in course}
        new = [a for a in name if a not in base]
        a = max(new or [a for a in name if 횟수.get(a)] or [""], key=lambda a: 횟수.get(a, 0))
        b = max([c["업종"] for c in course if 세부.get(c["업종"])] or [""], key=lambda b: 세부.get(b, 0))
        대신 = [x for x in base if x not in name and (x in 뺀활동 or 싫.get(x))]
        if 놀거리: s, 대신 = f"{eul(놀거리)} 골라서 넣었어요.", []
        elif 탐색: s, 대신 = f"{'아직 고르지 않은' if not 횟수[탐색] else '평소와 다른'} {eul(name[탐색])} 넣어 봤어요. 취향을 더 알아보려는 제안이에요.", []
        elif new and 횟수.get(a): s, 대신 = f"{eul(a)} {횟수[a]}번 골라서 {eul(name[a])} 넣었어요.", []
        elif new and 대신: s = f"{대신[0]} 대신 {eul(name[a])} 넣었어요."
        elif b: s, 대신 = f"{eul(b)} {세부[b]}번 고른 것을 반영했어요.", []
        elif a and w[a] > self.acts(성향, 시간대)[1][a]: s, 대신 = f"{eul(a)} {횟수[a]}번 골라서 {a} 비중을 높였어요.", []
        elif sum(횟수.values()): s, 대신 = f"{출발} 소비 경향에 지금까지 고른 것을 더해 골랐어요.", []
        elif 둘 and all(x in name for x in 둘): s, 대신 = f"상대 취향의 {gwa(name[둘[0]])} 내 취향의 {eul(name[둘[1]])} 한 코스에 넣었어요.", []
        elif 나: s, 대신 = "두 사람의 소비 경향에서 출발한 추천이에요.", []
        elif 값: s, 대신 = "상대 인물의 설정을 반영한 추천이에요.", []
        else: s, 대신 = f"{SHOW.get(성향, 성향)}의 소비 경향에서 출발한 추천이에요.", []
        뺌 = [k for k in 제외 if k not in 대신[:1]]; 줄임 = [k for k, v in 싫.items() if v and k not in 제외 and self.act_of(k, "") not in 뺀활동 and k not in 대신[:1]]
        if 뺌: s += f" {', '.join(뺌[:-1] + [eun(뺌[-1])])} 빼고 골랐어요."
        if 줄임: s += f" {', '.join(줄임[:-1] + [eun(줄임[-1])])} 덜 나오게 했어요."
        return s

    def home(self, 예산, 시간대="저녁", n=5, 구당최대=2, 제외=None, 음식=None, 뺄동=()):
        """집 코스: 장보기 → 집에서 같이 요리 → 디저트(장 볼 때 빵집에서 사 옴). 장보기는 이태우 담당의 집형 자료(금액의 62%가 마트·편의점·식료품)에 맞춘 것입니다.
        비용은 가게마다 한 번씩 결제한다고 보고(가정), 요리는 매출 자료가 없어 0원으로 둡니다."""
        뺀 = self.banned(제외)[1]; 후보 = []
        for code, g in self.장.items():
            빵 = next((b for b in self.by.get(code, {}).get("카페", []) if b[0] == "제과점"), None) if "제과점" not in 뺀 else None
            if "슈퍼마켓" not in g.index or code not in self.mid.index or code not in self.dong.index or (빵 is None and "제과점" not in 뺀): continue
            for b in FOOD[음식][1] if 음식 else GROCERY:
                if b not in g.index: continue
                stop = [(k, g.at[k, 시간대], g.at[k, "P"], g.at[k, "lo"], g.at[k, "hi"]) for k in (b, "슈퍼마켓")] + ([("제과점", 빵[1][시간대], *빵[3:])] if 빵 else [])
                if sum(x[2] for x in stop) <= 예산: 후보.append((np.mean([x[1] for x in stop]), code, stop))
        res, cnt, used, done = [], {}, {}, set(뺄동)
        for 점수, code, stop in sorted(후보, key=lambda x: -x[0]):
            d = self.dong.loc[code]
            if len(res) == n: break
            if code in done or cnt.get(d.gu, 0) >= 구당최대 or (not 음식 and used.get(stop[0][0], 0) >= -(-n // 2)): continue  # 한 가지 장보기가 절반을 넘지 않게
            가게 = self.places(code, [x[0] for x in stop], shops=self.장가게)
            done.add(code); cnt[d.gu] = cnt.get(d.gu, 0) + 1; used[stop[0][0]] = used.get(stop[0][0], 0) + 1
            course = [{"활동": "카페" if b == "제과점" else "장보기", "업종": b, "두사람_예상비용": int(round(c, -2))} for b, _, c, _, _ in stop]; course.insert(2, {"활동": "요리", "업종": f"집에서 같이 {음식} 만들기" if 음식 else "집에서 같이 요리", "두사람_예상비용": 0})  # 장보기 두 곳 뒤에 요리
            res.append({"동": d.dong, "구": d.gu, "상권유형": d["상권유형"], "점수": round(float(점수), 3), "코스": course, "합계": int(round(sum(x[2] for x in stop), -2)),
                "오차범위": [int(round(sum(x[k] for x in stop), -2)) for k in (3, 4)], "합계_안내": "요리는 집에서 하는 것으로 보고 장보기 비용만 더했습니다.",
                "추천이유": "함께 장을 보고 집에서 요리한 뒤 디저트를 먹는 코스예요.", "가게후보": 가게, "근처놀거리": []})
        return res

    def choices(self, 예산, 시간대="저녁", 횟수=3, 날짜=None, 제외=None, 상대음식=None, 내음식=None, 본동네=None):
        """궁합 점수를 위한 고르기: 차례마다 맛집·분위기·집 코스를 하나씩, 되도록 비슷한 가격으로 묶습니다.
        상대음식, 내음식(FOOD의 이름): 첫 차례는 상대, 둘째 차례는 내가 좋아하는 음식을 세 코스에 똑같이 넣고 셋째는 자유롭게 둡니다(넷째부터 되풀이).
        한 차례의 세 코스가 같은 음식이라, 음식 때문에 한 유형만 고르게 되지 않습니다.
        본동네: ["마포구 서교동"]처럼 앞선 데이트에서 이미 보여 준 동네. 다시 나오지 않게 뺍니다. 결과의 본동네(지금까지 모두)를 다음 데이트에 그대로 넘기면 됩니다."""
        if not self.장: raise ValueError("장보기 자료가 없습니다. 12_grocery.py를 먼저 실행하세요")
        if isinstance(횟수, bool) or not isinstance(횟수, int) or not 1 <= 횟수 <= 5: raise ValueError("횟수는 1부터 5까지의 정수입니다")
        for k, v in (("상대음식", 상대음식), ("내음식", 내음식)):
            if v is not None and v not in list(FOOD): raise ValueError(f"{k}은 {list(FOOD)} 가운데 하나입니다: {v}")
        이름 = {f"{g} {d}": c for c, g, d in zip(self.dong.index, self.dong.gu, self.dong.dong)}
        if 본동네 is not None and not (isinstance(본동네, (list, tuple)) and all(isinstance(x, str) and x in 이름 for x in 본동네)): raise ValueError('본동네는 앞 결과의 본동네를 그대로 넣어 주세요. 예: ["마포구 서교동"]')
        본 = list(dict.fromkeys(본동네 or [])); 뺄동 = {이름[x] for x in 본}
        n = 횟수 + 5; 뺀 = self.banned(제외)[1]; 활동 = lambda r: {c["활동"] for c in r["코스"]}; 식당 = [b for b, v in self.cfg["업종"].items() if v[0] == "식사"]
        def 묶음(음식):
            """음식 하나를 세 코스에 똑같이 넣은 묶음을 좋은 순서로"""
            빼기 = list(제외 or []) + [b for b in 식당 if 음식 and b != FOOD[음식][0]]
            A = [self.recommend(t, 예산, 시간대, n=n, 날짜=날짜, 제외=빼기 or None, 뺄동=뺄동)["추천"] for t in ("외식형", "꾸미기형")] + [self.home(예산, 시간대, n * 2, 제외=제외, 음식=음식, 뺄동=뺄동)]; 후보 = []
            for i, j, k in product(*(range(len(a)) for a in A)):
                x = A[0][i], A[1][j], A[2][k]
                if len({(r["구"], r["동"]) for r in x}) < 3 or 활동(x[0]) == 활동(x[1]): continue  # 세 곳이 모두 다르고 맛집과 분위기의 활동도 달라야 함
                돈 = [r["합계"] for r in x]; 후보.append((max(돈) / max(min(돈), 1) - 1 + .03 * (i + j + k / 2), i, j, k))
            return [dict(zip(CARD, (A[0][i], A[1][j], A[2][k]))) for _, i, j, k in sorted(후보)]
        동네 = lambda x: {(r["구"], r["동"]) for r in x.values()}
        out, 쓴, 있는, 못넣음 = [], set(), {}, []
        for m in range(횟수):
            누구, 음식 = (("상대", 상대음식), ("나", 내음식), (None, None))[m % 3]
            for f in [음식, None] if 음식 and FOOD[음식][0] not in 뺀 else [None]:  # 제외한 음식이거나 예산에 안 맞으면 자유롭게
                if f not in 있는: 있는[f] = 묶음(f)
                x = next((x for x in 있는[f] if not 동네(x) & 쓴), None)
                if x: break
            if 음식 and f is None: 못넣음.append(음식)
            if x is None: break
            쓴 |= 동네(x); 순서 = list(CARD)[m % 3:] + list(CARD)[:m % 3]  # 같은 유형이 늘 맨 앞에 오지 않게 돌림
            이유 = f"{'상대가' if 누구 == '상대' else '내가'} 좋아하는 {f}을 넣었어요." if f else None
            out.append({"차례": m + 1, "음식": f, "누구": 누구 if f else None, "코스": [{"유형": t, "이름": CARD[t], **x[t], **({"추천이유": 이유} if 이유 else {})} for t in 순서]})
        msg = "" if len(out) == 횟수 else "이 예산과 조건으로는 세 코스를 모두 만들 수 없습니다. 예산을 올리거나 제외를 줄여 주세요." + (" 이미 본 동네가 많아 그럴 수도 있습니다." if 본 else "") if not out else "이 조건으로는 고를 수 있는 차례가 적습니다."
        if out and 못넣음: msg = (msg + f" 제외했거나 예산에 맞지 않아 넣지 못한 음식: {', '.join(dict.fromkeys(못넣음))}").strip()
        return {"예산": 예산, "시간대": 시간대, "제외": list(제외) if 제외 else None, "상대음식": 상대음식, "내음식": 내음식, "고르기": out, "본동네": 본 + [f"{x['구']} {x['동']}" for c in out for x in c["코스"]], "안내": msg}

    @staticmethod
    def card(p):
        return {"이름": p.이름, "주소": p.주소, "위도": float(p.lat), "경도": float(p.lon), "동_가운데에서_m": int(round(p.거리, -1)),
                "1인비용": None if np.isnan(p.비용1인) else int(p.비용1인), "비용설명": p.비용설명, "안내": p.안내, "출처": p.출처}

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = sys.argv[1:] + ["외식형", "100000", "저녁"][len(sys.argv) - 1:]
    print(json.dumps(Recommender().recommend(a[0], int(a[1]), a[2]), ensure_ascii=False, indent=1))
