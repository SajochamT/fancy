# Kanana-Dialogue-LoRA

캐릭터 설정과 앞 대화를 넣으면 메신저 말투로 답 하나를 만드는 모델입니다. 카카오의 `kanana-2-3b-instruct`에 연인 대화를 LoRA로 추가 학습했습니다.

**Powered by Kanana**

- **담당**: 김선주
- **지금 상태**: 학습과 비교를 마쳤습니다. 서비스에는 쓰지 않습니다. 실제 대화는 이 모델 대신 GPT-6 Luna가 합니다.

## 넣는 것과 나오는 것

| | 내용 |
| --- | --- |
| 넣는 것 | `system` 캐릭터 설정, `history` 앞 대화, `message` 지금 내가 한 말 ([example_input.json](example_input.json)) |
| 나오는 것 | `answer` 캐릭터의 답 ([example_output.json](example_output.json)) |

예시의 설정과 대화는 직접 지은 것이고, 답은 이 모델이 실제로 만든 것입니다.

## 실행 방법

애플 칩(M1 이상) 맥에서만 됩니다. 이 폴더에서 실행합니다.

```bash
pip install -r requirements.txt
python3 predict.py
```

처음 한 번은 원본 모델(약 7GB)을 내려받아 8비트(약 3.4GB)로 바꿉니다. 이 폴더에는 추가로 학습한 부분만 있고 원본 모델은 들어 있지 않습니다.

## 학습

| 항목 | 값 |
| --- | --- |
| 원본 | `kakaocorp/kanana-2-3b-instruct`, 8비트 |
| 방법 | LoRA (rank 8, 마지막 16개 층), 학습률 1e-5, 2,000단계 |
| 자료 | 연인 대화로 만든 학습 샘플 20,000개 가운데 4,000개 분량 |
| LoRA 세기 | 학습할 때 20, 답할 때 10 |

## 성능

모델 이름을 가리고 Claude가 통과와 실패로 채점했습니다. 사람이 매긴 점수가 아니며, 수가 적어 참고용입니다.

| 시험 | 학습 전 | 학습 후 |
| --- | ---: | ---: |
| 짧은 대화 (답 64개) | 34개 통과 | **40개 통과** |
| 이어지는 대화 (여덟 번씩 주고받기, 10개) | 2개 통과 | 0개 통과 |

말투는 메신저에 가까워졌지만 긴 대화를 이어 가지 못합니다. 같은 이어지는 대화 시험에서 GPT-6 Luna는 10개 모두 통과해서 서비스에는 Luna를 씁니다.

## 바꾼 것

원본 Kanana 모델의 값은 바꾸지 않았고, 김선주가 LoRA로 추가 학습한 값(`adapters.safetensors`)을 더했습니다.

## 자료 출처와 이용 조건

- **학습 자료**: AI Hub "한국어 SNS" 데이터(https://aihub.or.kr). 이 모델은 한국지능정보사회진흥원의 사업 결과인 AI Hub 데이터를 이용해 만들었습니다. 원본 대화는 이 저장소에 없으며 AI Hub에서 직접 신청해 받아야 합니다.
- **원본 모델**: Kanana Open License Agreement를 따릅니다. 전문은 [LICENSE](LICENSE), 고지는 [NOTICE.txt](NOTICE.txt)에 있습니다. 이 모델을 쓰거나 나눠 줄 때도 같은 조건과 카카오의 책임 있는 AI 지침(Guidelines For Responsible AI)을 지켜야 하며, API로 제공하거나 판매하려면 카카오의 별도 허락이 필요합니다.
- 화면에 붙일 때는 상대가 AI라는 것을 밝혀 주세요.
