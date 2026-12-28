# 캐릭터 대화

캐릭터 설정, 앞 대화, 내 말을 넣으면 그 캐릭터의 답 하나가 나옵니다. 답은 OpenAI의 GPT-6 Luna가 만듭니다.

## 넣는 것

JSON 파일 하나입니다. 전체 예시는 [example_input.json](example_input.json)에 있습니다.

| 이름 | 내용 |
| --- | --- |
| `character` | 캐릭터 설정. `이름`은 꼭 넣고, 나머지 항목은 자유롭게 더하거나 뺄 수 있습니다. |
| `history` | 앞 대화. 내 말은 `user`, 캐릭터의 말은 `assistant`로 적습니다. 처음이면 `[]`를 넣습니다. |
| `message` | 지금 내가 한 말 |

## 나오는 것

| 이름 | 내용 |
| --- | --- |
| `answer` | 캐릭터의 답 |
| `model` | 답한 모델. `--fake`로 실행하면 `fake`입니다. |

[example_output.json](example_output.json)은 예시 입력으로 GPT-6 Luna를 한 번 불러 받은 답입니다. 실행할 때마다 답이 달라집니다. 예시의 캐릭터와 대화는 모두 새로 지은 것입니다.

## 실행 방법

Python 3.10 이상이 필요합니다. 이 폴더에서 실행합니다.

**키 없이 해 보기.** 설치 없이 바로 됩니다. AI를 부르지 않고 정해진 가짜 답이 나옵니다.

```bash
python3 predict.py --fake
```

**GPT-6 Luna로 답 받기.** OpenAI API 키가 필요하고 사용 요금이 나옵니다.

```bash
pip install -r requirements.txt
export OPENAI_API_KEY="본인의 키"
python3 predict.py
```

Windows PowerShell에서는 `export` 줄 대신 `$env:OPENAI_API_KEY="본인의 키"`를 씁니다.

**내 입력 파일 쓰기.** 경로는 이 폴더를 기준으로 적습니다.

```bash
python3 predict.py --input my_input.json
```

**다른 코드에서 부르기**

```python
from predict import predict

result = predict(character, history, message)
print(result["answer"])
```

## 쓸 때 주의할 점

- 넣은 설정과 대화는 OpenAI로 전송됩니다. 실명이나 연락처 같은 개인정보는 넣지 마세요. OpenAI에 대화를 저장하지 않는 설정(`store=False`)을 켜 두었습니다.
- 키는 환경 변수로만 넣고, 코드나 파일에 적어 올리지 마세요.
- 화면에 붙일 때는 상대가 AI라는 것을 밝혀 주세요.

## 지금 상태

- 캐릭터 한 명과 한 번 말을 주고받는 기본 기능이 동작합니다.
- 대화를 저장하거나 기억하지 않습니다. 이어서 대화하려면 앞 대화를 `history`에 넣어야 합니다.
- 직접 학습한 모델은 들어 있지 않습니다.
- 이 폴더의 코드는 서비스의 화면이나 다른 모델과 아직 연결돼 있지 않습니다.
