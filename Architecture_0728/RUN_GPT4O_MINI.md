# 실행 방법 - GPT-4o mini 기준

이 문서는 기존 개발소스를 외부 공유 환경에서 실행하기 위한 안내입니다.

외부 환경에서는 `gemma4`, `gpt-oss`, `qwen` 엔드포인트가 동작하지 않을 수 있으므로, 실행 및 테스트는 **GPT 패널 / OpenAI API / `gpt-4o-mini`** 기준으로 진행합니다.

## 1. 실행 대상

실행 디렉터리:

```bash
cd 8011
```

주요 구성:

```text
app/              백엔드 서버 및 상담 엔진
static/           브라우저 화면
policy/           슬롯/Q&A/추천 보강 fewshot
DataSet/          원본 프롬프트, Q&A, 상품 JSON
README.md         기존 프로젝트 설명
```

## 2. Python 환경 준비

Python 3.11 이상을 권장합니다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install httpx python-dotenv
```

참고:

- GPT 실행에는 `httpx`가 필요합니다.
- `.env` 파일을 사용할 경우 `python-dotenv`가 있으면 자동 로드됩니다.
- Gemma 실행용 `google-genai`는 외부 공유 실행 기준에서는 설치하지 않아도 됩니다.

## 3. 환경변수 설정

프로젝트 루트에 `.env` 파일을 생성합니다.

```bash
cp .env.example .env
```

GPT 기준으로 최소 설정은 아래와 같습니다.

```env
BACKEND_HOST=0.0.0.0
BACKEND_PORT=8011
MODEL_PROVIDER=openai

OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
OPENAI_BASE_URL=https://api.openai.com/v1

LLM_TIMEOUT_SECONDS=12
ANSWER_LLM_TIMEOUT_SECONDS=12
QA_LLM_TIMEOUT_SECONDS=12
```

`OPENAI_MODEL`은 `gpt-4o-mini` 기준으로 설명합니다. 코드나 `.env.example`의 기본 모델명을 이미 `gpt-4o-mini`로 변경해둔 경우에도, 실제 실행 시 `.env`에 위 값을 명시해두는 것을 권장합니다.

## 4. 서버 실행

```bash
source .venv/bin/activate
python -m app.server
```

정상 실행되면 터미널에 다음과 유사한 메시지가 표시됩니다.

```text
R2 PoC backend listening on http://0.0.0.0:8011
```

브라우저에서 접속:

```text
http://127.0.0.1:8011/
```

서버 포트를 바꾸려면 `.env` 또는 실행 환경변수에서 `BACKEND_PORT`를 변경합니다.

```bash
BACKEND_PORT=8000 python -m app.server
```

## 5. 브라우저 사용 방법

화면은 기존 비교 데모 UI라서 여러 모델 패널이 보일 수 있습니다.

외부 공유 환경에서는 다음 기준으로만 사용합니다.

- 사용 대상: **GPT 패널**
- 사용하지 않는 패널: `Gemma4`, `gpt-oss`, `Qwen`
- GPT 패널은 내부적으로 `modelProvider=openai`로 서버에 요청합니다.
- 실제 모델명은 `.env`의 `OPENAI_MODEL=gpt-4o-mini` 값으로 결정됩니다.

첫 입력 예시:

```text
전세대출 상담해줘
```

이후 화면의 선택지 버튼을 누르거나 자연어로 답변하면 됩니다.

## 6. API로 확인하기

헬스 체크:

```bash
curl http://127.0.0.1:8011/health
```

상품/플로우 로딩 확인:

```bash
curl http://127.0.0.1:8011/products
```

GPT 세션 생성:

```bash
curl -X POST http://127.0.0.1:8011/sessions \
  -H 'Content-Type: application/json' \
  -d '{"message":"전세대출 상담해줘","modelProvider":"openai"}'
```

응답의 `session.sessionId` 값을 복사한 뒤 다음 메시지를 보냅니다.

```bash
curl -X POST http://127.0.0.1:8011/sessions/{sessionId}/messages \
  -H 'Content-Type: application/json' \
  -d '{"message":"1"}'
```

## 7. 간단 동작 확인 시나리오

브라우저의 GPT 패널에서 아래 순서로 입력해 기본 흐름을 확인합니다.

```text
전세대출 상담해줘
다음
1
임대차계약은 했고 보증금 5%도 지급했어요
```

정상이라면 통합 상담 플로우가 시작되고, 계약/보증금 조건을 반영해 다음 상담 단계로 진행됩니다.

## 8. 자주 보는 문제

### `OPENAI_API_KEY` 오류

`.env`에 `OPENAI_API_KEY`가 없거나 잘못된 경우입니다.

```env
OPENAI_API_KEY=sk-...
```

값을 넣은 뒤 서버를 재시작합니다.

### GPT 패널 외 모델이 실패함

정상입니다. 외부 공유 환경에서는 `gemma4`, `gpt-oss`, `qwen` 엔드포인트 접근을 전제로 하지 않습니다. GPT 패널만 사용합니다.

### 응답이 느리거나 timeout이 남

네트워크 또는 API 응답 지연일 수 있습니다. 필요하면 timeout 값을 늘립니다.

```env
LLM_TIMEOUT_SECONDS=30
ANSWER_LLM_TIMEOUT_SECONDS=30
QA_LLM_TIMEOUT_SECONDS=30
```

### 세션 기록을 초기화하고 싶음

서버 실행 중 생성된 상담 세션은 `session_store/`에 저장됩니다. 테스트 기록을 비우려면 서버를 종료한 뒤 해당 폴더의 JSON 파일을 삭제합니다.

## 9. 공유 시 주의사항

- 실제 `.env` 파일은 공유하지 않습니다.
- 공유용에는 `.env.example`만 포함합니다.
- `doc/`, `reports/`, 기존 `session_store/` 테스트 로그는 실행에 필수 항목이 아닙니다.
- 외부 실행 설명은 GPT / `gpt-4o-mini` 기준으로만 안내합니다.

