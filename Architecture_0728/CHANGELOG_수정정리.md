# 상담 플로우 수정 정리 (요청사항 기준)

> 기간: 어제~오늘 / 대상 파일: 대부분 `app/flow_engine.py`, 상품 순위 판정만 `app/eligibility.py`

아래는 **사용자가 요청한 수정사항**을 순서대로 정리하고, 각 항목이 반영된 파일·구현 요소를 함께 표기한 것입니다.

---

## 0. 서버가 안 뜨던 문법 오류
- **요청:** 테스트 브라우저를 띄우려는데 `SyntaxError`로 서버가 안 뜬다.
- **내용:** `QA_INTENT_SECTIONS` 끝줄에 잘못 들어간 `1` 제거.
- **파일:** `app/flow_engine.py`

## 1. 상품을 "가능성 높은 순"으로 순위 표시
- **요청:** 확인된 조건 기준으로 상품 가능 여부를, 가능성이 높은 상품 순으로 순위를 매겨서 보여줘.
- **내용:** 판정 상태(가능 후보 > 추가확인 필요 > 부적합) → 미확인 조건 수 → 한도 크기 순으로 정렬. 각 줄에 순위 부여.
- **파일:** `app/eligibility.py` (`rank_products`, `_rank_sort_key`), `app/flow_engine.py` (`_integrated_product_selection_message`)

## 2. 순위에 이모지(메달)
- **요청:** 순위를 더 잘 보이게 이모지를 넣어줘.
- **내용:** 1~3위 🥇🥈🥉 배지 + 판정 상태 이모지(✅/🔎/❌).
- **파일:** `app/flow_engine.py` (`_integrated_product_selection_message`)

## 3. 중간에 섞여 나오던 지시문 제거
- **요청:** "확인된 시세 정보를 기준으로 상담을 이어간다" 같은 내부 지시문이 왜 나오냐, 지워줘.
- **내용:** 테스트용 시세/공시가격 결과 텍스트 끝의 지시문 2줄 삭제.
- **파일:** `app/flow_engine.py` (`TEST_API_RESULTS`)

## 4. 이미 말한 주택유형을 다시 묻는 문제
- **요청:** 앞에서 "강서구 아파트"라고 했는데 아파트/연립/기타를 또 물어본다.
- **내용:** 자유발화에 "아파트/연립/다세대/빌라"가 있으면 LLM과 무관하게 `housing_type` 확정(규칙 기반). 두 유형 동시 언급 시엔 추정 안 함.
- **파일:** `app/flow_engine.py` (`_augment_housing_type`, `_validated_nlu_slots`)

## 5. 요청도 안 했는데 자동 시세조회
- **요청:** 시세조회를 요청하지도 않았는데 (게다가 물건 정보도 없이) 시세조회를 해버린다.
- **내용:** 주택유형 선택 시 딸려오던 자동 `property_api` 제거. 시세조회는 명시 요청 + 물건 정보(지역/주소)가 있을 때만 실행.
- **파일:** `app/flow_engine.py` (주택유형 옵션 매핑, `_price_lookup_slots`)

## 6. 시세조회 순서: 입력 먼저 → 시세 나중
- **요청:** 시세조회 요청했는데 물건 정보를 입력하라며 동시에 (엉뚱한) 시세 결과가 뜬다.
- **내용:** 입력받는 api 스텝(HOUSING01_API)에서는 결과를 미루고, 물건 정보 입력 후 다음 `api_result` 스텝에서 시세 결과 노출. 선택지 없는 api 스텝도 입력으로 진행되도록 보완.
- **파일:** `app/flow_engine.py` (`_defers_api_result`, `_emit_current_step`, `_resolve_next_step`)

## 7. 물건 주소 숫자를 옵션 번호로 오인
- **요청:** 동/호수 같은 숫자를 넣으면 옵션 번호로 오인해서 진행이 막힌다.
- **내용:** api 입력 스텝 전용 핸들러로 NLU 옵션 해석을 건너뛰고 입력 원문을 `property_query`에 저장, 무조건 다음 스텝으로 진행.
- **파일:** `app/flow_engine.py` (`_is_api_input_step`, `_reply_api_input_step`)

## 8. 상품코드 오타 확인 (SIG → SGI)
- **요청:** SGI를 SIG로 오타 냈을 때 "SGI 말씀하신 거죠?"라고 한 번 확인하고 넘어가야 한다.
- **내용:** 오타/유사어 감지 시 확인 질문(네/아니오) 후 진행. difflib 유사도 기반.
- **파일:** `app/flow_engine.py` (`_typo_product_in_message`, `_emit_product_typo_confirmation`, `_handle_product_typo_confirmation`)

## 9. 상품 설명 요청이 "대출금리"로 새는 문제
- **요청:** 상품 설명을 요청했는데 대출금리 질문으로 인식된다. 왜 그래.
- **내용:** 카테고리 분류기에 "상품 설명/개요" 칸이 없어 대출금리 QA로 매칭되던 것을 수정. 설명/비교 요청은 상품 개요로 응답.
- **파일:** `app/flow_engine.py` (`_looks_like_product_overview_request`, `_product_overview_answer`)

## 10. 특정 상품만 물으면 그 상품만 설명
- **요청:** SGI만 물었으면 세 상품 다 말고 요청한 상품만 설명해야지.
- **내용:** 언급된 상품 수를 판별해서 단일 상품이면 그 카드만, 비교/미지정이면 전체 비교.
- **파일:** `app/flow_engine.py` (`_products_mentioned`, `_product_overview_text`)

## 11. 이모지 과다 → 중요한 부분만
- **요청:** 이모지가 너무 많다, 중요한 부분에만 넣어라.
- **내용:** 상품 카드에서 💰📅✅🟦🟩🟨 제거, 제목 📊 + 제한/경고 ⚠️만 유지.
- **파일:** `app/flow_engine.py` (`_PRODUCT_CARDS`, `_product_overview_text`)

## 12. 시작 시에도 오타 확인 + 감지 범위 확대
- **요청:** 첫 메시지에서도 오타 검증을 해야 한다. SIG뿐 아니라 HG, 허그(음차)처럼 유추 가능한 오타도 확인해라.
- **내용:** `start()`에 오타 확인(개요보다 우선) 추가. 영문 코드 유사어 2글자(HG 등)까지 감지, 한글 음차(허그/에스지아이/에이치에프) 부분일치 처리.
- **파일:** `app/flow_engine.py` (`start`, `_typo_product_in_message`, `_PRODUCT_PHONETIC`)

## 13. "몰라요" 대응 (설명 + 안전 진행)
- **요청:** 사용자가 "몰라요"라고 하면 어떻게 대응해야 하나. → 용어 설명 후 재질문, 그래도 모르면 안전하게 진행.
- **내용:** 1차 "몰라요" → 현재 질문의 용어 설명 + 재질문. 2차 "몰라요" → 첫 선택지로 보수적 가정하고 경고와 함께 진행.
- **파일:** `app/flow_engine.py` (`_handle_dont_know`, `_DONT_KNOW_GLOSSARY`, `_glossary_for_step`, `_advance_with_default`)

## 14. 종료 직전 임시보관 항목 재확인 안내
- **요청:** "몰라요"로 임시 진행한 항목은 상담 종료 전에 다시 확인하라고 사용자에게 알려줘야 한다.
- **내용:** 임시 진행 항목을 `slots["__assumed_items__"]`에 기록(상품 라우팅에도 유지), 터미널 스텝 직전에 재확인 안내 노출.
- **파일:** `app/flow_engine.py` (`_assumed_topic`, `_assumed_items_reminder`, `_emit_current_step`, `_emit_integrated_ineligible`)

## 15. 조건 나열 첫 메시지 → 조건 확인 후 남은 질문만
- **요청:** "무주택·계약·5%지급·개인사업자…" 조건을 다 적었는데, 조건 한 번 확인하고 나머지 공통질문만 확인하는 절차가 사라졌다.
- **내용:** 원인은 LLM 과소 추출. 주택유형처럼 공통 조건도 규칙 기반으로 추출(무주택/계약+5%/재직·소득). 미완료·부정 표현("아직/예정/안 했") 가드 포함.
- **파일:** `app/flow_engine.py` (`_augment_common_slots`, `_validated_nlu_slots`)

## 16. 개인사업자면 스크래핑 가능 여부도 질문
- **요청:** 개인사업자면 소득금액증명원 스크래핑 가능 여부도 물어봐야지.
- **내용:** `employment_type=business_owner`이고 스크래핑 미확인이면 재직·소득 스텝을 건너뛰지 않고, 스크래핑 확인용 문구로 안내.
- **파일:** `app/flow_engine.py` (`_next_integrated_step`, `_build_integrated_virtual_payload`)

## 17. SGI가 '맘대로' 시세조회 결과를 띄우는 문제
- **요청:** 시세조회 순서 고쳤는데 왜 또 맘대로 시세조회 결과를 확인했대?
- **원인:** SGI `HOUSING01`(주택유형=시세조회 게이트)이 자유발화에서 추출한 `housing_type` 때문에 자동 스킵되어 결과 스텝으로 점프.
- **내용:** (초기) api_result 스텝으로의 자동 스킵 방지 → 이후 18번에서 '물건정보 입력 게이트'로 대체.
- **파일:** `app/flow_engine.py` (`_advance_known_steps`)

## 18. SGI/HF도 물건정보 입력 후 시세조회 (HUG만 아니라)
- **요청:** 아파트 선택하면 물건정보를 먼저 입력한 후에 시세조회가 들어가야지. HUG만 고친 거야? HF는?
- **내용:** SGI(아파트→KB시세조회 / 연립→공시가격), HF(조회 페이지→KB시세조회)처럼 옵션이 시세조회를 트리거하는 경우, 결과로 직행하지 않고 **"전세물건 정보를 입력해주세요" 게이트**를 먼저 노출 → 입력 후 시세 결과. 합성 스텝 `HOUSING_PRICE_INPUT`로 통일해 옵션 선택/자동 스킵 모두 동일 처리. (HUG는 기존 입력 스텝 방식 유지)
- **파일:** `app/flow_engine.py` (`_should_gate_price_input`, `_set_price_input_gate`, `_emit_price_input_gate`, `_handle_price_input`, `_emit_current_step`)

## 19. 공통 플로우에서 채운 슬롯이 상품별 플로우에서 인식 안 됨 (큰 문제)
- **요청:** 앞에서 개인사업자·아파트라고 했는데 상품 플로우에서 또 물어봄. 뱅뱅 돌지 마. 공통 질문 슬롯을 상품 플로우가 인식 못하는 거 아냐?
- **원인:** (a) "네/아니오"로 뭉뚱그린 조건 질문은 슬롯 매핑 불가, (b) `employment_period` 등 서술형 슬롯 값이 옵션 라벨과 안 맞아 매칭 실패, (c) 스크래핑·공동임차인·규제지역이 애초에 추출 안 됨.
- **내용:**
  - `_inferred_option` — 재직/소득 같은 뭉뚱그린 질문을 슬롯(employment_type+스크래핑)으로 추론해 자동 응답.
  - `_known_slot_option` — `employment_period` 등 서술형 슬롯은 매칭에서 제외(`_MATCH_IGNORE_SLOTS`), 옵션 apiCall 포함.
  - `_augment_common_slots` — 스크래핑 가능 여부·공동임차인·규제지역 추출 추가.
  - 잘못된 api_result 자동스킵 가드 제거, 주택유형 자동스킵 시 물건정보 게이트로.
- **효과:** SGI/HUG/HF 어디로 가든 이미 답한 조건은 스킵, 상품 전용 미수집 조건만 새로 물음.
- **파일:** `app/flow_engine.py` (`_advance_known_steps`, `_known_slot_option`, `_inferred_option`, `_augment_common_slots`)

## 20. 조건을 말했는데도 상품 선택 메뉴(INTEGRATED)로 반환되는 문제
- **요청:** 첫 질문에서 메뉴로 반환되는 것과 조건 확인 플로우로 들어가는 기준이 뭐야? 조건을 말했는데도 메뉴로 감.
- **원인:** 조건 확인 플로우 진입이 **추천 요청 문구**("맞을까요/추천")가 있을 때만 트리거됐음.
- **내용:** `_describes_conditions` 추가 — 첫 메시지에서 **조건 슬롯을 하나라도 추출**했고 설명/비교 요청이 아니면 메뉴 대신 조건 확인 플로우로 진입.
- **파일:** `app/flow_engine.py` (`start`, `_describes_conditions`)

## 21. Q&A 인터럽트 답변이 정답(Q&A_jeonsae_loan.json)과 다르게 나오는 문제 (근본 원인)
- **요청:** SGI 상담 중 "지금 다른 전세대출을 이용 중인데 추가로 받을 수 있나요?"에 `Q&A_jeonsae_loan.json`의 답변대로 대답하지 않는다. 이 질문만이 아니라 다른 질문도 같은 증상 아니냐, 근본 원인을 해결해달라.
- **원인:** Q&A 인터럽트 답변 생성부(`_qa_answer_from_sources`)가 매칭된 문항의 **큐레이션된 정답(`match["answer"]`, 310개)을 전혀 쓰지 않고**, product `combined.json`의 플로우 문구를 `_qa_snippets_for_product`로 다시 퍼지 검색해 답변을 재구성했음. 그래서 매칭(ADD_130 등)이 정확해도 무주택 주택수·투기과열지구 3억 초과 같은 엉뚱한 문구가 섞여 나옴. 매칭되는 **모든 Q&A에서 재현되는 구조적 결함**.
- **내용:** 스니펫이 있으면(=Q&A 트리거 조건 유지) `match.get("answer")`가 있을 때 `_qa_curated_payload`로 **큐레이션 정답을 답변 본문으로 렌더링**. `answerSource="Q&A_jeonsae_loan curated answer"`, `answerStatus`도 노출, 트레이스에 `QA_CURATED_ANSWER` 단계 추가. 스니펫은 트레이스·근거표시용으로만 유지. `QAdataSet.json`처럼 `answer` 필드가 없는 문항은 기존 스니펫 경로로 폴백.
- **효과:** 단일·복합(`_qa_answer_for_compound_message`)·terminal 경로 전부 이 함수로 수렴하므로 전역 반영. 검증: SGI PRODUCT01/CUSTOMER01_01(ADD_040/ADD_130), HUG 갱신 한도(QA_008), SGI 재신청(QA_072) 모두 정답 일치. 시나리오 테스트(`stepId` 검증)는 영향 없음.
- **파일:** `app/flow_engine.py` (`_qa_answer_from_sources`, `_qa_curated_payload`)

## 22. SGI "계산이 필요합니다" 선택 시 API 호출 씬이 안 뜨는 문제
- **요청:** SGI 상담 중 금융비용부담률 질문(`CUSTOMER04_01`)에서 **3번 "계산이 필요합니다."**를 고르면 API(신한은행 간편 계산기)를 호출하는 씬이 나와야 한다. 실제 연동은 안 되니 시세조회처럼 **연결된 것처럼 임시 결과**가 나와야 함.
- **원인:** 옵션3의 `apiCall`(`신한은행 간편 계산기`)은 `pendingApiCall`로 잡혀 `_apply_api_result`까지 호출되지만, 이 이름이 `TEST_API_RESULTS`에 없어 `apiResultSource="original-json:apiCall-without-test-result"` / `hasFixedTestResult=false`로 처리되어 **결과 content 없이 다음 step(주택보유수)으로 그냥 넘어감**. (시세조회 KB/공시가격은 목업이 있어 정상 노출)
- **내용:** `TEST_API_RESULTS`에 `"신한은행 간편 계산기"` 목업 결과 추가 — 금융비용부담률 자동 계산 결과(연간 총소득/대출이자/부담률 약 32.0%, 40% 이내 충족)를 다음 step 앞에 프리펜드. 시세조회와 동일한 방식이라 `API_CALL` 트레이스에 `hasFixedTestResult=true`로 기록됨. next step이 `question`(CUSTOMER05_01)이라 물건정보 입력 게이트(`_should_gate_price_input`)는 트리거되지 않음.
- **파일:** `app/flow_engine.py` (`TEST_API_RESULTS`)

## 23. 상담 도중 다른 상품으로 전환 요청이 무시되는 문제
- **요청:** 어떤 상품을 상담하다가 갑자기 다른 상품으로 상담을 요청하면, 요청이 무시되고 그냥 다음 질문으로 이어져 버린다. 전환할 때 앞서 말한 조건은 저장하고, 전환한 상품에서 동일한 질문이 다시 나오지 않아야 한다.
- **원인:** 상품 전환 감지(`_explicit_product_switch` → `_route_to_product_flow`)가 **터미널(상담 종료 단계)에서만** 호출되고, 상담 진행 중(비터미널) `reply()` 경로에는 없었음. 그래서 진행 중 "HUG로 상담할래" 같은 발화가 현재 step의 답변으로 흘러가거나 무시됨.
- **내용:** 비터미널 `reply()` 경로에 상품 전환 감지를 추가(터미널 `_handle_terminal_reply`와 동일한 방식). 전환 시 `session.slots`는 지우지 않으므로, 새 상품 PRODUCT01 진입 후 기존 `_advance_known_steps`(19번)가 캐리된 슬롯으로 만족되는 조건 질문을 자동 스킵.
- **효과:** SGI 상담 중 계약·보증금(5%) 조건을 답한 뒤 "HUG로 상담할래" → HUG로 전환되며 슬롯 유지, HUG `CUSTOMER01_01`(계약+보증금 5% 질문 = SGI `CUSTOMER03_01`과 동일)이 자동 스킵되어 다시 묻지 않음. 검증 완료.
- **파일:** `app/flow_engine.py` (`reply`)

## 24. "계산이 필요합니다" 선택 후 계산기 결과가 사라지고 엉뚱한 시세조회 입력이 뜨는 문제
- **요청:** 계산이 필요합니다를 골랐는데 왜 전세물건 정보를 입력하라고 하나. apiCall이 이상하게 들어간 것 같다.
- **원인:** 조건 슬롯이 모두 미리 채워진 세션(무주택·아파트·계약 등)에서 옵션3 선택 시, 계산기 apiCall(`신한은행 간편 계산기`)이 `pendingApiCall`로 설정되지만, 곧바로 `_advance_known_steps`가 채워진 조건 스텝들을 자동 스킵하며 `HOUSING01`(아파트→KB시세조회)까지 내달려 **시세조회 게이트(HOUSING_PRICE_INPUT)**를 세우고 조기 리턴함. `_emit_current_step`이 게이트로 바로 빠지면서 **pending 계산기 결과가 적용되지 못하고 유실**, 화면엔 계산 결과 대신 엉뚱한 '전세물건 정보 입력'(KB시세조회)만 노출됨.
- **내용:** `_emit_price_input_gate`에서, 남아 있는 `pendingApiCall`(사용자가 직전에 명시적으로 트리거한 계산기 등)이 있으면 게이트 메시지 앞에 그 결과를 먼저 반영하도록 보완. 결과: 계산 결과가 보존되어 먼저 표시되고 이어서 시세조회 입력 안내가 옴(트레이스에 `API_CALL` + `PRICE_INPUT_GATE` 둘 다 기록). 조건 미충전 경로(계산 결과 → 주택보유수 질문에서 정지)는 영향 없음.
- **파일:** `app/flow_engine.py` (`_emit_price_input_gate`)

## 25. 상담 도중 상품 전환 요청의 오타를 인식 못하는 문제
- **요청:** 다른 상품으로 재상담하려고 "HUF"(HF 오타)라고 했는데 인식을 못하고 그냥 진행돼 버린다.
- **원인:** 23번에서 추가한 중간 상품 전환 감지가 정확 매칭(`_explicit_product_switch` → `infer_product_code`)만 사용해서, "HUF/HG/허그" 같은 오타·유사표기는 걸러지지 않았음. (오타 감지 `_typo_product_in_message`는 첫 메시지 `start()`에서만 쓰였음)
- **내용:** 중간 `reply()` 경로에도 오타 기반 전환 감지(`_typo_product_switch_in_message`)를 추가. 오타로 다른 상품+전환 의도가 감지되면 "혹시 주택금융공사(HF) 상품을 말씀하신 걸까요?" 확인을 먼저 띄우고, "네" 시 기존 `_handle_product_typo_confirmation` → `_route_to_product_flow`로 전환(슬롯 유지 → 동일 조건 질문 자동 스킵). 전환 의도 토큰은 `_explicit_product_switch`와 공용화(`_PRODUCT_SWITCH_TOKENS`, `_has_product_switch_intent`).
- **효과:** SGI 상담 중 "나 HUF 상품으로 다시 진행할래" → HF 확인 → 전환, 계약·보증금 등 답한 조건은 유지되어 HF에서 다시 묻지 않음. 검증 완료.
- **파일:** `app/flow_engine.py` (`reply`, `_typo_product_switch_in_message`, `_explicit_product_switch`)

## 26. 상품 오타 확인에서 "아니요, 다시 선택할게요" 눌러도 상품 선택 메뉴가 안 나오는 문제
- **요청:** 오타 확인("혹시 HF 말씀이신가요?")에서 "아니요, 다시 선택할게요"를 눌렀는데 맘대로 진행된다. 상품을 선택할 수 있는 항목이 나와야 한다.
- **원인 2가지:**
  1. `_handle_product_typo_confirmation`의 거절 분기가 `_repeat_step`(현재 스텝 반복)이라, 상담 중이면 원래 상품(SGI) 스텝을 다시 보여줘 진행처럼 보임.
  2. 더 근본적으로, "아니요, 다시 선택할게요"가 `reply()` 최상단의 정정 핸들러(`_handle_correction_reply`)에 먼저 걸려 "이전 답변을 정정하시는 것으로 이해했습니다"로 빠져 확인 처리까지 도달하지 못함. ("네, 맞아요"는 정정어가 없어 통과됐음)
- **내용:** (a) 거절 시 `_emit_product_reselect_menu`로 상품 선택 메뉴(`INTEGRATED_PRODUCT_SELECT`, HUG/SGI/HF)를 띄우도록 변경(슬롯 유지 → 다른 상품 골라도 답한 조건 재질문 없음). (b) `reply()`에서 상품 확인 대기(`pendingProductConfirm`/`pendingProductStartConfirm`) 처리를 정정 핸들러보다 앞으로 이동해 예/아니오 응답을 먼저 처리.
- **효과:** 거절 → "원하시는 상품을 선택해주세요" + 상품 선택 항목 노출. 확인(네) → 전환은 그대로 정상.
- **파일:** `app/flow_engine.py` (`reply`, `_handle_product_typo_confirmation`, `_emit_product_reselect_menu`)

## 27. 상품 선택 메뉴에서 "3"을 골라도 엉뚱한 상품(HUG)으로 가는 문제
- **요청:** (26번 후속 테스트) 상품 선택 메뉴에서 "3"(주택금융공사/HF)을 눌렀는데 HUG로 라우팅됨.
- **원인:** 통합 상품 선택 처리(`_reply_integrated_virtual_step`)에서 옵션 번호를 `LLM NLU 결과 or 정확 숫자 매칭` 순으로 계산했는데, LLM NLU가 "3"을 optionIndex=1로 오분류하면 그 값이 우선돼 1번(HUG)으로 갔음. (`_validated_integrated_option_index`가 truthy를 반환하면 정확 숫자 매칭(`_integrated_exact_option_index`)이 아예 호출되지 않음)
- **내용:** 순서를 뒤집어 **정확 숫자 매칭을 NLU보다 우선**(`_integrated_exact_option_index(...) or _validated_integrated_option_index(...)`). "3"처럼 명시적 번호는 항상 그 번호로, 상품명 발화 등 비숫자 입력은 기존 NLU/product_hint 경로로 처리. 통합 옵션 선택 2곳 모두 동일 적용.
- **효과:** 재선택 메뉴에서 1→HUG, 2→SGI, 3→HF 정확히 라우팅(슬롯 유지 확인). 브라우저 라이브 확인 완료.
- **파일:** `app/flow_engine.py` (`_reply_integrated_virtual_step` 등 통합 옵션 인덱스 계산 2곳)

## 28. 슬롯 리캡에 계약 상태가 내부 값(not_confirmed_continue)으로 노출되는 문제
- **요청:** 조건 확인 메시지에 계약 상태가 `not_confirmed_continue`로 (내부 값 그대로) 나온다.
- **원인:** 슬롯 리캡(`_build_slot_recap_prefix`)의 값 라벨 매핑(`VALUE_LABELS`)에 `contract_status`가 `contracted`/`not_contracted`만 있고, 실제 사용되는 `not_confirmed_continue`·`will_restart_after_contract`가 없어 매핑 실패 시 raw 값이 그대로 출력됨. `home_ownership`도 매핑 키가 `none/one_house/...`인데 실제 값은 한글(`무주택/1주택/2주택`)이라 라벨 보정이 안 됐음.
- **내용:** `contract_status`에 `not_confirmed_continue`→"미계약(상담 계속)", `will_restart_after_contract`→"미계약(계약 후 진행)" 추가. `home_ownership`에 한글 값(무주택/1주택/2주택→…자) 매핑 추가. (내부 슬롯 값은 로직용으로 그대로 두고 사용자 표시만 한글화)
- **파일:** `app/flow_engine.py` (`_build_slot_recap_prefix`)

## 29. 대화창 출력 정리 — 이모지 절제 + 상품 비교 테이블
- **요청:** AI 답변을 더 깔끔하게. 이모지를 남발하지 말고 정해진 항목에만 적당히, 대출상품 비교처럼 표가 필요한 부분은 테이블로 보기 편하게.
- **내용:**
  - **프론트 렌더러**(`static/app.js` `renderMarkdown`)에 GFM 표 파싱 추가(헤더+`|---|` 구분선 감지 → `<table>`). `styles.css`에 표 스타일(헤더 음영·테두리·행 구분) 추가.
  - **LLM 서식 규칙**(`app/answer_generator.py`): "모든 불릿·문장 앞에 이모지 필수" → "이모지 남발 금지, 정해진 라벨(한도 💰·기간 🗓️·조건 ✅·서류 📄·주의 ⚠️)에만 절제 사용". 임의 이모지(📌🏦 등) 금지. 여러 상품 비교는 표로, 표 셀엔 이모지 금지. (기존 '표 사용 금지' 규칙 해제)
  - **상품 비교/카드**(`app/flow_engine.py`): 텍스트 카드(`_PRODUCT_CARDS`)를 데이터(`_PRODUCT_INFO`)+표 빌더로 교체. 단일 상품=2열 표, 3사 비교=다열 표(행 라벨에만 이모지). 상품 순위 메시지도 메달(🥇🥈🥉) 제거하고 표(순위·상품·판정·사유, 판정 열에 상태 아이콘만)로 정리.
- **효과:** 조건확인 등 일반 답변은 이모지 0개 + 핵심 볼드 유지로 깔끔, 상품 비교/순위는 표로 렌더. 브라우저 확인 완료.
- **파일:** `static/app.js`, `static/styles.css`, `app/answer_generator.py`, `app/flow_engine.py`

## 30. 슬롯 리캡에 규제지역 여부가 내부 값(regulated_area_current: True)으로 노출 (28번 재발)
- **요청:** 또 `regulated_area_current: True`가 그대로 나온다.
- **원인:** 28번과 같은 유형. 리캡(`_build_slot_recap_prefix`)이 `slots` 전체를 순회하며 라벨 없는 키도 `str(v)`로 덤프하는데, `regulated_area_current`가 라벨 맵에 없었음.
- **내용:** (1) `regulated_area_current` 라벨 추가("규제지역 여부", True→현재 규제지역 / False→현재 규제지역 아님). (2) **근본 처리**: 리캡에서 라벨이 정의되지 않은 슬롯은 건너뛰도록 변경 → 앞으로 `property_query`·`__assumed_items__` 등 내부 슬롯이 새로 생겨도 raw 값이 노출되지 않음(whack-a-mole 방지).
- **파일:** `app/flow_engine.py` (`_build_slot_recap_prefix`)

## 31. 처음부터 부적합(규제지역/다주택)인데 터미널로 안 빠지고 계속 질문하는 문제
- **요청:** 초반부터 규제지역 등으로 부적합이면 바로 터미널로 빠져야 하는데, 조건을 미리 말해도 계속 다음 질문(계약/재직 등)으로 이어진다.
- **원인:** `_next_integrated_step`이 순서(계약→재직→공동임차인→주택수→규제지역→…)대로 진행하며, 부적합 판정(2주택, 규제지역)은 **규제지역 스텝 순서에 도달해야만** 걸렸음. 게다가 `1주택+규제지역=True`는 `continue`로 흘려보내 아예 판정 안 됨. 부적합 메시지도 '다주택자 불가'로 하드코딩돼 규제지역 사유에 안 맞았음.
- **내용:**
  - `_integrated_ineligible_by_slots` 추가 — 2주택, 또는 `regulated_area_current=True`(무주택 아님)면 부적합. `_next_integrated_step` 진입 시 **조기 판정**해 남은 질문을 건너뛰고 바로 부적합 터미널로.
  - `regulated_area_current`는 '보유주택이 규제지역'을 뜻하므로 `home_ownership`이 NLU에서 안 잡혀도(무주택만 아니면) 부적합으로 처리.
  - `_emit_integrated_ineligible`을 사유별 문구로: 규제지역 → "대출신청일 현재도 투기/투기과열지구 소재 3억원 초과인 경우 신청 불가"(SGI CUSTOMER07 원본), 그 외 → 기존 주택수 문구.
  - `_emit_integrated_virtual_step`에 INELIGIBLE 가드 추가(모든 호출부에서 안전하게 부적합 터미널로 라우팅).
- **효과:** 규제지역/2주택은 조기에 올바른 사유로 터미널 종료. 무주택·1주택(규제아님)·규제미확인은 정상 진행(회귀 없음). 브라우저 확인 완료.
- **파일:** `app/flow_engine.py` (`_next_integrated_step`, `_integrated_ineligible_by_slots`, `_emit_integrated_ineligible`, `_emit_integrated_virtual_step`)

## 32. 상품 자료에 없는 정보(육아휴직 등) 입력 시 처리 패턴
- **요청:** 육아휴직처럼 상품 정보에 없는 정보를 입력했을 때 전용 패턴이 필요하다. (선택: 확인불가 안내 + 상담원 연결)
- **문제:** 기존엔 (a) NLU가 '육아휴직'을 `employment_type=무직`으로 **오매핑**해 "고용 형태: 무직 확인" 하거나, (b) "정확히 확인하기 어렵습니다. 번호로 선택하세요"만 반복했음.
- **내용:** 자료 범위 밖 정보를 `start()`/`reply()` 진입 초반에 **범주별로** 감지(`_out_of_scope_category`)해, 억지 매핑하지 않고 `_emit_out_of_scope_handoff`로 **범주에 맞는 확정불가 안내 + 영업점/상담원 연결** 터미널 출력(트레이스 policyType `out_of_scope_handoff`, category·matched 기록). 기존 '자료에서 확인 불가'·'비대면 제한→상담원' 패턴과 일관.
  - **범주(`_OUT_OF_SCOPE_CATEGORIES`)**: ① 재직·소득(육아휴직·무급휴직·출산휴가·병가·산재·휴직·정직·대기발령·프리랜서·일용직), ② 신용·채무(신용불량·개인회생·개인파산·파산·채무조정·연체·압류이력), ③ 신청 대상 자격(외국인·재외국민·영주권·법인·미성년). 주택 유형은 원본에 '기타 주택' 선택지가 있어 제외.
  - **부정 가드(`_OUT_OF_SCOPE_NEGATIONS`)**: "연체 없어요", "외국인 아니에요"처럼 키워드 바로 뒤 부정 표현이 오면 핸드오프하지 않음(오탐 방지).
- **효과:** 각 범주 입력 시 범주별 안내로 종료(육아휴직→재직·소득, 개인회생→신용·채무, 외국인→대상 자격). 무직 등 오매핑 제거. 부정/정상 입력은 영향 없음. 키워드/범주 추가만으로 확장 가능. 브라우저 확인 완료.
- **파일:** `app/flow_engine.py` (`_OUT_OF_SCOPE_CATEGORIES`, `_OUT_OF_SCOPE_NEGATIONS`, `_out_of_scope_category`, `_emit_out_of_scope_handoff`, `start`, `reply`)

## 33. 상품 설명에 없는 질문(Q&A)에 대한 공통 안내 메시지
- **요청:** 특정 키워드뿐 아니라, 상품 설명에 없는 부분을 고객이 질문했을 때 어떻게 대응할지 공통 메시지가 필요하다.
- **문제:** 자료 밖 질문은 대부분 `source_not_found` Q&A 항목에 매칭돼 "자료에서 확인할 수 없습니다"로 답했지만, 일관된 상담원 안내가 없고 뒤에 상품 소개 문구만 붙어 마무리가 어색했음.
- **내용:** 공통 상수 `_OUT_OF_SCOPE_QA_NOTICE`("해당 내용은 상품 안내 자료에서 확인되지 않는 부분이라, 정확한 안내는 영업점 또는 상담원을 통해 확인해 주세요.") 추가. `_qa_curated_payload`에서 답변이 자료 밖(확인 불가)으로 판정되면(`_is_no_source_answer`: `answer_status=source_not_found` 또는 본문이 "자료에서 확인할 수 없"으로 시작) 공통 안내를 덧붙임(이미 '상담원' 안내가 있으면 생략). 금리 확인불가 경로(`_qa_no_answer_message`)에도 동일 안내 추가.
- **효과:** 자료 밖 Q&A는 항상 "확인 불가 + 영업점/상담원 확인" 공통 문구로 일관되게 마무리. 정상 답변(자료로 확인 가능)에는 안 붙음. 브라우저 확인 완료(신용점수 질문 등).
- **파일:** `app/flow_engine.py` (`_OUT_OF_SCOPE_QA_NOTICE`, `_is_no_source_answer`, `_qa_curated_payload`, `_qa_no_answer_message`)

---

## 코드 외 항목 (참고)
- **"Failed to fetch" 에러:** 코드 버그가 아니라 서버 재기동 순간 백엔드가 잠깐 내려가 프런트가 연결 실패한 것. 새로고침으로 해결. (프런트에서 한글 안내로 감싸는 개선은 미적용 — 필요 시 추가 가능)

## 파일별 요약
| 파일 | 반영된 항목 |
|------|-------------|
| `app/flow_engine.py` | 0, 1(표시), 2~21 (대부분) |
| `app/eligibility.py` | 1 (상품 순위 판정 로직: `rank_products`) |

## 핵심 흐름 요약 (참고용)
- **첫 메시지 분기:** 상품명 특정 → 상품 전용 플로우 / 설명·비교 → 상품 개요 / 조건 제시 or 추천 요청 → 통합 조건 확인 플로우 / 그 외 → 상품 선택 메뉴
- **조건 슬롯:** 자유발화에서 규칙 기반 추출(`_augment_housing_type`, `_augment_common_slots`) → LLM 누락 보완. 공통에서 채운 슬롯은 각 상품 플로우에서 자동 스킵(`_advance_known_steps` + `_known_slot_option`/`_inferred_option`)에 재사용.
- **시세조회:** 세 상품 모두 '주택유형/조회 선택 → 물건정보 입력 게이트 → 시세 결과(현재는 더미)'. 실제 API 연동 시 `property_query` 슬롯 활용.
