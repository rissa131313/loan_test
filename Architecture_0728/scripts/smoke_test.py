from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app.data_loader import load_knowledge_base
from app.eligibility import evaluate_product, evaluate_products
from app.flow_engine import FlowEngine
from app.nlu import NLUService
from app.schemas import ChatSession


def main() -> None:
    kb = load_knowledge_base()
    engine = FlowEngine(kb)

    assert kb.available_product_codes() == ["HF", "HUG", "INTEGRATED", "MORTGAGE", "SGI"]

    assert evaluate_product("SGI", {"home_ownership": "2주택"}).status == "ineligible"
    assert evaluate_product("HUG", {"home_ownership": "무주택", "co_tenant": True}).status == "ineligible"
    assert evaluate_product("HF", {"home_ownership": "무주택", "employment_type": "none"}).status == "ineligible"
    hf_business_needs = evaluate_product(
        "HF",
        {
            "home_ownership": "무주택",
            "contract_status": "contracted",
            "paid_deposit_5_percent": True,
            "employment_type": "business_owner",
            "co_tenant": False,
        },
    )
    assert hf_business_needs.status == "needs_more_info"
    assert "income_certificate_scraping_available" in hf_business_needs.missing_slots
    hf_business_possible = evaluate_product(
        "HF",
        {
            "home_ownership": "무주택",
            "contract_status": "contracted",
            "paid_deposit_5_percent": True,
            "employment_type": "business_owner",
            "income_certificate_scraping_available": True,
            "co_tenant": False,
        },
    )
    assert hf_business_possible.status == "possible"
    sgi_needs = evaluate_product(
        "SGI",
        {"home_ownership": "무주택", "contract_status": "contracted", "paid_deposit_5_percent": True},
    )
    assert sgi_needs.status == "needs_more_info"
    assert "financial_burden_over_40" in sgi_needs.missing_slots
    possible_sgi = evaluate_product(
        "SGI",
        {
            "home_ownership": "무주택",
            "contract_status": "contracted",
            "paid_deposit_5_percent": True,
            "financial_burden_over_40": False,
            "housing_type": "아파트",
        },
    )
    assert possible_sgi.status == "possible"
    assert len(evaluate_products({"home_ownership": "무주택"})) == 3

    # NOTE: INTEGRATED_combined.json은 "상품 추천 요청을 Q&A보다 우선 처리하여 통합 플로우로
    # 직접 라우팅"하는 리팩터링으로 PRODUCT02(구 상품 선택 서브메뉴)가 제거되고, PRODUCT01
    # 하나에 통합상담/HUG/SGI/HF 옵션이 모두 합쳐졌다. 이 파일의 이후 시나리오들은 그 변경된
    # 구조를 반영해 갱신되었다.

    session = ChatSession()
    response = engine.start(session, "전세대출 상담해줘")
    assert response["productCode"] == "INTEGRATED"
    assert response["stepId"] == "PRODUCT01"

    # PRODUCT01에서 "2"는 HUG(주택도시보증) 상담으로 직행한다.
    response = engine.reply(session, "2")
    assert response["productCode"] == "HUG"
    assert response["stepId"] == "PRODUCT01"

    for message, expected_step in [
        ("1", "CUSTOMER01_01"),
        ("1", "CUSTOMER02_01"),
        ("1", "CUSTOMER03_01"),
        ("1", "CUSTOMER04_01"),
        ("1", "CUSTOMER05_01"),
        ("다음", "CUSTOMER06"),
    ]:
        response = engine.reply(session, message)
        assert response["stepId"] == expected_step

    sgi_session = ChatSession()
    response = engine.start(sgi_session, "서울보증보험 전세대출 상담해줘")
    assert response["productCode"] == "SGI"
    assert response["stepId"] == "PRODUCT01"

    # PRODUCT01에서 "3"은 SGI(서울보증보험) 상담으로 직행한다.
    router_session = ChatSession()
    engine.start(router_session, "전세대출 상담해줘")
    response = engine.reply(router_session, "3")
    assert response["productCode"] == "SGI"
    assert response["stepId"] == "PRODUCT01"

    filled_slots_session = ChatSession()
    engine.start(
        filled_slots_session,
        "전세대출 상담해줘",
    )
    filled_slots_session.slots.update(
        {
            "region": "서울",
            "lease_deposit": 500_000_000,
            "housing_type": "아파트",
            "home_ownership": "무주택",
            "contract_status": "contracted",
            "paid_deposit_5_percent": True,
            "employment_type": "business_owner",
        }
    )
    assert filled_slots_session.slots["home_ownership"] == "무주택"
    assert filled_slots_session.slots["housing_type"] == "아파트"
    assert filled_slots_session.slots["employment_type"] == "business_owner"
    assert filled_slots_session.slots["paid_deposit_5_percent"] is True
    # "1"(통합상담) 선택 시 계약/보증금 조건이 이미 충족되어 FS04는 자동 스킵되고
    # 곧바로 재직/소득 확인(EMPLOYMENT_INCOME)으로 진입한다.
    engine.reply(filled_slots_session, "1")
    response = engine.reply(filled_slots_session, "1")
    assert response["stepId"] == "INTEGRATED_CO_TENANT"

    integrated_session = ChatSession()
    engine.start(integrated_session, "전세대출 상담해줘")
    response = engine.reply(integrated_session, "1")
    assert response["productCode"] == "INTEGRATED"
    assert response["stepId"] == "FS04_INTEGRATED_COMMON_CONDITION"
    assert response["metadata"]["answerSource"] == "fewshot:FS04"
    response = engine.reply(integrated_session, "2")
    assert response["stepId"] == "INTEGRATED_EMPLOYMENT_INCOME"
    response = engine.reply(integrated_session, "1")
    assert response["stepId"] == "INTEGRATED_CO_TENANT"
    response = engine.reply(integrated_session, "1")
    assert response["stepId"] == "INTEGRATED_HOME_OWNERSHIP"
    response = engine.reply(integrated_session, "1")
    assert response["stepId"] == "INTEGRATED_HOUSING_TYPE"
    integrated_session.slots["lease_deposit"] = 500_000_000
    response = engine.reply(integrated_session, "1")
    assert response["stepId"] == "INTEGRATED_PRODUCT_SELECT"
    assert "서울보증보험(SGI)은 최대 5억원" in response["message"]
    assert "상품별 현재 판정" in response["message"]
    # 판정 결과는 이제 마크다운 표로 렌더링되므로("| 상품 | 판정 | 사유 |"), 상품명/판정
    # 라벨/사유 문구를 각각 개별 포함 여부로 확인한다("HF: 가능 후보 - ..."식 결합 문자열 아님).
    assert "SGI" in response["message"] and "추가확인 필요" in response["message"]
    assert "HF" in response["message"] and "가능 후보" in response["message"]
    assert "전세보증금 5억원 대비 최대한도 2.22억원이라 한도상 제한" in response["message"]
    assert integrated_session.slots["contract_status"] == "not_confirmed_continue"
    assert integrated_session.slots["home_ownership"] == "무주택"
    assert integrated_session.slots["housing_type"] == "아파트"
    response = engine.reply(integrated_session, "2")
    assert response["productCode"] == "SGI"
    assert response["stepId"] == "PRODUCT01"

    product_route_prefilled_session = ChatSession()
    engine.start(product_route_prefilled_session, "전세대출 상담해줘")
    product_route_prefilled_session.slots.update(
        {
            "home_ownership": "무주택",
            "contract_status": "contracted",
            "paid_deposit_5_percent": True,
            "employment_type": "business_owner",
            "co_tenant": False,
            "housing_type": "아파트",
        }
    )
    engine.reply(product_route_prefilled_session, "1")
    engine.reply(product_route_prefilled_session, "1")
    response = engine.reply(product_route_prefilled_session, "1")
    assert response["productCode"] == "HUG"
    assert response["stepId"] == "PRODUCT01"
    response = engine.reply(product_route_prefilled_session, "1")
    assert response["stepId"] == "CUSTOMER02_01"

    product_select_qa_session = ChatSession()
    engine.start(product_select_qa_session, "전세대출 상담해줘")
    product_select_qa_session.slots.update(
        {
            "home_ownership": "무주택",
            "contract_status": "contracted",
            "paid_deposit_5_percent": True,
            "employment_type": "business_owner",
            "co_tenant": False,
            "housing_type": "아파트",
        }
    )
    engine.reply(product_select_qa_session, "1")
    engine.reply(product_select_qa_session, "1")
    response = engine.reply(product_select_qa_session, "서울보증보험의 한도는 얼마야?")
    assert response["stepId"] == "INTEGRATED_PRODUCT_SELECT"
    assert response["metadata"]["qa"]["matchedQuestion"]["product"] == "SGI"
    assert "상담은 이어서 현재 단계부터 계속 진행하겠습니다." in response["message"]
    response = engine.reply(product_select_qa_session, "나 2주 뒤 잔금 치르고 들어가야한 상황인데 바로 심사결과 나올까?")
    assert response["stepId"] == "INTEGRATED_PRODUCT_SELECT"
    assert response["metadata"]["qa"]["matchedQuestion"]["intent"] == "시기확인"
    assert response["metadata"]["qa"]["matchedQuestion"]["product"] == "COMMON"
    assert "2주" in response["message"] or "10영업일" in response["message"]
    assert "상담정보 저장" not in response["message"]
    response = engine.reply(product_select_qa_session, "투기과열지구에 3억 넘는 집이 있으면 세 상품 다 안 돼?")
    assert response["stepId"] == "INTEGRATED_PRODUCT_SELECT"
    assert response["metadata"]["qa"]["matchedQuestion"]["product"] == "COMMON"
    assert response["metadata"]["qa"]["matchedQuestion"]["category"] == "부적합사유"
    assert "투기/투기과열지구 소재 3억원 초과" in response["message"]
    assert "적격심사" not in response["message"]
    react_match = engine._react_qa_match(
        "나 2주 뒤 잔금 치르고 들어가야한 상황인데 바로 심사결과 나올까?",
        "INTEGRATED",
        "mock",
        {
            "is_qa": True,
            "product": "COMMON",
            "category": "신청조건",
            "intent": "시기확인",
            "query": "잔금 2주 신청 심사 결과 시기",
            "search_terms": ["잔금", "2주", "신청", "심사", "시기", "10영업일"],
        },
    )
    assert react_match
    assert react_match["intent"] == "시기확인"
    assert react_match["matchDebug"]["mode"] == "llm_react_retrieval"

    housing_qa_session = ChatSession(product_code="INTEGRATED", current_step_id="INTEGRATED_CO_TENANT")
    response = engine.reply(housing_qa_session, "신축 빌라라 KB시세가 없으면 심사 가능해?")
    assert response["stepId"] == "INTEGRATED_CO_TENANT"
    assert response["metadata"]["qa"]["matchedQuestion"]["id"] == "ADD_047"
    assert "국토교통부 공시 공동주택가격 조회" in response["message"]
    # NOTE: ADD_047의 curated answer 문구가 Q&A_jeonsae_loan.json에서 갱신되어
    # "전세권리보험"/"현장조사" 문구는 더 이상 포함하지 않는다.
    assert "type select" not in response["message"]

    compound_qa_session = ChatSession(product_code="INTEGRATED", current_step_id="INTEGRATED_CO_TENANT")
    response = engine.reply(
        compound_qa_session,
        "나 2주 뒤 잔금 치르고 들어가야한 상황인데 바로 심사결과 나올까? 그리고 신축 빌라라 KB시세가 없으면 심사 가능해?",
    )
    assert response["stepId"] == "INTEGRATED_CO_TENANT"
    assert response["metadata"]["qa"]["matchedQuestion"]["product"] == "COMPOUND"
    assert "잔금일·심사 시기" in response["message"]
    assert "신축 빌라·KB시세 없음" in response["message"]
    assert "2주" in response["message"] or "10영업일" in response["message"]
    assert "국토교통부 공시 공동주택가격 조회" in response["message"]
    trace_stages = [event["stage"] for event in response["metadata"]["trace"]]
    assert "COMPOUND_QA_SPLIT" in trace_stages
    assert "SUB_QA_RETRIEVAL" in trace_stages
    assert "COMPOUND_QA_SYNTHESIS" in trace_stages

    prefilled_integrated_session = ChatSession()
    engine.start(prefilled_integrated_session, "전세대출 추천 상담해줘")
    prefilled_integrated_session.slots["home_ownership"] = "무주택"
    response = engine.reply(prefilled_integrated_session, "1")
    assert response["stepId"] == "FS04_INTEGRATED_COMMON_CONDITION"
    response = engine.reply(prefilled_integrated_session, "1")
    assert response["stepId"] == "INTEGRATED_EMPLOYMENT_INCOME"
    assert prefilled_integrated_session.slots["home_ownership"] == "무주택"

    ineligible_integrated_session = ChatSession()
    engine.start(ineligible_integrated_session, "전세대출 상담해줘")
    engine.reply(ineligible_integrated_session, "1")  # -> FS04
    engine.reply(ineligible_integrated_session, "1")  # -> INTEGRATED_EMPLOYMENT_INCOME
    engine.reply(ineligible_integrated_session, "1")  # -> INTEGRATED_CO_TENANT
    engine.reply(ineligible_integrated_session, "1")  # -> INTEGRATED_HOME_OWNERSHIP
    response = engine.reply(ineligible_integrated_session, "3")  # 2주택자 -> 즉시 불가 판정
    assert response["stepId"] == "INTEGRATED_HOME_OWNERSHIP_INELIGIBLE"
    assert response["isTerminal"] is True

    regulated_integrated_session = ChatSession()
    engine.start(regulated_integrated_session, "전세대출 상담해줘")
    engine.reply(regulated_integrated_session, "1")  # -> FS04
    engine.reply(regulated_integrated_session, "1")  # -> INTEGRATED_EMPLOYMENT_INCOME
    engine.reply(regulated_integrated_session, "1")  # -> INTEGRATED_CO_TENANT
    response = engine.reply(regulated_integrated_session, "1")  # 공동임차인 아님 -> INTEGRATED_HOME_OWNERSHIP
    assert response["stepId"] == "INTEGRATED_HOME_OWNERSHIP"
    response = engine.reply(regulated_integrated_session, "2")  # 1주택자 -> INTEGRATED_REGULATED_AREA
    assert response["stepId"] == "INTEGRATED_REGULATED_AREA"
    response = engine.reply(regulated_integrated_session, "2")  # 현재도 규제지역 -> 불가 판정
    assert response["stepId"] == "INTEGRATED_HOME_OWNERSHIP_INELIGIBLE"
    assert response["isTerminal"] is True

    nlu = NLUService(kb)
    # NOTE: INTEGRATED_combined.json 재설계로 steps[1](구 PRODUCT02)이 제거되어
    # steps[0](PRODUCT01, select 옵션 4개)으로 deterministic option 매칭을 검증한다.
    product01 = kb.get_product("INTEGRATED")["flow"]["steps"][0]
    for provider in ("gemma", "gpt-oss", "openai"):
        result = nlu.analyze("1", provider, current_step=product01)
        assert result.source == "option:deterministic"
        assert result.option_index == 1
        assert result.slots == {}

    # NOTE: 시세조회 apiCall은 "물건정보 입력 게이트" 재설계로, 주택유형 선택 즉시 결과가
    # 나오지 않고 먼저 HOUSING_PRICE_INPUT 합성 스텝에서 물건 정보를 입력받은 뒤에 결과를
    # 보여주는 2턴 흐름으로 바뀌었다.
    sgi_api_session = ChatSession(product_code="SGI", current_step_id="HOUSING01")
    gate_response = engine.reply(sgi_api_session, "1")
    assert gate_response["stepId"] == "HOUSING_PRICE_INPUT"
    response = engine.reply(sgi_api_session, "여의도동 화랑 아파트")
    assert response["stepId"] == "HOUSING02_01"
    assert "**KB시세조회 결과**" in response["message"]
    assert response["metadata"]["apiCall"]["name"] == "KB시세조회"
    assert sgi_api_session.slots["housing_type"] == "아파트"

    sgi_public_price_session = ChatSession(product_code="SGI", current_step_id="HOUSING01")
    gate_response = engine.reply(sgi_public_price_session, "2")
    assert gate_response["stepId"] == "HOUSING_PRICE_INPUT"
    response = engine.reply(sgi_public_price_session, "당산동 한양 빌라")
    assert response["stepId"] == "HOUSING02_02"
    assert "**국토교통부 공시 공동주택가격 조회 결과**" in response["message"]
    assert response["metadata"]["apiCall"]["name"] == "국토교통부 공시 공동주택가격 조회"

    # _emit_current_step을 직접 호출하는 경우는(물건정보 입력을 거치지 않으므로) 시세조회
    # 결과가 자동 반영되지 않고 HOUSING01 질문 자체만 그대로 렌더링된다.
    hug_api_session = ChatSession(product_code="HUG", current_step_id="HOUSING01")
    response = engine._emit_current_step(hug_api_session)
    assert response["stepId"] == "HOUSING01"
    assert response["metadata"]["answerSource"] == "template"

    apply_session = ChatSession(product_code="SGI", current_step_id="RATE02")
    response = engine.reply(apply_session, "다음")
    assert response["stepId"] == "APPLY01"
    assert response["isTerminal"] is True
    response = engine.reply(apply_session, "1")
    assert response["isTerminal"] is True

    save_session = ChatSession(product_code="HF", current_step_id="APPLY01", is_terminal=True)
    response = engine.reply(save_session, "2")
    assert response["isTerminal"] is True
    assert response["metadata"]["syntheticPolicy"]["type"] == "save_for_later"

    invalid_apply_session = ChatSession(product_code="SGI", current_step_id="APPLY01", is_terminal=True)
    response = engine.reply(invalid_apply_session, "강남 상가 아파트")
    assert response["productCode"] == "SGI"
    assert response["stepId"] == "APPLY01"
    assert response["isTerminal"] is True
    assert "상담을 초기화하지 않고 같은 단계에서 이어갑니다." in response["message"]
    assert response["metadata"]["trace"][0]["stage"] == "TERMINAL_FALLBACK"

    hf_prefilled_session = ChatSession(product_code="HF", current_step_id="PRODUCT01")
    hf_prefilled_session.slots.update(
        {
            "contract_status": "contracted",
            "paid_deposit_5_percent": True,
            "employment_type": "business_owner",
            "income_certificate_scraping_available": True,
            "home_ownership": "무주택",
            "co_tenant": False,
            "housing_type": "아파트",
        }
    )
    response = engine.reply(hf_prefilled_session, "서류제출 없이 대출상담")
    assert response["stepId"] == "CUSTOMER03_01"

    # 다른 상품(INTEGRATED) 라우터로 되돌리는 합성 정책. PRODUCT02가 사라졌으므로
    # 이제는 통합/HUG/SGI/HF 옵션이 모두 있는 PRODUCT01로 되돌아간다.
    other_product_session = ChatSession(product_code="SGI", current_step_id="HOUSING02_03", is_terminal=True)
    response = engine.reply(other_product_session, "다른 전세대출 안내해줘")
    assert response["productCode"] == "INTEGRATED"
    assert response["stepId"] == "PRODUCT01"
    assert other_product_session.is_terminal is False

    correction_session = ChatSession(product_code="HUG", current_step_id="CUSTOMER07_01")
    response = engine.reply(correction_session, "2")
    assert response["stepId"] == "CUSTOMER07"
    assert response["isTerminal"] is True
    response = engine.reply(correction_session, "아니야 규제지역이 아닌거같애 잘못 답변함")
    assert response["productCode"] == "HUG"
    assert response["stepId"] == "HOUSING01"
    assert response["isTerminal"] is False
    assert correction_session.slots["regulated_area_current"] is False
    assert response["metadata"]["trace"][0]["data"]["phase"] == "correction_reply"

    rate_entry_session = ChatSession()
    response = engine.start(rate_entry_session, "HUG 금리 알려줘")
    assert response["stepId"] == "PRODUCT01"
    assert rate_entry_session.flow_state["sectionOrder"] == ["PRODUCT", "CUSTOMER", "HOUSING", "RATE", "LIMIT", "APPLY"]
    # NOTE: HOUSING01 이후 정확한 중간 stepId 흐름은 "물건정보 입력 게이트" 재설계 영향을
    # 받는 영역이라(이 스모크 테스트의 관심사가 아님) 최종 도달 지점(RATE01)만 확인한다.
    for message in ["1", "1", "1", "1", "1", "다음", "1", "1", "다음", "다음", "다음", "다음"]:
        response = engine.reply(rate_entry_session, message)
    assert response["stepId"] == "RATE01"
    response = engine.reply(rate_entry_session, "다음")
    assert response["stepId"] == "RATE02"
    response = engine.reply(rate_entry_session, "다음")
    assert response["stepId"] == "LIMIT01"
    response = engine.reply(rate_entry_session, "다음")
    assert response["stepId"] == "APPLY01"

    qa_session = ChatSession()
    engine.start(qa_session, "서울보증보험 전세대출 상담해줘")
    response = engine.reply(qa_session, "SGI 전세대출 한도가 얼마예요?")
    assert response["stepId"] == "PRODUCT01"
    assert response["metadata"]["qa"]["matchedQuestion"]["product"] == "SGI"
    assert "상담은 이어서 현재 단계부터 계속 진행하겠습니다." in response["message"]
    assert qa_session.current_step_id == "PRODUCT01"

    compare_qa_session = ChatSession()
    engine.start(compare_qa_session, "전세대출 상담해줘")
    response = engine.reply(compare_qa_session, "무주택자 기준으로 세 상품 중 가장 많이 받을 수 있는 상품이 어디예요?")
    assert response["stepId"] == "PRODUCT01"
    assert response["metadata"]["qa"]["matchedQuestion"]["product"] == "COMPARE"
    assert response["metadata"]["qa"]["matchedQuestion"]["candidateIds"]
    assert "SGI" in response["message"]
    assert "HUG" in response["message"]
    assert "HF" in response["message"]

    co_tenant_qa_session = ChatSession()
    engine.start(co_tenant_qa_session, "HUG 상담해줘")
    response = engine.reply(co_tenant_qa_session, "공동임차인이면 HUG 전세대출이 아예 불가능한가요?")
    assert response["metadata"]["qa"]["matchedQuestion"]["product"] == "HUG"
    assert response["metadata"]["qa"]["matchedQuestion"]["category"] == "부적합사유"

    # PRODUCT01에서 "1"은 이제 통합상담(추천 플로우 직행)이므로 FS04로 바로 진입한다.
    option_session = ChatSession()
    engine.start(option_session, "전세대출 상담해줘")
    response = engine.reply(option_session, "1")
    assert response["stepId"] == "FS04_INTEGRATED_COMMON_CONDITION"
    assert "qa" not in response["metadata"]

    print("smoke_test: ok")


if __name__ == "__main__":
    main()
