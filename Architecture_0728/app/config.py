from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT_DIR / ".env")
except ImportError:
    pass


@dataclass(frozen=True)
class Settings:
    root_dir: Path = ROOT_DIR
    poc_dir: Path = ROOT_DIR / "DataSet"
    # DataSet이 JEONSE/MORTGAGE Domain별 폴더로 재구성되어, product_json도 각 Domain 폴더
    # 아래(DataSet/Jeonsae/Product_json, DataSet/Mortgage/Product_json)로 나뉘었다.
    # data_loader.load_knowledge_base()가 poc_dir 하위를 재귀적으로 훑어 두 폴더를 모두 찾는다.
    product_dir: Path = ROOT_DIR / "DataSet"
    static_dir: Path = ROOT_DIR / "static"
    # JEONSE 전용 지식 파일.
    system_prompt_path: Path = ROOT_DIR / "DataSet" / "Jeonsae" / "system_prompt_jeonsae.txt"
    fewshot_path: Path = ROOT_DIR / "DataSet" / "Jeonsae" / "fewshot_jeonsae_loan.json"
    qa_path: Path = ROOT_DIR / "DataSet" / "Jeonsae" / "Q&A_jeonsae_loan.json"
    qa_dataset_path: Path = ROOT_DIR / "DataSet" / "Jeonsae" / "QAdataSet.json"
    spec_overlay_path: Path = ROOT_DIR / "DataSet" / "Jeonsae" / "spec_overlay.json"
    # 두 Domain 공통 시스템 프롬프트 (신규).
    common_system_prompt_path: Path = ROOT_DIR / "DataSet" / "system_prompt_common.txt"
    # MORTGAGE 전용 지식 파일.
    mortgage_qa_path: Path = ROOT_DIR / "DataSet" / "Mortgage" / "Q&A_mortgage_loan.json"
    mortgage_spec_overlay_path: Path = ROOT_DIR / "DataSet" / "Mortgage" / "spec_overlay.json"
    host: str = os.getenv("BACKEND_HOST", "0.0.0.0")
    port: int = int(os.getenv("BACKEND_PORT", "8000"))
    default_model_provider: str = os.getenv("MODEL_PROVIDER", "mock")


settings = Settings()
