import json
import os
import glob
import shutil
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain.schema import Document

load_dotenv()
DEFECTS_DIR = "data/defects"
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")


def load_defect_cases() -> list:
    documents = []
    for filepath in glob.glob(f"{DEFECTS_DIR}/*.json"):
        with open(filepath, "r", encoding="utf-8") as f:
            cases = json.load(f)
        for case in cases:
            content = f"""缺陷名称：{case['name']}
外观特征：{case['visual_features']}
根本原因：{'；'.join(case['root_causes'])}
排查步骤：{'；'.join(case['inspection_steps'])}
适用机型：{'；'.join(case['compatible_printers'])}""".strip()
            doc = Document(
                page_content=content,
                metadata={
                    "id": case["id"],
                    "name": case["name"],
                    "confidence_level": case["confidence_level"],
                    "success_rate": case["success_rate"],
                    "raw": json.dumps(case, ensure_ascii=False)
                }
            )
            documents.append(doc)
    print(f"✅ 加载完成：共 {len(documents)} 条缺陷案例")
    return documents


def build_knowledge_base():
    docs = load_defect_cases()
    if not docs:
        print("❌ 没有找到缺陷数据，请先在 data/defects/ 下放置 JSON 文件")
        return None
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    if Path(CHROMA_PATH).exists():
        shutil.rmtree(CHROMA_PATH)
    db = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=CHROMA_PATH
    )
    print(f"✅ 知识库构建完成，路径：{CHROMA_PATH}")
    return db


def get_knowledge_base() -> Chroma:
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )


if __name__ == "__main__":
    build_knowledge_base()
