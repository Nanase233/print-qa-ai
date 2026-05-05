import json
import os
import glob
import shutil
import hashlib
import math
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
try:
    from langchain_core.documents import Document
except Exception:
    from langchain.schema import Document

load_dotenv()
DEFECTS_DIR = "data/defects"
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
DASHSCOPE_BASE_URL = (
    os.getenv("DASHSCOPE_BASE_URL")
    or os.getenv("OPENAI_BASE_URL")
    or os.getenv("OPENAI_API_BASE")
    or "https://dashscope.aliyuncs.com/compatible-mode/v1"
)
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY")
EMBEDDING_MODEL = os.getenv("QWEN_EMBEDDING_MODEL", "text-embedding-v2")


class LocalHashEmbeddings:
    def __init__(self, dim: int = 256):
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec: list[float] = []
        i = 0
        while len(vec) < self.dim:
            digest = hashlib.sha256(f"{i}|{text}".encode("utf-8")).digest()
            for b in digest:
                vec.append((b - 128) / 128.0)
                if len(vec) >= self.dim:
                    break
            i += 1
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FallbackEmbeddings:
    def __init__(self, primary, fallback):
        self._primary = primary
        self._fallback = fallback

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        try:
            return self._primary.embed_documents(texts)
        except Exception as e:
            print(f"WARN Embeddings调用失败，已切换本地向量：{type(e).__name__}: {e}")
            return self._fallback.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        try:
            return self._primary.embed_query(text)
        except Exception:
            return self._fallback.embed_query(text)


def get_embeddings():
    use_local = os.getenv("USE_LOCAL_EMBEDDINGS", "").strip().lower() in {"1", "true", "yes"}
    if use_local or not DASHSCOPE_API_KEY:
        return LocalHashEmbeddings()
    primary = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=DASHSCOPE_API_KEY,
        base_url=DASHSCOPE_BASE_URL,
        check_embedding_ctx_length=False,
        model_kwargs={"encoding_format": "float"},
    )
    return FallbackEmbeddings(primary=primary, fallback=LocalHashEmbeddings())


def load_defect_cases() -> list:
    documents = []
    for filepath in glob.glob(f"{DEFECTS_DIR}/*.json"):
        try:
            with open(filepath, "rb") as f:
                raw_bytes = f.read()
            if not raw_bytes.strip():
                print(f"WARN 跳过空文件：{filepath}")
                continue
            cases = json.loads(raw_bytes.decode("utf-8-sig"))
        except Exception as e:
            print(f"WARN 解析失败，已跳过：{filepath} ({type(e).__name__}: {e})")
            continue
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
    print(f"OK 加载完成：共 {len(documents)} 条缺陷案例")
    return documents


def build_knowledge_base():
    docs = load_defect_cases()
    if not docs:
        print("ERR 没有找到缺陷数据，请先在 data/defects/ 下放置 JSON 文件")
        return None
    embeddings = get_embeddings()
    if Path(CHROMA_PATH).exists():
        shutil.rmtree(CHROMA_PATH)
    db = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=CHROMA_PATH
    )
    print(f"OK 知识库构建完成，路径：{CHROMA_PATH}")
    return db


def get_knowledge_base() -> Chroma:
    embeddings = get_embeddings()
    return Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )


if __name__ == "__main__":
    build_knowledge_base()
