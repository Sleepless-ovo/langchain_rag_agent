"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/3 14:35
@Desc    : 
@Version : 1.0
"""

"""
医疗知识入向量库（本地 Ollama + bge-m3 版）

改进点（相对原版）：
1. 字段名与数据集对齐：cure_department / yibao_status / category 等
2. metadata 全部转成 str，避免 Chroma 因列表类型报错
3. 每个分块都补上【疾病名称】，防止切片后丢失主语
4. doc_id 使用数据集 _id + 全局唯一序号，保证不重复
5. 兼容 JSON Lines 与标准 JSON 数组两种格式
6. 入库前先做 Embedding 连通性自检，并给出明确报错提示
7. 分批入库 + 失败重试 + 单批失败不影响其他批次
8. 使用 langchain_chroma（langchain_community 的 Chroma 已弃用）
9. f-string 内部不嵌套双引号，Python 3.8+ 均可运行

依赖：
    pip install -U langchain-chroma langchain-ollama langchain-text-splitters langchain-core python-dotenv tqdm
前置：
    ollama pull bge-m3
    ollama serve   （Windows 下通常已作为后台服务运行）
"""

import os
import json
import shutil
import time

from tqdm import tqdm
from dotenv import load_dotenv
load_dotenv(override=True)
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter



# ================= 配置区 =================
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "bge-m3:latest")

DATA_FILE = "data/medical.json"
PERSIST_DIR = "vector_store/yiliao_bge_m3"  # 换了向量模型，维度不同，务必用新目录
COLLECTION_NAME = "medical_bge_m3"

CHUNK_SIZE = 600
CHUNK_OVERLAP = 80
BATCH_SIZE = 32        # 本地 Ollama 建议 32~128；显存小就调小
MAX_RETRY = 3          # 单批失败重试次数
VERBOSE_CHUNK = False  # True 时打印每个分块内容（数据量大时不建议）
# ==========================================

DISEASE_PREFIX = "【疾病名称】"


def format_list(items) -> str:
    """列表 -> 顿号分隔字符串；兼容 None / 字符串 / 其他类型"""
    if not items:
        return ""
    if isinstance(items, list):
        return "、".join(str(i).strip() for i in items if str(i).strip())
    return str(items).strip()


def to_str(value, default="") -> str:
    """metadata 专用：保证返回 str，列表会被拼接"""
    if value is None or value == "":
        return default
    if isinstance(value, list):
        return format_list(value) or default
    return str(value)


def get_oid(data: dict, fallback: str) -> str:
    """兼容 {"_id": {"$oid": "..."}} 与 {"_id": "..."} 两种写法"""
    _id = data.get("_id")
    if isinstance(_id, dict):
        return str(_id.get("$oid", fallback))
    if _id:
        return str(_id)
    return fallback


def build_sections(data: dict, disease: str, department_str: str,
                   category_str: str, yibao: str):
    """构建 4 个维度的文本块：overview / cause / treatment / diet"""
    g = data.get
    return [
        (
            "overview",
            f"{DISEASE_PREFIX}{disease}\n"
            f"【所属科室】{department_str}（分类：{category_str}）\n"
            f"【疾病简介】{g('desc', '')}\n"
            f"【典型症状】{format_list(g('symptom', []))}\n"
            f"【并发症】{format_list(g('acompany', []))}\n"
            f"【检查项目】{format_list(g('check', []))}\n"
            f"【传染性】{to_str(g('get_way'), '未知')}\n"
            f"【患病比例】{to_str(g('get_prob'), '未知')}\n"
            f"【易感人群】{to_str(g('easy_get'), '未知')}"
        ),
        (
            "cause",
            f"{DISEASE_PREFIX}{disease}\n"
            f"【病因与发病机制】{g('cause', '')}"
        ),
        (
            "treatment",
            f"{DISEASE_PREFIX}{disease}\n"
            f"【治疗方式】{format_list(g('cure_way', []))}"
            f"（周期：{to_str(g('cure_lasttime'))}，"
            f"治愈率：{to_str(g('cured_prob'), '未知')}，"
            f"医保：{yibao}）\n"
            f"【治疗费用】{to_str(g('cost_money'), '未知')}\n"
            f"【常用药物】{format_list(g('common_drug', []))}\n"
            f"【推荐药物】{format_list(g('recommand_drug', []))}\n"
            f"【预防措施】{g('prevent', '')}"
        ),
        (
            "diet",
            f"{DISEASE_PREFIX}{disease}\n"
            f"【宜吃食物】{format_list(g('do_eat', []))}\n"
            f"【忌吃食物】{format_list(g('not_eat', []))}\n"
            f"【推荐吃食物】{format_list(g('recommand_eat', []))}"
        ),
    ]


def iter_records(path: str):
    """逐条产出 (行号, dict)。自动识别 JSON Lines / JSON 数组"""
    with open(path, "r", encoding="utf-8") as f:
        head = f.read(1)
        while head and head.isspace():
            head = f.read(1)
        f.seek(0)

        if head == "[":  # 标准 JSON 数组
            for idx, item in enumerate(json.load(f), 1):
                yield idx, item
        else:            # JSON Lines
            for idx, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield idx, json.loads(line)
                except json.JSONDecodeError as e:
                    print(f"[警告] 第 {idx} 行 JSON 解析失败: {e}")


def load_and_split(data_path: str):
    """读取数据并切片，返回 (documents, ids)"""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"未找到数据文件: {data_path}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "；", "，", "？", "！", " ", ""],
    )

    docs, ids = [], []
    seen_ids = set()
    skipped = 0

    for line_no, data in tqdm(iter_records(data_path), desc="加载医疗知识数据集", unit="条"):
        try:
            disease = to_str(data.get("name") or data.get("disease_name"))
            if not disease:
                skipped += 1
                continue

            oid = get_oid(data, str(line_no))
            category_str = to_str(data.get("category"))
            department_str = to_str(data.get("cure_department") or data.get("department"))
            yibao = to_str(data.get("yibao_status") or data.get("yibao"), "未知")

            chunk_seq = 0
            for sec_type, sec_text in build_sections(
                data, disease, department_str, category_str, yibao
            ):
                if not sec_text.strip():
                    continue
                for chunk in splitter.split_text(sec_text):
                    if not chunk.strip():
                        continue
                    # 切片后补主语
                    if not chunk.startswith(DISEASE_PREFIX):
                        chunk = f"{DISEASE_PREFIX}{disease}\n{chunk}"

                    doc_id = f"medical_{oid}_{chunk_seq}"
                    # 极端情况下 oid 重复（脏数据），追加行号保证唯一
                    if doc_id in seen_ids:
                        doc_id = f"medical_{oid}_L{line_no}_{chunk_seq}"
                    seen_ids.add(doc_id)

                    docs.append(Document(
                        page_content=chunk,
                        metadata={
                            "doc_id": doc_id,
                            "disease_name": disease,
                            "section": sec_type,
                            "department": department_str,
                            "category": category_str,
                            "yibao_status": yibao,
                        },
                    ))
                    ids.append(doc_id)
                    chunk_seq += 1

                    if VERBOSE_CHUNK:
                        print("===========")
                        print(chunk)
        except Exception as e:
            skipped += 1
            print(f"[警告] 第 {line_no} 条处理失败，已跳过: {type(e).__name__}: {e}")

    if skipped:
        print(f"共跳过 {skipped} 条无效/异常数据")
    return docs, ids


def check_embedding(embedding_model):
    """入库前自检：Ollama 是否启动、模型是否已拉取"""
    print(f"正在连接 Ollama ({OLLAMA_HOST})，测试模型: {OLLAMA_EMBED_MODEL} ...")
    try:
        vec = embedding_model.embed_query("连通性测试")
    except Exception as e:
        raise RuntimeError(
            f"Embedding 调用失败: {type(e).__name__}: {e}\n"
            f"请检查：\n"
            f"  1) Ollama 服务是否已启动（浏览器访问 {OLLAMA_HOST} 应显示 'Ollama is running'）\n"
            f"  2) 模型是否存在：终端执行 `ollama list`，确认有 {OLLAMA_EMBED_MODEL}\n"
            f"  3) .env 中 OLLAMA_HOST / OLLAMA_EMBED_MODEL 是否正确"
        ) from e
    print(f"Embedding 正常，向量维度: {len(vec)}")


def add_batch_with_retry(vector_store, batch_docs, batch_ids) -> bool:
    for attempt in range(1, MAX_RETRY + 1):
        try:
            vector_store.add_documents(documents=batch_docs, ids=batch_ids)
            return True
        except Exception as e:
            print(f"\n[警告] 批次入库失败（第 {attempt}/{MAX_RETRY} 次）: {type(e).__name__}: {e}")
            time.sleep(2 * attempt)
    return False


def main():
    # 1. 初始化 Embedding 并自检
    embedding_model = OllamaEmbeddings(
        model=OLLAMA_EMBED_MODEL,
        base_url=OLLAMA_HOST,
        client_kwargs={"timeout": 120},
    )
    check_embedding(embedding_model)

    # 2. 读取并切片
    docs, ids = load_and_split(DATA_FILE)
    if not docs:
        print("没有解析到有效数据，程序退出。")
        return
    print(f"数据分块完成，共 {len(docs)} 个文本块")

    # 3. 清理旧库并创建新库
    if os.path.exists(PERSIST_DIR):
        print(f"检测到旧向量库，正在清理: {PERSIST_DIR}")
        shutil.rmtree(PERSIST_DIR)

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding_model,
        persist_directory=PERSIST_DIR,
    )

    # 4. 分批入库
    failed_batches = []
    for i in tqdm(range(0, len(docs), BATCH_SIZE), desc="向量入库", unit="批"):
        batch_docs = docs[i:i + BATCH_SIZE]
        batch_ids = ids[i:i + BATCH_SIZE]
        if not add_batch_with_retry(vector_store, batch_docs, batch_ids):
            failed_batches.append((i, min(i + BATCH_SIZE, len(docs))))

    # 5. 校验
    total = vector_store._collection.count()
    print(f"\n向量入库完成：成功 {total} / 预期 {len(docs)}")
    if failed_batches:
        print(f"[注意] 有 {len(failed_batches)} 个批次最终失败，区间：{failed_batches}")

    # 6. 检索冒烟测试
    query = "高血压有什么症状"
    print(f"\n检索测试：{query}")
    for rank, doc in enumerate(vector_store.similarity_search(query, k=3), 1):
        m = doc.metadata
        print(f"[{rank}] {m['disease_name']} / {m['section']} / {m['department']}")
        print(doc.page_content[:80].replace("\n", " ") + " ...")


if __name__ == "__main__":
    main()