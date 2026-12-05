"""
@Author  : 金少龙
@Company : ai2026
@Date    : 2026/12/3
@Desc    : 方案二：云端 SiliconFlow bge-m3 医疗知识入向量库（断点续跑 + 限流重试）
@Version : 1.0
"""

"""
方案二：医疗知识入向量库（云端 SiliconFlow bge-m3）

与原脚本 04_医疗知识入向量库_本地ollama.py（本地 Ollama）的差异：
1. Embedding 改为云端 OpenAI 兼容接口：SiliconFlow / BAAI/bge-m3。
2. 默认不删除向量库；只有显式 --rebuild 才清空后重建。
3. 支持断点续跑：启动时按 doc_id 分批查询 Chroma，已入库的分块直接跳过。
4. 限流 + 指数退避 + 抖动：429 / 5xx / 超时会重试；连续失败达到阈值后安全退出，
   已入库内容保留，下次直接重跑即可续跑。
5. 单请求串行，不并发；batch 大小、每请求条数、RPM、超时可用环境变量或命令行覆盖。
6. 日志写入 logs/ 目录；结束打印成功 / 跳过 / 失败数与耗时。
7. 400/20015 先重试（默认 3 次）；仍失败则对当前请求的输入二分递归，
   单条仍失败时记录 doc_id 到 logs/bad_ids_<时间戳>.txt 并跳过；其余 400 仍立即退出。

用法：
    python 04_医疗知识入向量库_云端SiliconFlow.py                 # 续跑（默认保留已有数据）
    python 04_医疗知识入向量库_云端SiliconFlow.py --rebuild       # 清空向量库后重建
    python 04_医疗知识入向量库_云端SiliconFlow.py --limit 500     # 只处理 500 个未入库分块（小样本）
    python 04_医疗知识入向量库_云端SiliconFlow.py --batch-size 100 --per-request 8 --rpm 120 --timeout 90

环境变量（.env）：
    EMBED_MODEL                       默认 BAAI/bge-m3
    SILICON_API_KEY / BAAI_API_KEY    必填（本机 .env 使用 BAAI_API_KEY）
    SILICON_BASE_URL / BAAI_BASE_URL  默认 https://api.siliconflow.cn/v1
    EMBED_RETRY_20015                 20015 单请求最多尝试次数，默认 3（含首次）

默认值依据：
    - 每请求 10 条：沿用老师脚本的 chunk_size=10。
    - batch 200 条：每条分块约 600 字符；单批失败时最多重做 200 条
      （老师原脚本为 1000 条，一次失败重做成本较高）。
    - RPM 300：保守默认。SiliconFlow 官方文档给出 BAAI/bge-m3 单条输入上限 8192 tokens，
      但 Embedding 的 RPM / 单请求条数上限未查到明确数值（未查证）。
    - 超时 60 秒、最多尝试 5 次、连续失败 5 次退出：保守默认，均可覆盖。
    - 20015 重试 3 次：该错误在 2026-12-03 的复测中无法复现，先按瞬时问题处理。

注意：
    - 数据文件按 JSON Lines 读取（每行一个 JSON），medical.json 共 8,808 行。
    - 单条文本不得超过 bge-m3 的 8192 tokens（官方文档：
      https://docs.siliconflow.com/en/api-reference/embeddings/create-embeddings ）。
    - 本脚本不要直接跑全量，建议先用 --limit 小样本验证。
"""

import argparse
import json
import logging
import os
import random
import shutil
import time
from datetime import datetime

import httpx
import openai
from dotenv import load_dotenv
load_dotenv(override=True)
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tqdm import tqdm



# ================= 配置区（环境变量可覆盖） =================
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
API_KEY = os.getenv("BAAI_API_KEY")
BASE_URL = os.getenv("BAAI_BASE_URL")

DATA_FILE = os.getenv("DATA_FILE", "data/medical.json")
PERSIST_DIR = os.getenv("PERSIST_DIR", "vector_store/yiliao_siliconflow_bge_m3")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "medical_bge_m3_siliconflow")

BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "200"))       # 每次 add_documents 的条数
PER_REQUEST = int(os.getenv("EMBED_PER_REQUEST", "10"))      # 每次 HTTP 请求的文本条数
RPM = int(os.getenv("EMBED_RPM", "300"))                     # 每分钟请求数上限
TIMEOUT = float(os.getenv("EMBED_TIMEOUT", "60"))            # 单请求超时（秒）
MAX_RETRIES = int(os.getenv("EMBED_MAX_RETRIES", "5"))       # 单请求最多尝试次数（含首次）
RETRY_20015_ATTEMPTS = int(os.getenv("EMBED_RETRY_20015", "3"))  # 20015 单请求最多尝试次数（含首次）
BACKOFF_BASE = float(os.getenv("EMBED_BACKOFF_BASE", "2"))   # 退避基数（秒）
BACKOFF_MAX = float(os.getenv("EMBED_BACKOFF_MAX", "60"))    # 退避上限（秒）
MAX_CONSECUTIVE_FAILURES = int(os.getenv("EMBED_MAX_CONSECUTIVE_FAILURES", "5"))
CHECK_BATCH_SIZE = int(os.getenv("CHECK_BATCH_SIZE", "500"))  # 查已存在 id 的分批大小（SQLite 变量数限制）
LOG_DIR = os.getenv("LOG_DIR", "logs")

CHUNK_SIZE = 600
CHUNK_OVERLAP = 80
DISEASE_PREFIX = "【疾病名称】"
# ==========================================================


# ---------------------------- 工具函数 ----------------------------
def format_list(items) -> str:
    """列表/字符串/None -> 顿号分隔字符串"""
    if not items:
        return ""
    if isinstance(items, list):
        return "、".join(str(i).strip() for i in items if str(i).strip())
    return str(items).strip()


def to_str(value, default="") -> str:
    """保证返回 str，列表会被拼接"""
    if value is None or value == "":
        return default
    if isinstance(value, list):
        return format_list(value) or default
    return str(value)


def get_oid(data: dict, fallback: str) -> str:
    """兼容 {"_id": {"$oid": "..."}} 与 {"_id": "..."}"""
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


def iter_records(path: str, logger: logging.Logger):
    """逐行产出 (行号, dict)，按 JSON Lines 解析"""
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield line_no, json.loads(line)
            except json.JSONDecodeError as exc:
                logger.warning("第 %d 行 JSON 解析失败，已跳过：%s", line_no, exc)


def load_and_split(data_path: str, logger: logging.Logger):
    """读取 JSON Lines 并切片，返回 (documents, ids, skipped_records, loaded_records)"""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"未找到数据文件: {data_path}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "；", "，", "？", "！", " ", ""],
    )

    docs, ids, seen_ids = [], [], set()
    skipped = 0
    loaded_records = 0

    for line_no, data in tqdm(
        iter_records(data_path, logger), desc="加载医疗知识数据集", unit="条"
    ):
        try:
            disease = to_str(data.get("name") or data.get("disease_name"))
            if not disease:
                skipped += 1
                continue
            loaded_records += 1

            oid = get_oid(data, str(line_no))
            category_str = to_str(data.get("category"))
            department_str = to_str(
                data.get("cure_department") or data.get("department")
            )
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
                    if not chunk.startswith(DISEASE_PREFIX):
                        chunk = f"{DISEASE_PREFIX}{disease}\n{chunk}"

                    doc_id = f"medical_{oid}_{chunk_seq}"
                    if doc_id in seen_ids:  # 极端脏数据导致 oid 重复
                        doc_id = f"medical_{oid}_L{line_no}_{chunk_seq}"
                    seen_ids.add(doc_id)

                    docs.append(
                        Document(
                            page_content=chunk,
                            metadata={
                                "doc_id": doc_id,
                                "disease_name": disease,
                                "section": sec_type,
                                "department": department_str,
                                "yibao_status": yibao,
                            },
                        )
                    )
                    ids.append(doc_id)
                    chunk_seq += 1
        except Exception as exc:
            skipped += 1
            logger.warning("第 %d 条处理失败，已跳过：%s: %s",
                           line_no, type(exc).__name__, exc)

    if skipped:
        logger.warning("共跳过 %d 条无效/异常数据", skipped)
    return docs, ids, skipped, loaded_records


def fetch_existing_ids(collection, ids, batch_size: int, logger: logging.Logger) -> set:
    """分批查询 Chroma 中已存在的 id，避免一次取全量"""
    existing = set()
    total = len(ids)
    for start in range(0, total, batch_size):
        part = ids[start:start + batch_size]
        try:
            result = collection.get(ids=part, include=[])
        except Exception:
            # 兼容不支持 include=[] 的 Chroma 版本
            result = collection.get(ids=part)
        existing.update(result.get("ids") or [])
    logger.info("已存在 id 查询完成：查询 %d 个，命中 %d 个", total, len(existing))
    return existing


def setup_logger(log_dir: str):
    """日志同时写控制台与 logs/ 文件"""
    os.makedirs(log_dir, exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    log_path = os.path.join(log_dir, f"embed_siliconflow_{stamp}.log")
    bad_ids_path = os.path.join(log_dir, f"bad_ids_{stamp}.txt")
    logger = logging.getLogger("embed_siliconflow")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger, log_path, bad_ids_path


# ---------------------------- 限流与重试 ----------------------------
class EmbeddingAbortError(RuntimeError):
    """连续失败达到阈值，需要安全退出"""


def is_retryable(exc: Exception) -> bool:
    """仅对 429 / 5xx / 超时 / 连接错误重试"""
    if isinstance(exc, openai.RateLimitError):
        return True
    if isinstance(exc, (openai.APITimeoutError, openai.APIConnectionError)):
        return True
    if isinstance(exc, openai.APIStatusError):
        code = getattr(exc, "status_code", None)
        return code == 429 or (isinstance(code, int) and 500 <= code < 600)
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    return False


def get_error_code(exc: Exception):
    """提取 SiliconFlow 错误体里的 code（如 20015）"""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        code = body.get("code")
        if code is not None:
            return code
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            payload = response.json()
            if isinstance(payload, dict):
                return payload.get("code")
        except Exception:
            pass
    return None


def is_20015_error(exc: Exception) -> bool:
    """400 且错误码为 20015（参数校验异常，实测可瞬时出现）"""
    if not isinstance(exc, openai.BadRequestError):
        return False
    if getattr(exc, "status_code", None) != 400:
        return False
    return str(get_error_code(exc)) == "20015"


def is_fatal_config_error(exc: Exception) -> bool:
    """4xx（429 / 20015 除外）通常为 Key/模型/参数问题，重试无意义"""
    if is_20015_error(exc):
        return False
    if isinstance(exc, openai.APIStatusError):
        code = getattr(exc, "status_code", None)
        return isinstance(code, int) and 400 <= code < 500 and code != 429
    if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return True
    return isinstance(exc, ValueError)


def get_retry_after(exc: Exception):
    """读取 429 响应头 Retry-After（秒）"""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    value = headers.get("retry-after")
    if not value:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class RateLimitedEmbeddings(Embeddings):
    """串行限流 + 指数退避 + 抖动的 Embeddings 包装器"""

    def __init__(self, inner: Embeddings, per_request: int, rpm: int,
                 max_retries: int, retry_20015_attempts: int,
                 backoff_base: float, backoff_max: float,
                 max_consecutive_failures: int, logger: logging.Logger):
        super().__init__()
        self.inner = inner
        self.per_request = max(1, per_request)
        self.max_retries = max(1, max_retries)
        self.retry_20015_attempts = max(1, retry_20015_attempts)
        self.backoff_base = max(0.1, backoff_base)
        self.backoff_max = max(self.backoff_base, backoff_max)
        self.max_consecutive_failures = max(1, max_consecutive_failures)
        self.logger = logger
        self.min_interval = 60.0 / rpm if rpm and rpm > 0 else 0.0
        self.last_request_ts = 0.0
        self.succeeded_requests = 0
        self.failed_requests = 0
        self.consecutive_failures = 0

    def embed_documents(self, texts):
        vectors = []
        for start in range(0, len(texts), self.per_request):
            chunk = texts[start:start + self.per_request]
            vectors.extend(self.embed_chunk(chunk))
        return vectors

    def embed_query(self, text):
        return self.embed_chunk([text])[0]

    def throttle(self):
        if self.min_interval > 0:
            wait = self.min_interval - (time.monotonic() - self.last_request_ts)
            if wait > 0:
                time.sleep(wait)
        self.last_request_ts = time.monotonic()

    def embed_chunk(self, chunk):
        normal_attempts = 0
        param_attempts = 0
        while True:
            self.throttle()
            try:
                result = self.inner.embed_documents(chunk)
                self.succeeded_requests += 1
                self.consecutive_failures = 0
                return result
            except Exception as exc:
                if is_20015_error(exc):
                    param_attempts += 1
                    if param_attempts >= self.retry_20015_attempts:
                        self.failed_requests += 1
                        self.logger.error(
                            "400/20015 重试 %d 次仍失败，交给二分隔离：%s",
                            param_attempts, exc,
                        )
                        raise
                    delay = self.backoff_delay(param_attempts)
                    self.logger.warning(
                        "400/20015（第 %d/%d 次尝试），等待 %.1f 秒后重试：%s",
                        param_attempts, self.retry_20015_attempts, delay, exc,
                    )
                    time.sleep(delay)
                    continue

                if is_retryable(exc):
                    normal_attempts += 1
                    if normal_attempts >= self.max_retries:
                        self.failed_requests += 1
                        self.consecutive_failures += 1
                        self.logger.error(
                            "请求失败（已尝试 %d 次）：%s: %s",
                            normal_attempts, type(exc).__name__, exc,
                        )
                        if self.consecutive_failures >= self.max_consecutive_failures:
                            raise EmbeddingAbortError(
                                f"连续失败 {self.consecutive_failures} 个请求，达到阈值"
                            ) from exc
                        raise

                    delay = self.backoff_delay(normal_attempts)
                    retry_after = get_retry_after(exc)
                    if retry_after:
                        delay = max(delay, retry_after)
                    self.logger.warning(
                        "请求失败（第 %d/%d 次尝试，可重试），等待 %.1f 秒：%s: %s",
                        normal_attempts, self.max_retries, delay,
                        type(exc).__name__, exc,
                    )
                    time.sleep(delay)
                    continue

                self.failed_requests += 1
                self.logger.error("请求失败（不可重试）：%s: %s",
                                  type(exc).__name__, exc)
                raise

    def backoff_delay(self, attempt: int) -> float:
        delay = min(self.backoff_max, self.backoff_base * (2 ** (attempt - 1)))
        return delay * random.uniform(0.5, 1.5)  # 抖动


def record_bad_ids(path: str, bad_items, logger: logging.Logger):
    """把无法恢复的 doc_id 追加写入 bad_ids 文件"""
    if not bad_items:
        return
    with open(path, "a", encoding="utf-8") as f:
        for doc, reason in bad_items:
            doc_id = doc.metadata.get("doc_id", "")
            reason_text = " ".join(str(reason).split())
            f.write(f"{doc_id}\t{reason_text}\t{doc.page_content[:120]!r}\n")
    logger.error("已记录 %d 条 bad doc_id 到 %s", len(bad_items), path)


def embed_group(items, start_idx: int, embedder, logger: logging.Logger):
    """单次请求；20015 时对半二分递归，返回 (results, bad_items)"""
    texts = [doc.page_content for doc, _ in items]
    label = f"pending[{start_idx}:{start_idx + len(items)}]"
    logger.info("请求 %s n=%d ids=%s..%s",
                label, len(items), items[0][1], items[-1][1])
    try:
        vectors = embedder.embed_documents(texts)
        results = [(items[i][0], items[i][1], vectors[i])
                   for i in range(len(items))]
        return results, []
    except Exception as exc:
        if not is_20015_error(exc):
            raise
        if len(items) == 1:
            logger.error("单条 20015 仍失败：doc_id=%s", items[0][1])
            return [], [(items[0][0], f"20015: {exc}")]

        mid = len(items) // 2
        left_results, left_bad = embed_group(
            items[:mid], start_idx, embedder, logger
        )
        right_results, right_bad = embed_group(
            items[mid:], start_idx + mid, embedder, logger
        )
        if not left_bad and not right_bad:
            logger.warning("区间 %s 两半均成功，判定为瞬时 20015，继续", label)
        return left_results + right_results, left_bad + right_bad


def embed_items(items, start_idx: int, embedder, per_request: int,
                logger: logging.Logger):
    """按每请求条数切分，逐组请求并汇总结果"""
    results, bad_items = [], []
    for offset in range(0, len(items), per_request):
        group = items[offset:offset + per_request]
        group_results, group_bad = embed_group(
            group, start_idx + offset, embedder, logger
        )
        results.extend(group_results)
        bad_items.extend(group_bad)
    return results, bad_items


# ---------------------------- 主流程 ----------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="方案二：云端 SiliconFlow bge-m3 医疗知识入向量库（断点续跑）"
    )
    parser.add_argument(
        "--rebuild", action="store_true",
        help="清空现有向量库后重建（会删除 persist 目录，默认不删）",
    )
    parser.add_argument(
        "--limit", type=int, default=0,
        help="本次最多处理多少个未入库分块（0=全部），用于小样本验证",
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--per-request", type=int, default=PER_REQUEST)
    parser.add_argument("--rpm", type=int, default=RPM)
    parser.add_argument("--timeout", type=float, default=TIMEOUT)
    parser.add_argument("--data", default=DATA_FILE)
    parser.add_argument("--persist-dir", default=PERSIST_DIR)
    return parser.parse_args()


def log_summary(logger, total_docs, existing_count, planned, inserted, bad_count,
                bad_ids_path, failed_batches, wrapper, elapsed, log_path):
    logger.info("=" * 60)
    logger.info(
        "结束统计：分块总数=%d，跳过已存在=%d，本次计划=%d，成功入库=%d，"
        "跳过 bad=%d，失败批次=%d",
        total_docs, existing_count, planned, inserted, bad_count,
        len(failed_batches),
    )
    logger.info(
        "请求统计：成功请求=%d，失败请求=%d，耗时=%.1f 秒（%.1f 分钟）",
        wrapper.succeeded_requests, wrapper.failed_requests,
        elapsed, elapsed / 60.0,
    )
    logger.info("日志文件：%s", log_path)
    if bad_count:
        logger.info("bad_ids 文件：%s", bad_ids_path)


def main():
    args = parse_args()
    logger, log_path, bad_ids_path = setup_logger(LOG_DIR)

    if not API_KEY:
        logger.error(
            "缺少 API Key：请在 .env 设置 BAAI_API_KEY 或 SILICON_API_KEY"
        )
        return 2

    logger.info("模型=%s", EMBED_MODEL)
    logger.info("接口=%s", BASE_URL)
    logger.info(
        "配置：batch=%d，每请求=%d 条，RPM=%d，超时=%.0fs，最多尝试=%d 次，"
        "20015 重试=%d 次，连续失败阈值=%d",
        args.batch_size, args.per_request, args.rpm, args.timeout,
        MAX_RETRIES, RETRY_20015_ATTEMPTS, MAX_CONSECUTIVE_FAILURES,
    )
    logger.info("向量库目录=%s，集合=%s", args.persist_dir, COLLECTION_NAME)

    start_time = time.time()

    docs, ids, skipped, loaded_records = load_and_split(args.data, logger)
    if not docs:
        logger.error("没有解析到有效数据，退出")
        return 2
    logger.info("分块完成：%d 条记录 -> %d 个分块（跳过 %d 条记录）",
                loaded_records, len(docs), skipped)

    if args.rebuild and os.path.exists(args.persist_dir):
        logger.warning("--rebuild 生效：删除现有向量库目录 %s", args.persist_dir)
        shutil.rmtree(args.persist_dir)

    inner_embeddings = OpenAIEmbeddings(
        model=EMBED_MODEL,
        api_key=API_KEY,
        base_url=BASE_URL,
        chunk_size=args.per_request,
        max_retries=0,                    # 重试统一由本脚本控制
        check_embedding_ctx_length=False,  # 与老师脚本一致，避免本地 token 计算
        timeout=args.timeout,
    )
    embedding_model = RateLimitedEmbeddings(
        inner=inner_embeddings,
        per_request=args.per_request,
        rpm=args.rpm,
        max_retries=MAX_RETRIES,
        retry_20015_attempts=RETRY_20015_ATTEMPTS,
        backoff_base=BACKOFF_BASE,
        backoff_max=BACKOFF_MAX,
        max_consecutive_failures=MAX_CONSECUTIVE_FAILURES,
        logger=logger,
    )

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding_model,
        persist_directory=args.persist_dir,
    )

    existing_ids = fetch_existing_ids(
        vector_store._collection, ids, CHECK_BATCH_SIZE, logger
    )
    pending = [(doc, doc_id) for doc, doc_id in zip(docs, ids)
               if doc_id not in existing_ids]
    logger.info("分块总数=%d，已存在=%d，待入库=%d",
                len(docs), len(existing_ids), len(pending))

    if args.limit and args.limit > 0:
        pending = pending[:args.limit]
        logger.info("--limit 生效：本次最多处理 %d 个分块", len(pending))

    if not pending:
        logger.info("没有需要入库的分块，全部已完成")
        log_summary(logger, len(docs), len(existing_ids), 0, 0, 0,
                    bad_ids_path, [], embedding_model,
                    time.time() - start_time, log_path)
        return 0

    total_batches = (len(pending) + args.batch_size - 1) // args.batch_size
    inserted = 0
    bad_count = 0
    failed_batches = []
    consecutive_batch_failures = 0

    for batch_idx, start in enumerate(
        tqdm(range(0, len(pending), args.batch_size), desc="向量入库", unit="批"), 1
    ):
        batch = pending[start:start + args.batch_size]
        try:
            results, bad_items = embed_items(
                batch, start, embedding_model, args.per_request, logger
            )
            if results:
                vector_store._collection.upsert(
                    ids=[item[1] for item in results],
                    embeddings=[item[2] for item in results],
                    documents=[item[0].page_content for item in results],
                    metadatas=[item[0].metadata for item in results],
                )
            if bad_items:
                bad_count += len(bad_items)
                record_bad_ids(bad_ids_path, bad_items, logger)
                for doc, reason in bad_items:
                    logger.error("跳过 bad doc_id=%s：%s",
                                 doc.metadata.get("doc_id"), reason)
            inserted += len(results)
            consecutive_batch_failures = 0
            logger.info(
                "批次 %d/%d 完成：成功 %d 条，跳过 bad %d 条"
                "（累计成功 %d/%d，bad %d）",
                batch_idx, total_batches, len(results), len(bad_items),
                inserted, len(pending), bad_count,
            )
        except EmbeddingAbortError as exc:
            logger.error("连续失败达到阈值，安全退出：%s", exc)
            log_summary(logger, len(docs), len(existing_ids), len(pending),
                        inserted, bad_count, bad_ids_path, failed_batches,
                        embedding_model, time.time() - start_time, log_path)
            return 2
        except Exception as exc:
            failed_batches.append((start, start + len(batch)))
            consecutive_batch_failures += 1
            logger.error(
                "批次 %d/%d 失败（区间 %d-%d）：%s: %s",
                batch_idx, total_batches, start, start + len(batch),
                type(exc).__name__, exc,
            )
            if is_fatal_config_error(exc):
                logger.error("检测到不可恢复的配置/鉴权错误，安全退出；"
                             "已入库内容保留，修复后直接重跑即可续跑")
                log_summary(logger, len(docs), len(existing_ids), len(pending),
                            inserted, bad_count, bad_ids_path, failed_batches,
                            embedding_model, time.time() - start_time, log_path)
                return 2
            if consecutive_batch_failures >= MAX_CONSECUTIVE_FAILURES:
                logger.error(
                    "连续失败 %d 个批次，达到阈值，安全退出；"
                    "已入库内容保留，直接重跑即可续跑",
                    consecutive_batch_failures,
                )
                log_summary(logger, len(docs), len(existing_ids), len(pending),
                            inserted, bad_count, bad_ids_path, failed_batches,
                            embedding_model, time.time() - start_time, log_path)
                return 2

    log_summary(logger, len(docs), len(existing_ids), len(pending),
                inserted, bad_count, bad_ids_path, failed_batches,
                embedding_model, time.time() - start_time, log_path)
    if failed_batches:
        logger.warning("本次结束时有 %d 个批次失败，直接重跑即可续跑", len(failed_batches))
        return 1
    logger.info("本次任务完成：成功入库 %d 个分块，跳过 bad %d 条",
                inserted, bad_count)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
