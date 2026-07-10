# 企业级混合检索知识库系统（金融垂直领域 RAG）· 轻量化实现

基于《企业级混合检索知识库系统技术方案》的**轻量化部署模式**实现：**File System + Hash Index，无向量数据库**，单机即可运行，适配 1000 篇以内文档的中小规模场景。

## 一、技术栈

| 能力 | 选型 | 说明 |
|------|------|------|
| 大模型 | Qwen（DashScope OpenAI 兼容协议） | 问答生成、问句改写 |
| Embedding | text-embedding-v3 | DashScope 兼容协议 |
| Rerank | gte-rerank-v2 | DashScope 跨编码器重排（BGE-Reranker 等价能力） |
| 检索编排 | LangChain | 文档解析、切片、对话链路 |
| BM25 | rank_bm25 + jieba | 进程内实现，替代 ElasticSearch |
| 向量存储 | numpy 文件落盘 | 替代向量数据库 |
| 短期记忆 | Redis（进程内兜底） | 多轮上下文 Memory List |
| 长期记忆 | JSONL 文件 | 轻量化方案中替代 ES |
| 评估监控 | LangFuse | 全链路追踪 + 自动化评估 |
| API | FastAPI | 接入层 |

## 二、四大核心模块对应

1. **混合检索（3.1）**：[src/case_rag/retrieval/](src/case_rag/retrieval) — BM25 + Vector 双路召回 → 加权 RRF 融合 → gte-rerank 精排
2. **无向量库轻量化 RAG（3.2）**：[src/case_rag/indexing/](src/case_rag/indexing) — Hash Index + 文件向量 + 双模式自适应（按规模切换）
3. **分级记忆系统（3.3）**：[src/case_rag/memory/](src/case_rag/memory) — 短期 Redis（LRU）+ 长期 JSONL
4. **自动化评估流水线（3.4）**：[src/case_rag/eval/](src/case_rag/eval) — Golden Dataset + Hit Rate/MRR/准确率/幻觉率

## 三、安装

要求 Python 3.12 + [uv](https://docs.astral.sh/uv/)。

```bash
cd case-rag-project
uv sync                 # 安装依赖（自动创建 .venv）
```

## 四、配置

在项目根目录创建 `.env`（参考 `.env.example`）：

```env
OPENAI_API_KEY="your-dashscope-api-key"
OPENAI_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
OPENAI_DEFAULT_MODEL="qwen-max"
EMBEDDING_MODEL="text-embedding-v3"
RERANK_MODEL="gte-rerank-v2"

LANGFUSE_SECRET_KEY="sk-lf-xxx"
LANGFUSE_PUBLIC_KEY="pk-lf-xxx"
LANGFUSE_BASE_URL="https://jp.cloud.langfuse.com"

REDIS_URL="redis://localhost:6379/0"
```

> 未启动 Redis 时短期记忆自动降级为进程内兜底；未配置 LangFuse 时追踪降级为 no-op，均不阻断主流程。

## 五、快速开始

### 1. 文档入库

```bash
# 入库示例金融文档（保险条款、可转债研报、风控文档、投研方法论、基金条款）
uv run case-rag-ingest samples
```

### 2. 启动 API 服务

```bash
uv run case-rag-serve
# 访问 http://localhost:8000/docs
```

### 3. 问答

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"什么是雇主责任险？它与工伤保险有什么区别？","session_id":"s1"}'
```

### 4. 上传文档

```bash
curl -X POST http://localhost:8000/upload -F "files=@your.pdf"
```

### 5. 运行自动化评估

```bash
uv run case-rag-eval --limit 5
```

输出 Hit Rate、MRR、答案准确率（LLM 裁判）、幻觉率、平均延迟，并上报至 LangFuse。

## 六、目录结构

```
case-rag-project/
├── .env                       # 模型与 LangFuse 配置（不入库）
├── pyproject.toml
├── golden_dataset.json        # 评估基准数据集
├── samples/                   # 示例金融文档
├── data/                      # 运行时数据（上传/切片/索引/记忆）
└── src/case_rag/
    ├── config.py              # 配置
    ├── models.py              # 数据模型
    ├── parsing/               # DocParser 解析切片
    ├── indexing/              # Hash + BM25 + 文件向量索引
    ├── retrieval/             # 混合检索 + 融合 + 重排
    ├── memory/                # 分级记忆
    ├── llm/                   # Qwen + Embedding
    ├── chain/                 # RAG 链路编排
    ├── eval/                  # 评估流水线
    ├── observability/         # LangFuse
    ├── api/                   # FastAPI
    └── cli/                   # 命令行
```

## 七、轻量化 vs 企业级

本实现为**轻量化部署模式**（文档 6.1.1）：无 ES、无向量库，BM25/向量均进程内/文件落盘。当文档规模超过 1000 篇时，可按文档 3.2.2 第 4 点平滑切换至 ES + 向量库的企业级集群模式（检索层抽象已就位，替换 `indexing/` 实现即可）。
