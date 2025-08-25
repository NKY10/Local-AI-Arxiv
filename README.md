# Local-AI-arixv

一个面向本地的 arXiv 论文抓取、主题判别与摘要生成、向量化入库与检索的轻量系统：
- 抓取当天 cs.AI 分区新论文
- 通过可配置主题关键词（PAPER_THEME）与多供应商 LLM 自动判别是否相关并生成中文摘要与关键词
- 使用 LanceDB 存储数据与向量，支持向量检索、关键词检索与混合检索
- 提供 Gradio 可视化检索界面、FastAPI 检索接口以及 MCP 工具服务

---

## 功能
- 数据抓取：从 arXiv cs.AI/list/new 抓取论文标题、PDF 链接与摘要
- 主题判别与摘要：基于 LLM 返回结构化 JSON，筛选与指定主题相关论文，写入 summary 与 keywords（LLM采用硅基流动的Qwen3-8B，因为~~免费~~）
- 向量化存储：LanceDB 自动基于 summary 生成向量，支持相似度检索
- 稀疏检索：基于 BM25 的稀疏向量检索，支持中英文分词
- 检索界面：Gradio UI 支持向量/关键词/混合检索（向量+BM25），日期过滤与 top_k 控制
- HTTP 检索接口：FastAPI 风格 /retrieval 端点，可接入dify
- MCP 工具：提供本地语义检索工具，便于在支持 MCP 的客户端中使用

---

## 目录结构
```
./
├── config/                  # 配置封装（环境变量读取、默认值）
├── db/                      # 数据库与检索逻辑（LanceDB）
├── llm/                     # LLM 客户端与摘要判定逻辑
├── scraping/                # arXiv 抓取器
├── main.py                  # Gradio UI 入口
├── connectDify.py           # FastAPI 检索接口（/retrieval）
├── mcp_server.py            # MCP 工具服务
├── arxivDB/                 # 本地 LanceDB 数据目录（首次运行自动创建）
├── arxivDB.zip              # 可选：预构建数据库压缩包
├── .env                     # 可选：环境变量（开发机本地）
└── README.md
```

---

## 核心模块说明
- 配置：config/config.py 使用 dataclass 封装所有配置项，默认从 .env 中读取
- 抓取：scraping/get_today_papers.py 抓取 cs.AI 当日新论文
- LLM 判定与摘要：llm/summary.py 使用多个来源（SiliconFlow / ZhipuAI / ModelScope）择优调用
  - 可配置主题 PAPER_THEME（默认：大语言模型）
  - 仅当 judgement == 'Y' 时，写入 summary/keywords/date
- 数据库存取：db/arxiv_db.py
  - Pydantic 模型 Arxiv，summary 作为向量来源字段，LanceDB 自动生成向量
  - 支持向量检索、关键词检索、混合检索与日期过滤
- Gradio UI：main.py 提供查询界面与“爬取今日论文”按钮
- FastAPI：connectDify.py 暴露 /retrieval POST 接口（向量检索），可以作为dify的外部知识库
- MCP：mcp_server.py 暴露名为 search_local_paper_datavase 的工具，支持语义检索

---

## 运行方式
#### 基于 Gradio 界面

```bash
python main.py
```
- 浏览器访问默认端口（Gradio 默认 7860）。
- 页面功能：
  - 输入框支持中文/英文关键词；“检索方式”可切换“向量/关键词/混合”
  - 关键词检索的输入是用逗号分隔的一组词，其他两种方法的输入随意
  - 首次采用bm25检索较慢，需要索引
  - 分词器只设置了jieba，如需高质量分词，需要自己训练，实测qwen2.5与jieba的效果差不多
  - 可设置 top_k 与日期范围
  - “爬取今日论文”会抓取当天 cs.AI 新论文，判别后写入数据库并刷新结果

![example](.asset/example.png)

#### 接入dify

```bash
uvicorn connectDify:app --reload --host 0.0.0.0 --port 8000
```
![example](.asset/dify_config.png)

![example](.asset/dify-example.png)

这里提供一个在dify中使用的示例workflow，[deeparxiv.yml](./deeparxiv.yml)



#### 作为 MCP 工具接入自己的智能体

基于fastmcp构建

```bash
python mcp_server.py
```
- 工具名：search_local_paper_datavase
- 入参：search, start_date, end_date, top_k（默认 3）
- 返回：JSON 字符串（title 与 abstract 列表）

---

## 数据库说明（LanceDB）
- 首次运行会自动在 DB_URI 指定位置创建表 arxiv
- 数据字段：title, pdf_link, abstract, keywords, summary, vector, date
- 向量相似度：余弦相似度（内部使用 1 - cosine distance）
- 关键词检索：基于 SQL where summary/abstract LIKE
- 数据采集自arxiv中cs.AI，2025.02～2025.08期间大模型相关的论文（不一定全）
- 数据库链接: https://pan.baidu.com/s/197Nl3-G7niLcaHLhXQ0gzA?pwd=hajc 提取码: hajc

