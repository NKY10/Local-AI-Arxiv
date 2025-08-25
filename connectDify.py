from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict, Optional
from enum import Enum
from db.arxiv_db import arxivSql
from config.config import settings


db = arxivSql(db_uri=settings.DB_URI)
db.connect(table_name="arxiv")


# uvicorn fast_db_api:app --reload --host '0.0.0.0'

app = FastAPI()

# 定义请求体模型
class ComparisonOperator(str, Enum):
    contains = "contains"
    not_contains = "not contains"
    start_with = "start with"
    end_with = "end with"
    is_ = "is"
    is_not = "is not"
    empty = "empty"
    not_empty = "not empty"
    equal = "="
    not_equal = "≠"
    greater_than = ">"
    less_than = "<"
    greater_or_equal = "≥"
    less_or_equal = "≤"
    before = "before"
    after = "after"


class Condition(BaseModel):
    name: List[str]
    comparison_operator: ComparisonOperator
    value: Optional[str]


class MetadataCondition(BaseModel):
    logical_operator: Optional[str] = "and"
    conditions: List[Condition]


class RetrievalSetting(BaseModel):
    top_k: int
    score_threshold: float


class QueryBody(BaseModel):
    knowledge_id: str
    query: str
    retrieval_setting: RetrievalSetting
    metadata_condition: Optional[MetadataCondition]


# 定义响应模型
class Metadata(BaseModel):
    additional_properties: Dict[str, str]


class Record(BaseModel):
    content: str
    score: float
    title: str
    metadata: Optional[Metadata]


class SuccessResponse(BaseModel):
    records: List[Record]


# 对外的知识库接口
@app.post("/retrieval")
async def retrieve_knowledge(query_body: QueryBody):
    query = query_body.query
    top_k = query_body.retrieval_setting.top_k
    score_threshold = query_body.retrieval_setting.score_threshold

    results = db.search_by_vector(
        query=query,
        start_date=None,
        end_date=None,
        score_threshold=score_threshold,  # 阈值分数
        top_k=top_k,
    )
    results = results.to_dict()

    records = []
    for i in range(len(results['title'])):
        tmp_record = Record(
            content=results['abstract'][i],
            score=results['similarity'][i],
            title=results['title'][i],
            metadata=Metadata(additional_properties={"category": "arxiv", "tag": "AI"}),
        )
        records.append(tmp_record)

    return SuccessResponse(records=records)