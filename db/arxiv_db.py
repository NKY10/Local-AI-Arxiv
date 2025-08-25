import lancedb
from lancedb.pydantic import LanceModel,Vector
import pandas as pd
import pyarrow as pa
from datetime import datetime
from lancedb.embeddings import get_registry
from config.config import settings
import numpy as np
from rank_bm25 import BM25Okapi
import jieba
import re
from typing import List, Tuple

embed = get_registry().get(settings.LANCEDB_EMBED_PROVIDER).create(name=settings.LANCEDB_EMBED_MODEL)

class Arxiv(LanceModel):  
    title: str  
    pdf_link: str
    abstract: str
    keywords: list[str]
    summary: str = embed.SourceField()
    vector: Vector(embed.ndims()) = embed.VectorField()
    date: str


class arxivSql:
    def __init__(self, db_uri="arxivDB"):
        '''
            连接到lancedb
        '''
        self.db = lancedb.connect(uri=db_uri)
        self.table = None
        self.fts_flag = False
        self.bm25_index = None
        self.bm25_corpus = None
        self.bm25_docs = None
    def _set_table(self, table_name: str):
        ''' 
            设置表名,一般不需要调用
        '''
        self.table_name = table_name
    def connect(self,table_name:str = "arxiv"):
        '''
            连接到table
            table_name: str, 表名
        '''
        self._set_table(table_name)
        self.table = self.db.create_table(self.table_name,schema=Arxiv,exist_ok=True)
    
    def _preprocess_text(self, text: str) -> List[str]:
        '''
        文本预处理：分词、去停用词、小写化
        '''
        if not text:
            return []
        
        # 移除特殊字符，保留字母数字和中文
        text = re.sub(r'[^\w\s\u4e00-\u9fff]', ' ', text.lower())
        
        # 英文按空格分词，中文用jieba分词
        if re.search(r'[\u4e00-\u9fff]', text):
            # 包含中文，使用jieba分词
            tokens = list(jieba.cut(text))
        else:
            # 纯英文，按空格分词
            tokens = text.split()
        
        # 过滤长度小于2的词
        tokens = [token.strip() for token in tokens if len(token.strip()) >= 2]
        return tokens
    
    def _build_bm25_index(self):
        '''
        构建BM25索引
        '''
        if self.table is None:
            self.connect()
        
        # 获取所有文档
        df = self.table.to_pandas()
        if df.empty:
            return
        
        # 预处理文档：合并summary和abstract
        self.bm25_docs = []
        corpus = []
        
        for _, row in df.iterrows():
            # 合并summary和abstract作为检索文本
            doc_text = f"{row.get('summary', '')} {row.get('abstract', '')}"
            tokens = self._preprocess_text(doc_text)
            corpus.append(tokens)
            self.bm25_docs.append(row)
        
        if corpus:
            self.bm25_index = BM25Okapi(corpus)
            self.bm25_corpus = corpus
            print(f"BM25 index built with {len(corpus)} documents")
    
    def creat_fts(self):
        '''
        创建BM25索引替代FTS
        '''
        if not self.fts_flag:
            self._build_bm25_index()
            self.fts_flag = True
    
    def insert_daily_papers(self, data: list):
        '''
            插入数据
            data: list, 数据列表，每个数据是字典
            return: None
        '''
        if self.table is None:
            self.connect()
        print("data is adding")
        self.table.add(data)
        
        # 重建BM25索引以包含新数据
        if self.bm25_index is not None:
            print("Rebuilding BM25 index with new data...")
            self._build_bm25_index()
    
    def check_available_with_title(self, title: str):
        '''根据论文标题判断是否有该论文
        return:
            bool
        '''
        if self.table is None:
            self.connect()
        title = title.replace("'", "''")
        return len(self.table.search().where(f"title == '{title}'").to_pandas()) != 0
    
    def search_by_vector(self, query: str, start_date: str, end_date: str, top_k = 10,score_threshold = 0.5):
        '''
            根据向量检索
            query: str, 查询语句
            start_date: str, 开始日期
            end_date: str, 结束日期
            top_k: int, 返回数量
            score_threshold:  float, 评分阈值
            return: pandas.DataFrame
        '''
        # 转换关系: 余弦相似度 = 1 - 余弦距离。所以如果您想要相似度 > 0.5，需要设置 upper_bound(0.5)。
        
        
        if self.table is None:
            self.connect()
        time_query = ""
        if start_date:
            time_query += f"(date >= '{start_date}')"
        if end_date:
            if time_query:
                time_query += " AND "
            time_query += f"(date <= '{end_date}')"
        #print(time_query)
        
        search_builder = self.table.search(query).distance_type("cosine").distance_range(lower_bound=None, upper_bound=1-score_threshold)
        
        
        if time_query == "":
            ret = search_builder.limit(top_k).to_pandas()
        else:
            ret = search_builder.where(time_query).limit(top_k).to_pandas()
        ret['similarity'] = 1 - ret['_distance']
        return ret

    def search_by_date(self, start_date: str, end_date: str):
        '''
            根据日期检索
            start_date: str, 开始日期
            end_date: str, 结束日期
            return: pandas.DataFrame
        '''
        if self.table is None:
            self.connect()
        if start_date and end_date:
            #print(f"(date >= '{start_date}') AND (date <= '{end_date}')")
            ret = self.table.search().where(f"(date >= '{start_date}') AND (date <= '{end_date}')",prefilter=True).to_pandas()
        else:
            ret = self.table.to_pandas()       
        return ret
        
    def search_by_words(self, words: list, start_date: str, end_date: str ,top_k: int = 5):
        '''
            根据关键词检索
            words: list, 关键词列表，传入参数的时候已经分割好了
            start_date: str, 开始日期
            end_date: str, 结束日期
            top_k: int, 返回数量
            return: pandas.DataFrame
        '''
        if self.table is None:
            self.connect()
        query = ""
        if start_date:
            query += f"(date >= '{start_date}') AND"
        if end_date:
            query += f"(date <= '{end_date}') AND"
        word_query =  " OR ".join([f"summary LIKE '%{word}%' OR abstract LIKE '%{word}%'" for word in words])
        query += f"({word_query})"
        #print(query)
        ret = self.table.search().where(query).limit(top_k).to_pandas()
        return ret
    
    def search_by_bm25(self, query: str, start_date: str, end_date: str, top_k: int = 5) -> pd.DataFrame:
        '''
        基于BM25的稀疏向量检索
        query: str, 查询语句
        start_date: str, 开始日期（可选）
        end_date: str, 截止日期（可选）
        top_k: int, 返回数量
        return: pandas.DataFrame
        '''
        if self.table is None:
            self.connect()
        
        # 确保BM25索引已构建
        if self.bm25_index is None:
            self._build_bm25_index()
        
        if self.bm25_index is None or not self.bm25_docs:
            return pd.DataFrame()
        
        # 预处理查询
        query_tokens = self._preprocess_text(query)
        if not query_tokens:
            return pd.DataFrame()
        
        # BM25检索
        scores = self.bm25_index.get_scores(query_tokens)
        
        # 获取top_k结果
        top_indices = np.argsort(scores)[::-1][:top_k * 3]  # 取更多候选，后续过滤
        
        results = []
        for idx in top_indices:
            if idx < len(self.bm25_docs):
                doc = self.bm25_docs[idx]
                doc_dict = doc.to_dict() if hasattr(doc, 'to_dict') else dict(doc)
                doc_dict['bm25_score'] = float(scores[idx])
                
                # 日期过滤
                doc_date = doc_dict.get('date', '')
                if start_date and doc_date < start_date:
                    continue
                if end_date and doc_date > end_date:
                    continue
                
                results.append(doc_dict)
                
                if len(results) >= top_k:
                    break
        
        return pd.DataFrame(results)

    def hybird_search(self, query: str, start_date: str, end_date: str, top_k: int = 5):
        '''
            混合检索（向量 + BM25），保持与现有 main.py 调用兼容
            query: str, 查询语句
            start_date: str, 开始日期（可选）
            end_date: str, 截止日期（可选）
            top_k: int, 返回数量
            return: pandas.DataFrame
        '''
        if self.table is None:
            self.connect()
        
        # 确保BM25索引已构建
        self.creat_fts()
        
        # 向量检索结果
        vector_results = self.search_by_vector(
            query=query,
            start_date=start_date,
            end_date=end_date,
            top_k=top_k * 2,  # 获取更多候选
            score_threshold=0.3  # 降低阈值获取更多候选
        )
        
        # BM25检索结果
        bm25_results = self.search_by_bm25(
            query=query,
            start_date=start_date,
            end_date=end_date,
            top_k=top_k * 2  # 获取更多候选
        )
        
        # 结果融合：RRF (Reciprocal Rank Fusion)
        return self._fuse_results(vector_results, bm25_results, top_k)
    
    def _fuse_results(self, vector_results: pd.DataFrame, bm25_results: pd.DataFrame, top_k: int) -> pd.DataFrame:
        '''
        使用RRF算法融合向量检索和BM25检索结果
        '''
        if vector_results.empty and bm25_results.empty:
            return pd.DataFrame()
        
        # 收集所有文档，使用title作为唯一标识
        doc_scores = {}
        k = 60  # RRF参数
        
        # 处理向量检索结果
        for rank, (_, row) in enumerate(vector_results.iterrows()):
            title = row['title']
            rrf_score = 1.0 / (k + rank + 1)
            if title not in doc_scores:
                doc_scores[title] = {'doc': row, 'vector_score': 0, 'bm25_score': 0, 'rrf_score': 0}
            doc_scores[title]['vector_score'] = row.get('similarity', 0)
            doc_scores[title]['rrf_score'] += rrf_score
        
        # 处理BM25检索结果
        for rank, (_, row) in enumerate(bm25_results.iterrows()):
            title = row['title']
            rrf_score = 1.0 / (k + rank + 1)
            if title not in doc_scores:
                doc_scores[title] = {'doc': row, 'vector_score': 0, 'bm25_score': 0, 'rrf_score': 0}
            doc_scores[title]['bm25_score'] = row.get('bm25_score', 0)
            doc_scores[title]['rrf_score'] += rrf_score
        
        # 按RRF分数排序
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1]['rrf_score'], reverse=True)
        
        # 构建最终结果
        final_results = []
        for title, score_info in sorted_docs[:top_k]:
            doc = score_info['doc'].copy()
            doc['hybrid_score'] = score_info['rrf_score']
            doc['vector_score'] = score_info['vector_score']
            doc['bm25_score'] = score_info['bm25_score']
            final_results.append(doc)
        
        return pd.DataFrame(final_results)

