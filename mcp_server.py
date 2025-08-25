import json
from datetime import datetime
from mcp.server.fastmcp import FastMCP
from db.arxiv_db import arxivSql
from config.config import settings

mdb = arxivSql(db_uri=settings.DB_URI)
print("ok")
mdb.connect(table_name="arxiv")
server = FastMCP("search_local_paper_datavase",port="3006")  # 创建一个FastMCP实例


@server.tool()
async def search_local_by_semantics(search,start_date=None,end_date=None,top_k:int=3):
    '''从本地arxiv数据库中用语义论文
    参数：
        search:查询语句，str类型
        top_k:检索结果数量，默认为5
    返回：
        检索结果，格式为json
    '''
    ret =  mdb.search_by_vector(search,start_date, end_date, top_k)
    ret = ret[['title','abstract']].to_json(orient = "records",force_ascii=False)
    return ret 

if __name__ == "__main__":
    server.run(transport="sse")