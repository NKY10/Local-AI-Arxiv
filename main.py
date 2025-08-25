import gradio as gr
import datetime
from db.arxiv_db import arxivSql
from scraping.get_today_papers import get_today_papers
from llm.summary import do_summary
from config.config import settings

mdb = arxivSql(db_uri=settings.DB_URI)
mdb.connect(table_name="arxiv")


def show_date_range_papers(start_date, end_date):
    '''显示指定日期范围的论文'''
    return format_show(mdb.search_by_date(start_date,end_date))

# 获取每日论文的函数
def fetch_daily_papers():
    # 获取每日论文
    print("获取每日论文...")
    papers = get_today_papers()
    # 根据title判断是否已经存在
    tpapers = [tmp for tmp in papers if mdb.check_available_with_title(tmp["title"]) == False]
    print(len(tpapers))
    papers = do_summary(tpapers)    # 获取摘要
    if len(papers) > 0:
        mdb.insert_daily_papers(papers) # 插入到数据库
    today = datetime.date.today().strftime("%Y-%m-%d")
    return show_date_range_papers(today, today) # 显示今日论文


def format_keywords(keywords_list):
    """将关键词列表转换为HTML换行格式"""
    return "<br>".join([f"• {kw}" for kw in keywords_list[:3]])  # 最多显示3个关键词


def format_show(datas):
    """格式化显示内容，添加序号列"""
    # 复制原始数据并添加序号列
    display_df = datas[['title', 'pdf_link', 'keywords', 'summary']].copy()
    # 格式化标题为链接
    display_df['title'] = display_df.apply(
        lambda r: f"<a href='{r.pdf_link}' target='_blank' style='color: #2196F3;'>{r.title}</a>",
        axis=1
    )
    # 格式化关键词（最多显示3个）
    display_df['keywords'] = display_df['keywords'].apply(lambda x: "<br>".join([f"• {kw}" for kw in x[:3]]))
    # 处理长文本自动换行
    #display_df['summary'] = display_df['summary'].str.wrap(100).str.replace('\n', '<br>')
    return display_df[['title', 'keywords', 'summary']]


def search_papers(search_text, search_type, start_date, end_date,top_k):
    """检索论文并返回结果"""
    start_date = start_date.strftime("%Y-%m-%d") if start_date else None
    end_date = end_date.strftime("%Y-%m-%d")    if end_date else None
    if search_text == "":
        return format_show(mdb.search_by_date(start_date, end_date))
    if search_type == "关键词检索":
        search_text = search_text.replace("，",",").split(",")
        ret = mdb.search_by_words(search_text, start_date, end_date, top_k)
    elif search_type == "向量检索":
        ret = mdb.search_by_vector(search_text, start_date, end_date, top_k)
    elif search_type == "混合检索":
        ret = mdb.hybird_search(search_text, start_date, end_date, top_k)
    else:
        raise ValueError("Invalid search type")
    display_df = ret.copy()
    return format_show(display_df)


# 创建 Gradio 界面
with gr.Blocks( theme=gr.themes.Default(font="宋体" )) as gui:
    gr.Markdown("# Arxiv Research") 
    with gr.Row():
        search_box = gr.Textbox(label="搜索框", placeholder="输入关键词,用逗号隔开。",min_width=800)
        with gr.Column():
            search_button = gr.Button("🔍检索相关论文🔍",min_width=100)
            fetch_button = gr.Button("🛫爬取今日论文🛫",min_width=100)

    with gr.Row():
        search_type = gr.Dropdown(
            choices=["向量检索", "关键词检索","混合检索"],
            label="检索方式",
            value="向量检索",
            multiselect=False,  # 设置为单选
        )
        # top_k选择
        top_k = gr.Slider(minimum=1, maximum=200, step=1, label="top_k", value=50)
        # 日期选择器
        start_date = gr.DateTime(label="起始日期",type="datetime",include_time=False)
        end_date = gr.DateTime(label="截止日期",type="datetime",include_time=False)


    with gr.Row():
        # 初始化数据
        today = datetime.date.today().strftime("%Y-%m-%d")
        sample_data = show_date_range_papers(today, today) # 显示今日论文
        data_table = gr.Dataframe(
            headers=["论文标题", "关键词", "总结"],
            datatype=["html", "html", "str"],
            column_widths=[200, 200, 600],  # 设置列宽
            value=sample_data,
            elem_id="results-table",
            max_height = 800,
            show_copy_button=True,
            show_row_numbers=True,
            show_search=True,
            wrap=True  # 自动换行
        )
    
    # 绑定按钮事件
    fetch_button.click(fetch_daily_papers, outputs=data_table)
    search_button.click(
        search_papers,
        inputs=[search_box, search_type,start_date,end_date,top_k],
        outputs=data_table
    )





gui.launch(server_name=settings.GRADIO_SERVER_NAME, share=False)   # share=True 分享公网链接
