import json
from datetime import datetime
from langchain_openai import ChatOpenAI
from concurrent.futures import ThreadPoolExecutor
import os
import logging
from config.config import settings
paper_theme = settings.PAPER_THEME


def _build_llm(model: str, key_env: str, base_url: str, temperature: float = 0):
    api_key = os.getenv(key_env)
    if not api_key:
        logging.warning(f"ENV {key_env} not set; {model} will be unavailable.")
        return None
    try:
        return ChatOpenAI(
            temperature=temperature,
            model=model,
            openai_api_key=api_key,
            openai_api_base=base_url,
        )
    except Exception as e:
        logging.error(f"Failed to initialize {model}: {e}")
        return None


from config import config
from config.config import settings

zpllm = _build_llm(
    model="glm-4-flash",
    key_env="ZHIPUAI_API_KEY",
    base_url=settings.ZHIPUAI_BASE_URL,
    temperature=0,
)
msllm = _build_llm(
    model="deepseek-ai/DeepSeek-V3-0324",
    key_env="MODELSCOPE_API_KEY",
    base_url=settings.MODELSCOPE_BASE_URL,
    temperature=0,
)
sfllm = _build_llm(
    model="Qwen/Qwen3-8B",
    key_env="SILICONFLOW_API_KEY",
    base_url=settings.SILICONFLOW_BASE_URL,
    temperature=0,
)

prompt = '''
任务：根据文章摘要判断是否为【{paper_theme}】相关的文章，不要说为什么。
如果是，judgement为Y,用中文总结【摘要】及其【创新方向】,并给出3个具有代表性的【关键词】（关键词不要写大语言模型、AI这类基础词】）。
如果不是,否则为N。只返回{{"judgement":"","summary":"",keywords":[]}}。
文章摘要：{abstract} \\no_think'''

def _pick_llm():
    # 优先选择可用的模型
    for llm in (sfllm, zpllm, msllm):
        if llm is not None:
            return llm
    logging.error("No available LLM clients. Please set environment variables: SILICONFLOW_API_KEY/ZHIPUAI_API_KEY/MODELSCOPE_API_KEY")
    return None


def judge_paper(paper_dict):
    # 不符合格式则循环调用
    llm = _pick_llm()
    if llm is None:
        return None
    try:
        ret = llm.invoke(prompt.format(paper_theme=paper_theme,abstract=paper_dict['abstract'])).content
        print("llm ok")
    except Exception as e:
        logging.error(f"LLM invoke failed: {e}")
        return None
    try:
        ret = json.loads(ret)
        if ret.get('judgement') == 'Y':
            paper_dict['summary'] = ret.get('summary', '')
            paper_dict['keywords'] = ret.get('keywords', [])
            paper_dict['date'] = datetime.today().strftime('%Y-%m-%d')
            return paper_dict
        else:
            return None
    except Exception as e:
        logging.warning(f"Parse LLM response failed: {e}")
        return None


# 多线程

def multi_thread(paper_list):
    with ThreadPoolExecutor(max_workers=10) as executor:
        results = executor.map(judge_paper, paper_list)
    return list(filter(None, results))



def do_summary(datas):
    # 执行多线程，结果写入json文件
    llm_papers = multi_thread(datas)
    print(f"{len(llm_papers)} papers are judged as relevant")
    return llm_papers

