import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

# Fetch the HTML content of the arXiv news page

def get_today_papers():
    ''' 获取今日的论文信息  '''
    url = 'https://arxiv.org/list/cs.AI/new'
    #url = 'https://arxiv.org/list/cs.AI/recent?skip=0&show=2000'
    response = requests.get(url)
    html_content = response.text
    # print(html_content)
    # Parse the HTML content
    soup = BeautifulSoup(html_content, 'html.parser')

    # Find all <dt> and <dd> tags
    dt_tags = soup.find_all('dt')
    dd_tags = soup.find_all('dd')
    # Iterate through the <dt> and <dd> tags alternately
    papers = []
    for dt, dd in tqdm(zip(dt_tags, dd_tags)):
        try:
            # Extract PDF link
            pdf_link = None
            a_tags = dt.find_all('a', id=lambda x: x and x.startswith('pdf-'))
            if a_tags:
                pdf_link = 'https://arxiv.org' + a_tags[0]['href']
            # Extract paper title
            title = None
            title_div = dd.find('div', class_='list-title mathjax')
            if title_div:
                # Remove the "Title:" descriptor and get the actual title
                title = title_div.text.replace('Title:', '').strip()
            
            # Extract abstract
            abstract = None
            p_tag = dd.find('p', class_='mathjax')
            if p_tag:
                abstract = p_tag.text.strip()
            else:
                article_url = pdf_link.replace("pdf","abs")
                abstract_web = requests.get(article_url).text
                #print(article_url)
                tsoup = BeautifulSoup(abstract_web, 'html.parser')
                abstract = tsoup.find('blockquote', class_='abstract mathjax').text.replace('Abstract:', '').strip()
            #print(title,pdf_link,abstract)
            if title and pdf_link and abstract:
                #print(title,pdf_link,abstract)
                papers.append({
                    'title': title,
                    'pdf_link': pdf_link,
                    'abstract': abstract
                })
        except:
            continue
    print(len(papers))  
    return papers
    
