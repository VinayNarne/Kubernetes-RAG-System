import asyncio
import aiohttp
from bs4 import BeautifulSoup
import xml.etree.ElementTree as ET
import json
import os
from markdownify import markdownify as md

SITEMAP_URL = "https://kubernetes.io/sitemap.xml"
MAX_PAGES = 5000
CONCURRENCY_LIMIT = 50
PROGRESS_FILE = "scrape_progress.json"
OUTPUT_FILE = "scraped_docs.jsonl"

async def fetch_sitemap():
    print(f"Fetching sitemap from {SITEMAP_URL}...")
    headers = {'User-Agent': 'Mozilla/5.0'}
    
    async with aiohttp.ClientSession() as session:
        async with session.get(SITEMAP_URL, headers=headers) as response:
            sitemap_content = await response.read()
        
        urls = []
        root = ET.fromstring(sitemap_content)
        namespace = {'ns': 'http://www.sitemaps.org/schemas/sitemap/0.9'}
        
        if root.tag.endswith('sitemapindex'):
            print("Sitemap is an index, fetching sub-sitemaps...")
            for sitemap_elem in root.findall('ns:sitemap/ns:loc', namespace):
                sub_url = sitemap_elem.text
                print(f"Fetching sub-sitemap: {sub_url}")
                async with session.get(sub_url, headers=headers) as sub_res:
                    sub_content = await sub_res.read()
                    sub_root = ET.fromstring(sub_content)
                    for url_elem in sub_root.findall('ns:url/ns:loc', namespace):
                        url = url_elem.text
                        if url and "kubernetes.io/docs/" in url:
                            urls.append(url)
        else:
            for url_elem in root.findall('ns:url/ns:loc', namespace):
                url = url_elem.text
                if url and "kubernetes.io/docs/" in url:
                    urls.append(url)
        
    print(f"Discovered {len(urls)} URLs. Limiting to {MAX_PAGES}...")
    return urls[:MAX_PAGES]

def clean_html_to_markdown(html_content):
    soup = BeautifulSoup(html_content, 'html.parser')
    
    main_content = soup.find('main')
    if not main_content:
        main_content = soup.find('div', class_='td-content')
    if not main_content:
        main_content = soup.body
        
    if not main_content:
        return "", ""
        
    title_str = ""
    h1 = main_content.find('h1')
    if h1:
        title_str = h1.get_text(strip=True)
    elif soup.title:
        title_str = soup.title.get_text(strip=True)
        
    for unwanted in main_content.find_all(['header', 'footer', 'nav', 'script', 'style', 'head', 'iframe', 'noscript', 'aside']):
        unwanted.decompose()
        
    markdown_content = md(str(main_content), heading_style="ATX")
    markdown_content = "\n".join([line for line in markdown_content.splitlines() if line.strip() != ""])
    
    return title_str, markdown_content

async def process_url(session, url, semaphore, processed_urls, out_f, context):
    async with semaphore:
        try:
            await asyncio.sleep(0.1) # Basic rate limiting
            headers = {'User-Agent': 'Mozilla/5.0'}
            async with session.get(url, headers=headers, timeout=15) as response:
                if response.status == 200:
                    html = await response.text()
                    title, markdown = clean_html_to_markdown(html)
                    result = {"url": url, "title": title, "content": markdown}
                    
                    if result["content"].strip():
                        out_f.write(json.dumps(result, ensure_ascii=False) + '\n')
                        
                    processed_urls.add(url)
                    context['completed'] += 1
                    
                    if context['completed'] % 100 == 0:
                        print(f"Processed {context['completed']} newly fetched URLs...")
                        with open(PROGRESS_FILE, 'w') as f:
                            json.dump({"processed_urls": list(processed_urls)}, f)
                            
                else:
                    print(f"Failed to fetch {url}: Status {response.status}")
        except Exception as e:
            print(f"Error fetching {url}: {e}")

async def main():
    processed_urls = set()
    if os.path.exists(PROGRESS_FILE):
        try:
            with open(PROGRESS_FILE, 'r') as f:
                progress = json.load(f)
                processed_urls = set(progress.get("processed_urls", []))
                print(f"Resuming: {len(processed_urls)} URLs already processed.")
        except Exception as e:
            print(f"Error loading progress file: {e}")

    try:
        all_urls = await fetch_sitemap()
    except Exception as e:
        print(f"Error fetching sitemap: {e}")
        return

    urls_to_process = [u for u in all_urls if u not in processed_urls]
    print(f"URLs remaining to process: {len(urls_to_process)}")
    
    if not urls_to_process:
        print("Scraping already complete!")
        return

    semaphore = asyncio.Semaphore(CONCURRENCY_LIMIT)
    context = {'completed': 0}
    
    with open(OUTPUT_FILE, 'a', encoding='utf-8') as out_f:
        async with aiohttp.ClientSession() as session:
            tasks = [asyncio.create_task(process_url(session, url, semaphore, processed_urls, out_f, context)) 
                     for url in urls_to_process]
            await asyncio.gather(*tasks)

    with open(PROGRESS_FILE, 'w') as f:
        json.dump({"processed_urls": list(processed_urls)}, f)
        
    print(f"Scraping completed! Results appended to {OUTPUT_FILE}")

if __name__ == "__main__":
    import sys
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())
