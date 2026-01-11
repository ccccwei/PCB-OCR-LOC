"""
立创商城(LCSC)芯片图片爬虫 - 网络拦截版
使用 Playwright 网络监听 + 自动滚动获取高清芯片实拍图

使用前安装:
    pip install playwright requests
    playwright install chromium
"""

import os
import re
import time
import requests
from pathlib import Path
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright


class LCSCScraper:
    def __init__(self, output_dir="lcsc_images", headless=False):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.headless = headless
        self.downloaded_urls = set()
        self.image_urls = set()  # 存储拦截到的图片链接

    def transform_to_hd(self, url):
        """
        核心逻辑：把任意尺寸的图强转为 900x900 高清图
        路径通常包含: /images/lcsc/96x96/ 或 /images/lcsc/
        """
        # 使用正则匹配常见的尺寸格式像 88x88, 200x200 等，替换为 900x900
        new_url = re.sub(r'/\d{2,4}x\d{2,4}/', '/900x900/', url)
        return new_url

    def download_image(self, url):
        """下载单张图片"""
        # 排除非 lcsc 域名的图片（比如 google analytics, 图标等）
        if "lcsc.com" not in url or "assets" not in url:
            return
        
        # 转换为高清图 URL
        hd_url = self.transform_to_hd(url)
        
        if hd_url in self.downloaded_urls:
            return
        
        try:
            parsed = urlparse(hd_url)
            filename = os.path.basename(parsed.path)
            
            # 过滤掉非图片文件
            if not filename.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
                return
            
            filepath = self.output_dir / filename
            
            # 如果文件已存在则跳过
            if filepath.exists():
                print(f"[-] 跳过已存在: {filename}")
                self.downloaded_urls.add(hd_url)
                return

            print(f"检测到图片: {filename} -> 正在尝试下载高清版...")
            
            headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
            resp = requests.get(hd_url, headers=headers, timeout=10)
            
            if resp.status_code == 200:
                with open(filepath, 'wb') as f:
                    f.write(resp.content)
                print(f"✅ 成功保存: {filename}")
                self.downloaded_urls.add(hd_url)
            else:
                # 900x900 不存在时，尝试下载原始链接
                if hd_url != url:
                    resp = requests.get(url, headers=headers, timeout=10)
                    if resp.status_code == 200:
                        with open(filepath, 'wb') as f:
                            f.write(resp.content)
                        print(f"✅ 成功保存(原图): {filename}")
                        self.downloaded_urls.add(url)
                
        except Exception as e:
            pass

    def handle_response(self, response):
        """
        核心拦截逻辑：监听浏览器收到的所有响应
        如果是搜索接口的响应，就解析 JSON 提取图片链接
        """
        content_type = response.headers.get("content-type", "")
        
        # 拦截 JSON 响应，尝试提取产品图片
        if "application/json" in content_type:
            try:
                data = response.json()
                products = []
                
                # 结构 A: 直接在 result list 里
                if "result" in data and isinstance(data["result"], list):
                    products = data["result"]
                # 结构 B: dataList
                elif "dataList" in data:
                    products = data["dataList"]
                # 结构 C: result -> data -> list (常见)
                elif "result" in data and isinstance(data["result"], dict):
                    if "data" in data["result"]:
                        products = data["result"].get("data", [])
                    elif "products" in data["result"]:
                        products = data["result"].get("products", [])

                # 提取图片 URL
                count = 0
                for prod in products:
                    if not isinstance(prod, dict):
                        continue
                    # 尝试多种可能的字段名
                    img_url = (prod.get("imgUrl") or prod.get("productImage") or 
                              prod.get("bigImage") or prod.get("smallImage") or
                              prod.get("CoverImage") or prod.get("image"))
                    
                    if img_url:
                        if img_url.startswith("//"):
                            img_url = "https:" + img_url
                        self.image_urls.add(img_url)
                        count += 1
                
                if count > 0:
                    print(f"⚡ 拦截到 API 数据包，提取到 {count} 张新图片链接")

            except Exception:
                pass

    def check_image_response(self, response):
        """回调函数：处理每一个图片类型的网络响应"""
        resource_type = response.request.resource_type
        url = response.url
        
        # 只要是图片类型的请求
        if resource_type == "image":
            self.download_image(url)

    def scrape_search_page(self, keyword, max_pages=1, scroll_times=15):
        """
        爬取搜索结果页面的芯片图片
        
        Args:
            keyword: 搜索关键词，如 "STM32F103"
            max_pages: 最大爬取页数
            scroll_times: 每页滚动次数
        """
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=self.headless)
            page = browser.new_page()

            # 开启网络拦截监听
            print("正在启动监听器...")
            page.on("response", self.handle_response)
            page.on("response", self.check_image_response)

            search_url = f"https://www.lcsc.com/search?q={keyword}"
            print(f"正在访问: {search_url}")
            
            try:
                page.goto(search_url, timeout=30000)
                
                for page_num in range(1, max_pages + 1):
                    print(f"\n--- 第 {page_num} 页 ---")
                    
                    # 等待数据加载
                    print("等待数据加载...")
                    page.wait_for_timeout(3000)
                    
                    # 暴力滚动触发懒加载
                    print(f"开始自动滚动页面以触发加载 ({scroll_times}次)...")
                    for i in range(scroll_times):
                        page.mouse.wheel(0, 500)
                        time.sleep(0.8)
                        print(f"滚动第 {i+1}/{scroll_times} 次...")
                    
                    # 如果 API 拦截没获取到图片，尝试从 DOM 提取
                    if len(self.image_urls) == 0:
                        print("⚠️ API 拦截未获取到图片，尝试从页面元素提取...")
                        imgs = page.query_selector_all("table tbody tr td img")
                        for img in imgs:
                            src = img.get_attribute("src")
                            if src and "lcsc.com" in src:
                                if src.startswith("//"):
                                    src = "https:" + src
                                self.image_urls.add(src)
                    
                    # 翻页
                    if page_num < max_pages:
                        if not self._goto_next_page(page):
                            print("没有更多页面了")
                            break
                        page.wait_for_timeout(2000)
                
            except Exception as e:
                print(f"爬取出错: {e}")
                page.screenshot(path="debug_screenshot.png")
                print("已保存调试截图: debug_screenshot.png")
            
            finally:
                # 下载从 API 拦截到的图片
                if self.image_urls:
                    print(f"\n从 API 拦截到 {len(self.image_urls)} 张图片，开始下载...")
                    for url in self.image_urls:
                        self.download_image(url)
                
                browser.close()
        
        print(f"\n完成! 共下载 {len(self.downloaded_urls)} 张图片到 {self.output_dir}/")

    def _goto_next_page(self, page):
        """点击下一页 - 适配 Element UI 框架"""
        try:
            # 先滚动到页面底部，确保分页组件可见
            page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            time.sleep(1)
            
            # 尝试多种选择器
            selectors = [
                "button.btn-next",
                ".el-pagination .btn-next", 
                ".el-pagination button:last-child",
                "[class*='pagination'] button:last-child",
                "button:has(i.el-icon-arrow-right)",
            ]
            
            next_btn = None
            for sel in selectors:
                btn = page.locator(sel)
                if btn.count() > 0:
                    print(f"找到翻页按钮: {sel}")
                    next_btn = btn.first
                    break
            
            if next_btn is None:
                print("未找到翻页按钮")
                return False
            
            # 检查按钮是否被禁用（到了最后一页）
            is_disabled = next_btn.get_attribute("disabled")
            class_name = next_btn.get_attribute("class") or ""
            
            if is_disabled is not None or "disabled" in class_name:
                print("已到达最后一页")
                return False
            
            print(">>> 点击下一页...")
            next_btn.click()
            print("等待页面跳转...")
            time.sleep(4)  # 等待新数据加载
            return True
            
        except Exception as e:
            print(f"翻页失败: {e}")
        return False

    def scrape_product_page(self, product_url, scroll_times=10):
        """
        爬取单个产品详情页的所有图片
        
        Args:
            product_url: 产品详情页URL
            scroll_times: 滚动次数
        """
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=self.headless)
            page = browser.new_page()
            
            # 开启网络监听
            page.on("response", self.check_image_response)
            
            print(f"正在访问产品页: {product_url}")
            
            try:
                page.goto(product_url, timeout=30000)
                page.wait_for_timeout(3000)
                
                # 滚动加载
                print(f"开始滚动页面...")
                for i in range(scroll_times):
                    page.mouse.wheel(0, 400)
                    time.sleep(0.5)
                
            except Exception as e:
                print(f"出错: {e}")
            finally:
                browser.close()
        
        print(f"\n完成! 共下载 {len(self.downloaded_urls)} 张图片")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='立创商城芯片图片爬虫 - 网络拦截版')
    parser.add_argument('keyword', nargs='?', default='STM32F103', 
                        help='搜索关键词 (默认: STM32F103)')
    parser.add_argument('-p', '--pages', type=int, default=1, 
                        help='爬取页数 (默认: 1)')
    parser.add_argument('-o', '--output', default='lcsc_images', 
                        help='输出目录 (默认: lcsc_images)')
    parser.add_argument('-s', '--scroll', type=int, default=15,
                        help='每页滚动次数 (默认: 15)')
    parser.add_argument('--headless', action='store_true', 
                        help='无头模式运行 (不显示浏览器窗口)')
    parser.add_argument('--url', help='直接爬取指定产品页URL')
    
    args = parser.parse_args()
    
    scraper = LCSCScraper(output_dir=args.output, headless=args.headless)
    
    if args.url:
        scraper.scrape_product_page(args.url, scroll_times=args.scroll)
    else:
        scraper.scrape_search_page(args.keyword, max_pages=args.pages, scroll_times=args.scroll)


if __name__ == "__main__":
    main()
