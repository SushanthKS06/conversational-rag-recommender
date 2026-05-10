import asyncio
import json
import re
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from playwright.async_api import async_playwright, TimeoutError as PlaywrightTimeout


CATALOG_URL = "https://www.shl.com/solutions/products/product-catalog/"
OUTPUT_PATH = Path("catalog/catalog.json")

TEST_TYPE_MAP = {
    "ability": "A",
    "aptitude": "A",
    "cognitive": "A",
    "knowledge": "K",
    "skills": "K",
    "technical": "K",
    "personality": "P",
    "behavioral": "P",
    "behavior": "P",
    "situational": "S",
    "situational judgment": "S",
    "biodata": "B",
    "background": "B",
}


def parse_test_type(text: str) -> str:
    text_lower = text.lower()
    for key, value in TEST_TYPE_MAP.items():
        if key in text_lower:
            return value
    return "A"


async def scrape_catalog() -> List[dict]:
    print(f"Scraping SHL catalog from {CATALOG_URL} using Playwright")
    
    assessments = []
    
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()
        
        try:
            await page.goto(CATALOG_URL, wait_until="networkidle", timeout=60000)
            
            await page.wait_for_timeout(3000)
            
            await page.evaluate("""() => {
                window.scrollTo(0, document.body.scrollHeight);
            }""")
            await page.wait_for_timeout(2000)
            
            max_pages = 10
            for page_num in range(max_pages):
                cards = await page.query_selector_all("[class*='product'], [class*='assessment'], .card, article, .item")
                
                for card in cards:
                    try:
                        name_elem = await card.query_selector("h3, h2, a")
                        if not name_elem:
                            continue
                        
                        name = await name_elem.inner_text()
                        name = name.strip() if name else ""
                        if not name or len(name) < 3:
                            continue
                        
                        link_elem = await card.query_selector("a")
                        url = ""
                        if link_elem:
                            url = await link_elem.get_attribute("href") or ""
                        
                        if not url:
                            continue
                        
                        if not url.startswith("http"):
                            url = "https://www.shl.com" + url
                        
                        if not url.startswith("https://www.shl.com/"):
                            continue
                        
                        combined = f"{name} {url}".lower()
                        if "job solution" in combined or "pre-packaged" in combined or "prepackaged" in combined:
                            continue
                        
                        desc_elem = await card.query_selector("p, .description, .summary")
                        description = ""
                        if desc_elem:
                            description = await desc_elem.inner_text()
                            description = description.strip()
                            if "job solution" in description.lower() or "pre-packaged" in description.lower():
                                continue
                        
                        test_type = parse_test_type(f"{name} {description}")
                        
                        assessments.append({
                            "name": name,
                            "url": url,
                            "test_type": test_type,
                            "description": description,
                            "duration_minutes": None,
                            "remote_testing": True,
                            "adaptive": False,
                            "job_levels": [],
                            "languages": []
                        })
                    except Exception:
                        continue
                
                try:
                    next_button = await page.query_selector("button:has-text('Next'), a:has-text('Next'), [class*='next']")
                    if next_button:
                        await next_button.click()
                        await page.wait_for_timeout(2000)
                    else:
                        break
                except Exception:
                    break
            
            product_links = await page.query_selector_all("a[href*='/products/']")
            for link in product_links:
                try:
                    url = await link.get_attribute("href")
                    name = await link.inner_text()
                    name = name.strip() if name else ""
                    
                    if not url or not name or len(name) < 3:
                        continue
                    
                    if not url.startswith("http"):
                        url = "https://www.shl.com" + url
                    
                    if not url.startswith("https://www.shl.com/"):
                        continue
                    
                    combined = f"{name} {url}".lower()
                    if "job solution" in combined or "pre-packaged" in combined:
                        continue
                    
                    if not any(a["url"] == url for a in assessments):
                        assessments.append({
                            "name": name,
                            "url": url,
                            "test_type": "A",
                            "description": "",
                            "duration_minutes": None,
                            "remote_testing": True,
                            "adaptive": False,
                            "job_levels": [],
                            "languages": []
                        })
                except Exception:
                    continue
                    
        except PlaywrightTimeout:
            print("Timeout waiting for page to load")
        except Exception as e:
            print(f"Error during scraping: {e}")
        finally:
            await browser.close()
    
    unique_assessments = {}
    for a in assessments:
        if a["url"] not in unique_assessments:
            unique_assessments[a["url"]] = a
    
    final_assessments = list(unique_assessments.values())
    print(f"Found {len(final_assessments)} unique assessments")
    
    return final_assessments


async def main():
    assessments = await scrape_catalog()
    
    if not assessments:
        print("ERROR: No assessments found during scraping. Cannot proceed without catalog data.")
        print("Please check:")
        print("  1. Network connectivity to shl.com")
        print("  2. Playwright browser installation (run: playwright install chromium)")
        print("  3. SHL website structure may have changed")
        exit(1)
    
    catalog_data = {
        "scrape_fingerprint": {
            "timestamp": datetime.now().isoformat(),
            "total_count": len(assessments)
        },
        "items": assessments
    }
    
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(catalog_data, f, indent=2, ensure_ascii=False)
    
    print(f"\nCatalog saved to {OUTPUT_PATH}")
    print(f"Total items: {len(assessments)}")
    
    test_type_counts = {}
    for item in assessments:
        tt = item.get("test_type", "A")
        test_type_counts[tt] = test_type_counts.get(tt, 0) + 1
    print(f"Test type breakdown: {test_type_counts}")


if __name__ == "__main__":
    asyncio.run(main())
