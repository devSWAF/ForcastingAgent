"""
Numinous Forecasting Agent
"""
import os
import re
import json
import time
import random
import asyncio
import httpx
from datetime import datetime
from typing import Dict, Any, List
from pydantic import BaseModel


# ============================================================================
# DATA MODELS
# ============================================================================
class AgentData(BaseModel):
    event_id: str
    title: str
    description: str
    cutoff: datetime
    metadata: dict

# ============================================================================
# ENVIRONMENT VARIABLES
# ============================================================================
PROXY_URL = os.getenv("SANDBOX_PROXY_URL", "http://sandbox_proxy")
RUN_ID = os.getenv("RUN_ID")

# ============================================================================
# CONSTANTS
# ============================================================================
CHUTES_URL = f"{PROXY_URL}/api/gateway/chutes"
DESEARCH_URL = f"{PROXY_URL}/api/gateway/desearch"
print(f"PROXY_URL: {PROXY_URL}")
print(f"CHUTES_URL: {CHUTES_URL}")
print(f"DESEARCH_URL: {DESEARCH_URL}")

# Execution limits
TIMEOUT_LIMIT = 150  # seconds - hard sandbox limit
TIMEOUT_BUFFER = 10  # seconds - safety buffer
MAX_EXECUTION_TIME = TIMEOUT_LIMIT - TIMEOUT_BUFFER  # 140 seconds safe limit
COST_LIMIT = 0.02  # $0.02 per run

# ============================================================================
# MODEL PRICING ($ per 1M tokens)
# ============================================================================
MODEL_PRICING = {
    "Qwen/Qwen3-32B": {"input": 0.08, "output": 0.24},
    "deepseek-ai/DeepSeek-R1-0528": {"input": 0.4, "output": 1.75},
    "tngtech/DeepSeek-TNG-R1T2-Chimera": {"input": 0.3, "output": 1.2},
    "deepseek-ai/DeepSeek-V3-0324-TEE": {"input": 0.24, "output": 0.95},
    "chutesai/Mistral-Small-3.1-24B-Instruct-2503": {"input": 0.03, "output": 0.11},
    "deepseek-ai/DeepSeek-V3.2": {"input": 0.27, "output": 0.41},
    "tngtech/DeepSeek-R1T-Chimera": {"input": 0.3, "output": 1.2},
    "deepseek-ai/DeepSeek-V3.1": {"input": 0.2, "output": 0.8},
    "moonshotai/Kimi-K2-Instruct-0905": {"input": 0.39, "output": 1.9},
    "zai-org/GLM-4.6-TEE": {"input": 0.4, "output": 1.75},
    "openai/gpt-oss-120b-TEE": {"input": 0.04, "output": 0.25},
    "deepseek-ai/DeepSeek-V3": {"input": 0.3, "output": 1.2},
    "Qwen/Qwen3-14B": {"input": 0.05, "output": 0.22},
    "Qwen/Qwen3-235B-A22B-Instruct-2507": {"input": 0.08, "output": 0.55},
    "deepseek-ai/DeepSeek-R1-0528-TEE": {"input": 0.4, "output": 1.75},
    "unsloth/Mistral-Nemo-Instruct-2407": {"input": 0.02, "output": 0.04},
    "unsloth/gemma-3-4b-it": {"input": 0, "output": 0},
    "Qwen/Qwen3-Next-80B-A3B-Instruct": {"input": 0.1, "output": 0.8},
    "tngtech/TNG-R1T-Chimera-TEE": {"input": 0.3, "output": 1.2},
    "zai-org/GLM-4.5": {"input": 0.35, "output": 1.55},
    "unsloth/Mistral-Small-24B-Instruct-2501": {"input": 0.03, "output": 0.11},
    "deepseek-ai/DeepSeek-V3.1-Terminus": {"input": 0.23, "output": 0.9},
    "Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8-TEE": {"input": 0.22, "output": 0.95},
    "unsloth/gemma-3-12b-it": {"input": 0.03, "output": 0.1},
    "Qwen/Qwen3-VL-235B-A22B-Instruct": {"input": 0.3, "output": 1.2},
    "unsloth/gemma-3-27b-it": {"input": 0.04, "output": 0.15},
    "openai/gpt-oss-20b": {"input": 0, "output": 0},
    "Alibaba-NLP/Tongyi-DeepResearch-30B-A3B": {"input": 0, "output": 0},
    "Qwen/Qwen3-30B-A3B": {"input": 0.06, "output": 0.22},
    "zai-org/GLM-4.5-Air": {"input": 0, "output": 0},
}

# Desearch API pricing ($ per call)
SEARCH_PRICE = 0.0025  # Per web search
CRAWL_PRICE = 0.0005   # Per URL crawl

# ============================================================================
# COST TRACKER
# ============================================================================
class CostTracker:
    """Track API costs across the agent run."""
    
    def __init__(self, limit: float = COST_LIMIT):
        self.limit = limit
        self.total = 0.0
        self.breakdown = {"llm": 0.0, "search": 0.0, "crawl": 0.0}
    
    def add_llm_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Calculate and add LLM cost based on token usage."""
        rates = MODEL_PRICING.get(model, {"input": 0.1, "output": 0.4})
        cost = (rates["input"] * input_tokens + rates["output"] * output_tokens) / 1_000_000
        self.total += cost
        self.breakdown["llm"] += cost
        return cost
    
    def add_search_cost(self) -> float:
        """Add cost for one web search."""
        self.total += SEARCH_PRICE
        self.breakdown["search"] += SEARCH_PRICE
        return SEARCH_PRICE
    
    def add_crawl_cost(self) -> float:
        """Add cost for one URL crawl."""
        self.total += CRAWL_PRICE
        self.breakdown["crawl"] += CRAWL_PRICE
        return CRAWL_PRICE
    
    def can_afford(self, estimated_cost: float = 0.001) -> bool:
        """Check if we can afford an additional cost."""
        return (self.total + estimated_cost) <= self.limit
    
    def summary(self) -> str:
        """Return cost summary string."""
        return (f"Total: ${self.total:.4f} / ${self.limit:.2f} "
                f"(LLM: ${self.breakdown['llm']:.4f}, "
                f"Search: ${self.breakdown['search']:.4f}, "
                f"Crawl: ${self.breakdown['crawl']:.4f})")


# Global cost tracker (reset in agent_main)
COST_TRACKER: CostTracker = None


# ============================================================================
# MODEL GROUPS (diverse manufacturers)
# ============================================================================
# Free models (cost = 0) - Gemma, OpenAI, GLM (validated against Chutes API)
FREE_MODELS = [
    "unsloth/gemma-3-4b-it",           # Gemma 4B
    "openai/gpt-oss-20b",              # OpenAI 20B
    "zai-org/GLM-4.5-Air",             # GLM
    "unsloth/gemma-3-27b-it",          # Gemma 27B (diverse size)
]

# Cheap models (low cost, validated against Chutes API)
CHEAP_MODELS = [
    "Qwen/Qwen3-32B",                  # Qwen - $0.08/$0.24
    "unsloth/gemma-3-12b-it",          # Gemma - $0.03/$0.10
    "unsloth/Mistral-Small-24B-Instruct-2501",  # Mistral - $0.03/$0.11
    "openai/gpt-oss-120b",             # OpenAI - 120B
]

# Powerful models (large weights, validated against Chutes API)
POWERFUL_MODELS = [
    "Qwen/Qwen3-235B-A22B-Instruct-2507",  # Qwen - 235B params
    "deepseek-ai/DeepSeek-R1-0528",        # DeepSeek - R1 reasoning model
    "openai/gpt-oss-120b",                 # OpenAI - 120B params
    "zai-org/GLM-4.6",                     # GLM - latest powerful
]

# ============================================================================
# DESEARCH CONSTANTS
# ============================================================================
DESEARCH_TOOLS = ["web", "twitter", "reddit", "hackernews", "wikipedia", "youtube", "arxiv"]
DESEARCH_MODELS = ["NOVA", "ORBIT", "HORIZON"]
DATE_FILTERS = ["PAST_24_HOURS", "PAST_2_DAYS", "PAST_WEEK", "PAST_2_WEEKS", "PAST_MONTH", "PAST_2_MONTHS", "PAST_YEAR"]

# Web search settings
WEB_SEARCH_LINKS = 10  # Number of links to return per query
MAX_FINAL_LINKS = 10   # Maximum number of final relevant links for prediction
QUERIES_PER_MODEL = 4  # Number of search queries each LLM generates

# Multi-round prediction settings
NUM_PREDICTION_ROUNDS = 3       # Number of prediction rounds (round 1 = guaranteed, rounds 2+ = sampled)
GUARANTEED_ROUND_WEIGHT = 5   # Weight multiplier for guaranteed URLs round

# Crawl settings
MAX_CONTENT_PER_URL = 10000  # Max characters to keep per crawled URL
CRAWL_TIMEOUT = 20.0        # Timeout for each crawl request

# Prediction settings
PREDICTION_MODELS = POWERFUL_MODELS  # Models to use for final prediction

# ============================================================================
# WEB SEARCH HELPER FUNCTIONS (ASYNC)
# ============================================================================
async def web_search(query: str, num_results: int = WEB_SEARCH_LINKS) -> List[Dict]:
    """
    Perform async web search via Desearch API.
    
    Args:
        query: Search query string
        num_results: Number of links to return
        
    Returns:
        List of search results: [{title, link, snippet, date}, ...]
    """
    global COST_TRACKER
    
    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            response = await client.post(
                f"{DESEARCH_URL}/web/search",
                json={
                    "run_id": RUN_ID,
                    "query": query,
                    "num": num_results,
                    "start": 0,
                },
            )
            
            if response.status_code == 200:
                # Track cost
                if COST_TRACKER:
                    COST_TRACKER.add_search_cost()
                
                data = response.json().get("data", [])
                # Enforce result limit (API may return more than requested)
                data = data[:num_results]
                print(f"[SEARCH] '{query[:70]}...' → {len(data)} results")
                return data
            else:
                print(f"[SEARCH] Error for '{query[:30]}...': {response.status_code}")
                return []
                
        except Exception as e:
            print(f"[SEARCH] Exception for '{query[:30]}...': {e}")
            return []


async def crawl_url(url: str) -> Dict[str, str]:
    """
    Crawl a single URL via Desearch API.
    
    Args:
        url: URL to crawl
        
    Returns:
        Dict with {url, content} or {url, content: ""} on failure
    """
    global COST_TRACKER
    
    async with httpx.AsyncClient(timeout=CRAWL_TIMEOUT) as client:
        try:
            response = await client.post(
                f"{DESEARCH_URL}/web/crawl",
                json={
                    "run_id": RUN_ID,
                    "url": url,
                },
            )
            
            if response.status_code == 200:
                # Track cost
                if COST_TRACKER:
                    COST_TRACKER.add_crawl_cost()
                
                data = response.json()
                content = data.get("content", "")
                # Truncate content to max length
                content = content[:MAX_CONTENT_PER_URL]
                print(f"[CRAWL] ✓ {url[:50]}... ({len(content)} chars)")
                return {"url": url, "content": content}
            else:
                print(f"[CRAWL] ✗ {url[:50]}... (status {response.status_code})")
                return {"url": url, "content": ""}
                
        except Exception as e:
            print(f"[CRAWL] ✗ {url[:50]}... (error: {e})")
            return {"url": url, "content": ""}


async def crawl_all_urls(links: List[Dict]) -> List[Dict[str, str]]:
    """
    Crawl all URLs in parallel.
    
    Args:
        links: List of link dicts with 'link' key
        
    Returns:
        List of {url, content} dicts
    """
    if not links:
        return []
    
    urls = [link.get("link", "") for link in links if link.get("link")]
    print(f"[CRAWL] Crawling {len(urls)} URLs in parallel...")
    
    tasks = [crawl_url(url) for url in urls]
    results = await asyncio.gather(*tasks)
    
    # DEBUG: Print first crawl result
    if results:
        first = results[0]
        print(f"\n[DEBUG CRAWL] First URL: {first.get('url', 'N/A')}")
        print(f"[DEBUG CRAWL] Content length: {len(first.get('content', ''))} chars")
        print(f"[DEBUG CRAWL] Content preview (first 500 chars):")
        print("=" * 60)
        print(first.get('content', '')[:500])
        print("=" * 60 + "\n")
    
    # Filter out empty results
    valid_results = [r for r in results if r.get("content")]
    print(f"[CRAWL] Successfully crawled {len(valid_results)}/{len(urls)} URLs")
    
    return valid_results


def format_research_context(crawled_data: List[Dict[str, str]], links: List[Dict]) -> str:
    """
    Merge crawled content into a structured string for LLM.
    
    Args:
        crawled_data: List of {url, content} from crawling
        links: Original link dicts with title/snippet
        
    Returns:
        Formatted string with all research context
    """
    if not crawled_data:
        # Fallback to snippets if no crawled content
        if not links:
            return "No research context available."
        
        lines = ["RESEARCH CONTEXT (snippets only):"]
        for i, link in enumerate(links, 1):
            title = link.get("title", "No title")
            snippet = link.get("snippet", "No snippet")
            lines.append(f"\n[{i}] {title}\n{snippet}")
        return "\n".join(lines)
    
    # Create URL to link mapping for titles
    url_to_link = {link.get("link", ""): link for link in links}
    
    lines = [f"RESEARCH CONTEXT ({len(crawled_data)} sources):"]
    for i, item in enumerate(crawled_data, 1):
        url = item.get("url", "")
        content = item.get("content", "")
        
        # Get title from original link if available
        link_info = url_to_link.get(url, {})
        title = link_info.get("title", "Unknown Source")
        
        lines.append(f"\n--- SOURCE {i}: {title} ---")
        lines.append(f"URL: {url}")
        lines.append(f"Content:\n{content}")
    
    return "\n".join(lines)


async def search_all_queries(queries: List[str]) -> tuple[List[Dict], List[Dict]]:
    """
    Search all queries in parallel and aggregate results.
    
    Args:
        queries: List of search queries
        
    Returns:
        Tuple of (guaranteed_links, remaining_links):
        - guaranteed_links: First link from each query (always kept)
        - remaining_links: All other links (to be filtered)
    """
    if not queries:
        return [], []
    
    print(f"[SEARCH] Searching {len(queries)} queries in parallel...")
    
    # Execute all searches in parallel
    tasks = [web_search(q) for q in queries]
    results = await asyncio.gather(*tasks)
    
    # Separate first link (guaranteed) from remaining links
    seen_urls = set()
    guaranteed_links = []
    remaining_links = []
    
    for result_list in results:
        for i, item in enumerate(result_list):
            url = item.get("link", "")
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            
            if i == 0:
                # First link from this query → guaranteed
                guaranteed_links.append(item)
            else:
                # Other links → to be filtered
                remaining_links.append(item)
    
    print(f"[SEARCH] Guaranteed: {len(guaranteed_links)} (1st from each query)")
    print(f"[SEARCH] Remaining: {len(remaining_links)} (to be filtered)")
    return guaranteed_links, remaining_links


# ============================================================================
# LINK FILTERING PROMPT
# ============================================================================
FILTER_MIN_LINKS = 3   # Minimum links to keep
FILTER_MAX_LINKS = 20  # Maximum links to keep

LINK_FILTER_PROMPT = """You are filtering search results for a prediction market question.

QUESTION: {title}
DETAILS: {description}
DEADLINE: {cutoff}

Below are {total_count} search results. Read each SNIPPET carefully and select the ones relevant for forecasting.

{results_text}

SELECTION RULES:
- SELECT links whose snippets mention: predictions, forecasts, odds, statistics, official news, expert analysis
- REJECT links whose snippets are: unrelated, generic info, outdated, duplicates
- Select {min_links} to {max_links} links total

OUTPUT: Print ONLY the index numbers separated by spaces. Nothing else.
Example output: 0 3 5 8 12 15"""

FILTER_MODEL = "openai/gpt-oss-120b"  # Model for filtering links


# ============================================================================
# LINK FILTERING HELPER FUNCTIONS
# ============================================================================
def format_results_for_filter(results: List[Dict]) -> str:
    """Format search results as numbered string for LLM filtering."""
    lines = []
    for i, item in enumerate(results):
        title = item.get("title", "No title")
        link = item.get("link", "")
        snippet = item.get("snippet", "No snippet")
        lines.append(f"[{i}] {title}\n    URL: {link}\n    Snippet: {snippet}")
    return "\n\n".join(lines)


def parse_filter_indices(response: str, max_index: int) -> List[int]:
    """Parse LLM response into list of valid indices. Space-separated format."""
    if not response:
        return list(range(min(max_index, FILTER_MIN_LINKS)))
    
    # Clean any markdown or extra whitespace
    cleaned = response.strip()
    cleaned = re.sub(r'```.*?```', '', cleaned, flags=re.DOTALL).strip()
    
    # Extract all numbers from the response
    numbers = re.findall(r'\b\d+\b', cleaned)
    indices = [int(n) for n in numbers if 0 <= int(n) < max_index]
    
    # Remove duplicates while preserving order
    seen = set()
    unique_indices = []
    for idx in indices:
        if idx not in seen:
            seen.add(idx)
            unique_indices.append(idx)
    
    return unique_indices if unique_indices else list(range(min(max_index, FILTER_MIN_LINKS)))


async def filter_relevant_links(results: List[Dict], event: AgentData) -> List[Dict]:
    """
    Filter search results to keep only relevant links using LLM.
    LLM decides how many to keep based on quality (within min/max bounds).
    
    Args:
        results: List of search results
        event: Event data for context
        
    Returns:
        Filtered list of relevant search results
    """
    if not results:
        return []
    
    # Skip filtering if too few results
    if len(results) <= FILTER_MIN_LINKS:
        print(f"[FILTER] Skipping filter - only {len(results)} results (≤ {FILTER_MIN_LINKS})")
        return results
    
    print(f"[FILTER] Filtering {len(results)} links with {FILTER_MODEL} (range: {FILTER_MIN_LINKS}-{FILTER_MAX_LINKS})...")
    
    # Format results for LLM
    results_text = format_results_for_filter(results)
    
    # Build prompt
    prompt = LINK_FILTER_PROMPT.format(
        title=event.title,
        description=event.description,
        cutoff=str(event.cutoff),
        total_count=len(results),
        min_links=FILTER_MIN_LINKS,
        max_links=min(FILTER_MAX_LINKS, len(results)),
        results_text=results_text
    )
    
    # Call LLM with low temperature for deterministic filtering
    response = await call_llm(FILTER_MODEL, prompt, max_retries=2, temperature=0.2, max_tokens=50000)
    print(f"[FILTER] LLM response: '{response}'")
    # Parse indices
    indices = parse_filter_indices(response, len(results))
    
    # Enforce bounds: minimum FILTER_MIN_LINKS, maximum FILTER_MAX_LINKS
    if len(indices) < FILTER_MIN_LINKS:
        # Backfill to minimum
        existing_set = set(indices)
        for i in range(len(results)):
            if i not in existing_set:
                indices.append(i)
                if len(indices) >= FILTER_MIN_LINKS:
                    break
        print(f"[FILTER] Backfilled to minimum {FILTER_MIN_LINKS} links")
    
    if len(indices) > FILTER_MAX_LINKS:
        indices = indices[:FILTER_MAX_LINKS]
        print(f"[FILTER] Capped at maximum {FILTER_MAX_LINKS} links")
    
    # Filter results
    filtered = [results[i] for i in indices if i < len(results)]
    
    print(f"[FILTER] LLM selected {len(filtered)}/{len(results)} relevant links")
    print(f"[FILTER] Selected indices: {indices}")
    
    return filtered


# ============================================================================
# PREDICTION PROMPT
# ============================================================================
PREDICTION_PROMPT = """<ROLE>You are an elite probabilistic forecaster with expertise in prediction markets, geopolitics, finance, and data analysis.</ROLE>

<TASK>Calculate the probability (0.0-1.0) that this event resolves YES based on the research context provided.</TASK>

<EVENT>
<title>{title}</title>
<description>{description}</description>
<cutoff>{cutoff}</cutoff>
</EVENT>

<RESEARCH_CONTEXT>
{context}
</RESEARCH_CONTEXT>

<REASONING_FRAMEWORK>
Apply rigorous probabilistic reasoning:
1. REFORMULATE: Restate the exact resolution criteria
2. BASE_RATE: Consider historical frequency of similar events
3. EVIDENCE: Quote specific facts from sources that support/oppose
4. TIMELINE: Account for time remaining until cutoff
5. UNCERTAINTY: Identify gaps in information and conflicting signals
6. CALIBRATION: Avoid anchoring to 0.5 - use the full probability range
</REASONING_FRAMEWORK>

<PROBABILITY_GUIDELINES>
- 0.00-0.10: Virtually impossible, strong evidence against
- 0.10-0.30: Unlikely, most evidence suggests NO
- 0.30-0.50: Lean NO, but significant uncertainty
- 0.50-0.70: Lean YES, but significant uncertainty  
- 0.70-0.90: Likely, most evidence suggests YES
- 0.90-1.00: Virtually certain, strong evidence for
</PROBABILITY_GUIDELINES>

<REQUIRED_OUTPUT_FORMAT>
```json
{{"reasoning": "2-3 sentence explanation citing specific evidence", "confidence": 0.0-1.0, "probability": 0.0-1.0}}
```
</REQUIRED_OUTPUT_FORMAT>

<INSTRUCTIONS>
Output ONLY the JSON object. No additional text before or after.
</INSTRUCTIONS>"""


# ============================================================================
# PREDICTION HELPER FUNCTIONS
# ============================================================================
def parse_prediction(response: str) -> float:
    """Parse probability from LLM response. JSON-first approach."""
    if not response:
        return 0.5
    
    # Clean markdown code blocks
    cleaned = re.sub(r'```(?:json)?\s*', '', response).strip()
    cleaned = re.sub(r'\s*```', '', cleaned).strip()
    
    # PRIMARY: JSON parse
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            prob = parsed.get("probability") or parsed.get("final_probability")
            if prob is not None:
                return max(0.0, min(1.0, float(prob)))
    except (json.JSONDecodeError, ValueError, TypeError):
        pass
    
    # FALLBACK: Regex for "probability": 0.XX pattern
    match = re.search(r'"(?:final_)?probability"\s*:\s*([\d.]+)', cleaned)
    if match:
        try:
            return max(0.0, min(1.0, float(match.group(1))))
        except ValueError:
            pass
    
    return 0.5


async def generate_single_prediction(model: str, prompt: str) -> tuple[str, float]:
    """
    Generate prediction from a single model.
    
    Args:
        model: Model identifier
        prompt: Formatted prediction prompt
        
    Returns:
        Tuple of (model_name, probability)
    """
    response = await call_llm(model, prompt, max_retries=2, temperature=0.5, max_tokens=50000)
    probability = parse_prediction(response)
    print(f"[PREDICT] {model}: {probability:.3f}")
    return (model, probability)


async def generate_predictions_ensemble(context: str, event: AgentData) -> float:
    """
    Generate predictions from all PREDICTION_MODELS in parallel and average.
    
    Args:
        context: Formatted research context string
        event: Event data
        
    Returns:
        Averaged probability (0.0-1.0)
    """
    # Format prompt
    prompt = PREDICTION_PROMPT.format(
        title=event.title,
        description=event.description,
        cutoff=str(event.cutoff),
        context=context
    )
    
    print(f"[PREDICT] Running ensemble with {len(PREDICTION_MODELS)} models...")
    
    # Call all models in parallel
    tasks = [generate_single_prediction(model, prompt) for model in PREDICTION_MODELS]
    results = await asyncio.gather(*tasks)
    
    # Collect valid predictions
    predictions = []
    for model, prob in results:
        if prob is not None:
            predictions.append(prob)
    
    if not predictions:
        print("[PREDICT] All models failed, returning 0.5")
        return 0.5
    
    # Calculate average
    avg_prediction = sum(predictions) / len(predictions)
    
    print(f"[PREDICT] Ensemble results: {[f'{p:.3f}' for p in predictions]}")
    print(f"[PREDICT] Average: {avg_prediction:.4f}")
    
    return avg_prediction


async def run_prediction_round(
    links: List[Dict], 
    event: AgentData, 
    round_name: str
) -> float:
    """
    Execute a single prediction round: crawl → format → ensemble predict.
    
    Args:
        links: List of link dicts to crawl
        event: Event data
        round_name: Name for logging (e.g., "ROUND_1_GUARANTEED")
        
    Returns:
        Prediction probability (0.0-1.0)
    """
    if not links:
        print(f"[{round_name}] No links, returning 0.5")
        return 0.5
    
    print(f"\n[{round_name}] Starting with {len(links)} links")
    
    # Step 1: Crawl URLs for full content
    crawled_data = await crawl_all_urls(links)
    
    # Step 2: Format research context
    context = format_research_context(crawled_data, links)
    print(f"[{round_name}] Formatted {len(context)} chars of research context")
    
    # Step 3: Generate predictions with ensemble
    prediction = await generate_predictions_ensemble(context, event)
    
    print(f"[{round_name}] Result: {prediction:.4f}")
    return prediction


# ============================================================================
# QUERY GENERATION PROMPT
# ============================================================================
QUERY_GENERATION_PROMPT = """<ROLE>You are a research query specialist for prediction market analysis.</ROLE>

<TASK>Generate exactly {num_queries} targeted Google search queries to gather forecasting intelligence for this event.</TASK>

<EVENT>
<title>{title}</title>
<description>{description}</description>
<cutoff>{cutoff}</cutoff>
</EVENT>

<QUERY_REQUIREMENTS>
- LENGTH: 3-10 words per query
- TEMPORAL: Include relevant dates/timeframes when relevant
- DIVERSITY: Cover different angles (predictions, news, statistics, trends, odds)
- STYLE: Natural Google search format (no special operators)
</QUERY_REQUIREMENTS>

<QUERY_CATEGORIES>
1. PREDICTIONS: "[subject] prediction [date]", "[A] vs [B] forecast"
2. NEWS: "[subject] latest news", "[subject] recent developments"
3. DATA: "[subject] statistics", "[subject] historical data"
4. ODDS: "[subject] betting odds", "[subject] market price"
</QUERY_CATEGORIES>

<EXAMPLES>
Event: "Will Team A win Team B on Dec 15?"
{{"queries": ["Team A vs Team B prediction Dec 15", "Team A vs Team B betting odds", "Team A recent form stats", "Team B injury news Dec 2025"]}}

Event: "Will Person X post 200-250 tweets from Dec 2-9?"
{{"queries": ["X tweeting statistics weekly average", "X recent tweet activity", "X twitter posting frequency", "X social media activity patterns"]}}

Event: "Will Stock X rise by Jan 2026?"
{{"queries": ["X price prediction Jan 2026", "X stock forecast 2026", "X earnings report analysis", "X market sentiment news"]}}

Event: "Will Country A attack Country B for N times until Date?"
{{"queries": ["current status war A vs B", "A military action statistics", "A B conflict latest news", "A attack frequency analysis"]}}
</EXAMPLES>

<REQUIRED_OUTPUT_FORMAT>
```json
{{"queries": ["query1", "query2", "query3", "query4"]}}
```
</REQUIRED_OUTPUT_FORMAT>

<INSTRUCTIONS>
Output ONLY the JSON object with exactly {num_queries} queries. No additional text.
</INSTRUCTIONS>"""


# ============================================================================
# LLM HELPER FUNCTIONS (ASYNC)
# ============================================================================
async def call_llm(model: str, prompt: str, max_retries: int = 2, temperature: float = 0.7, max_tokens: int = 500) -> str:
    """Call LLM via Chutes API with async retry logic and cost tracking."""
    global COST_TRACKER
    base_delay = 1
    
    async with httpx.AsyncClient(timeout=30.0) as client:
        for attempt in range(max_retries):
            try:
                response = await client.post(
                    f"{CHUTES_URL}/chat/completions",
                    json={
                        "run_id": RUN_ID,
                        "model": model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    },
                )
                
                if response.status_code == 200:
                    result = response.json()
                    
                    # Track LLM cost from usage
                    if COST_TRACKER and "usage" in result:
                        usage = result["usage"]
                        cost = COST_TRACKER.add_llm_cost(
                            model,
                            usage.get("prompt_tokens", 0),
                            usage.get("completion_tokens", 0)
                        )
                        print(f"[LLM] ✓ {model} (${cost:.5f})")
                    else:
                        print(f"[LLM] ✓ {model}")
                    
                    message = result["choices"][0]["message"]
                    content = message.get("content")
                    if content:
                        return content.strip()
                    else:
                        return ""
                if response.status_code != 200:
                    print(f"[LLM] ✗ {model}: {response.status_code}")
                # Retry on 503 (cold model) or 429 (rate limit)
                if response.status_code in [503, 429] and attempt < max_retries - 1:
                    await asyncio.sleep(base_delay ** (attempt + 1))
                    continue
                    
                return ""
                
            except Exception as e:
                print(f"[LLM] ✗ {model}: {e}")
                if attempt < max_retries - 1:
                    await asyncio.sleep(base_delay ** (attempt + 1))
                    continue
                return ""
    
    return ""


def parse_queries(response: str) -> List[str]:
    """Parse LLM response into list of queries. JSON-first approach."""
    if not response:
        return []
    
    # Clean markdown code blocks
    cleaned = re.sub(r'```(?:json)?\s*', '', response).strip()
    cleaned = re.sub(r'\s*```', '', cleaned).strip()
    
    # PRIMARY: JSON parse
    try:
        parsed = json.loads(cleaned)
        # Handle {"queries": [...]} format
        if isinstance(parsed, dict) and "queries" in parsed:
            return [str(q).strip() for q in parsed["queries"] if len(str(q).strip()) > 3][:QUERIES_PER_MODEL]
        # Handle {"search_queries": [{"query": "..."}]} format (compatibility)
        if isinstance(parsed, dict) and "search_queries" in parsed:
            queries = []
            for item in parsed["search_queries"]:
                if isinstance(item, dict) and "query" in item:
                    queries.append(str(item["query"]).strip())
                elif isinstance(item, str):
                    queries.append(str(item).strip())
            return [q for q in queries if len(q) > 3][:QUERIES_PER_MODEL]
        # Handle raw array format
        if isinstance(parsed, list):
            return [str(q).strip() for q in parsed if len(str(q).strip()) > 3][:QUERIES_PER_MODEL]
    except (json.JSONDecodeError, ValueError, TypeError):
        pass
    
    # FALLBACK: Extract array from text
    arr_match = re.search(r'\[.*?\]', cleaned, re.DOTALL)
    if arr_match:
        try:
            parsed = json.loads(arr_match.group())
            if isinstance(parsed, list):
                return [str(q).strip() for q in parsed if len(str(q).strip()) > 3][:QUERIES_PER_MODEL]
        except json.JSONDecodeError:
            pass
    
    return []


# ============================================================================
# QUERY GENERATION PIPELINE (ASYNC)
# ============================================================================
async def _call_llm_for_queries(model: str, prompt: str) -> tuple[str, List[str]]:
    """Helper to call LLM and parse queries, returns (model, queries)."""
    response = await call_llm(model, prompt, temperature=0.2, max_tokens=50000)
    queries = parse_queries(response)
    return (model, queries)


async def generate_search_queries(event_data: AgentData) -> List[str]:
    """
    Generate diverse search queries using FREE models in parallel.
    Each model generates QUERIES_PER_MODEL queries.
    
    Args:
        event_data: AgentData with title, description, cutoff
        
    Returns:
        List of unique search queries
    """
    print(f"[QUERY] Generating search queries for event: {event_data.event_id}")
    title = event_data.title
    description = event_data.description
    cutoff = str(event_data.cutoff)
    
    # Format the prompt once
    prompt = QUERY_GENERATION_PROMPT.format(
        title=title,
        description=description,
        cutoff=cutoff,
        num_queries=QUERIES_PER_MODEL
    )
    
    # Use only FREE models for query generation (cost-efficient)
    query_models = FREE_MODELS
    print(f"[QUERY] Using {len(query_models)} free models for query generation (parallel)")
    
    # Call all models in parallel
    tasks = [_call_llm_for_queries(model, prompt) for model in query_models]
    results = await asyncio.gather(*tasks)
    
    # Collect all queries
    all_queries = []
    for model, queries in results:
        print(f"[QUERY] Queries from {model}: {queries}")
        all_queries.extend(queries)
    
    print(f"[QUERY] All queries ({len(all_queries)} total): {all_queries}")
    
    # Remove duplicates while preserving order
    seen = set()
    unique_queries = []
    for q in all_queries:
        q_lower = q.lower()
        if q_lower not in seen:
            seen.add(q_lower)
            unique_queries.append(q)
    
    return unique_queries


# ============================================================================
# ASYNC AGENT LOGIC
# ============================================================================
async def run_agent(event: AgentData) -> float:
    """
    Async agent logic - generates queries, searches, analyzes, predicts.
    
    Multi-round prediction:
    - Round 1: All guaranteed URLs (first link from each query)
    - Rounds 2+: Uniformly sampled MAX_FINAL_LINKS from guaranteed + filtered
    - All rounds run in parallel
    - Final prediction: weighted average (guaranteed round gets higher weight)
    
    Returns:
        prediction: float (0.0-1.0)
    """
    # ----- STEP 1: Generate search queries (parallel) -----
    queries = await generate_search_queries(event)
    print(f"[QUERY] Generated {len(queries)} unique queries:")
    for i, q in enumerate(queries, 1):
        print(f"  {i}. {q}")
    
    # ----- STEP 2: Web search with queries (parallel) -----
    guaranteed_links, remaining_links = await search_all_queries(queries)
    print(f"[SEARCH] Total: {len(guaranteed_links) + len(remaining_links)} (guaranteed: {len(guaranteed_links)}, remaining: {len(remaining_links)})")
    
    # ----- STEP 3: Filter remaining links (keep 1/4) -----
    filtered_remaining = await filter_relevant_links(remaining_links, event)
    
    # Combine: guaranteed (1st from each query) + filtered remaining (1/4)
    all_relevant = guaranteed_links + filtered_remaining
    print(f"[COMBINE] Total relevant: {len(all_relevant)} (guaranteed: {len(guaranteed_links)} + filtered: {len(filtered_remaining)})")
    
    # ----- STEP 4: Multi-round prediction (parallel) -----
    print(f"\n{'='*60}")
    print(f"[ROUNDS] Starting {NUM_PREDICTION_ROUNDS} prediction rounds in parallel")
    print(f"[ROUNDS] Round 1: ALL {len(guaranteed_links)} guaranteed URLs")
    print(f"[ROUNDS] Rounds 2-{NUM_PREDICTION_ROUNDS}: Sample {MAX_FINAL_LINKS} from {len(all_relevant)} links each")
    print(f"{'='*60}")
    
    round_tasks = []
    
    # Round 1: ALL guaranteed URLs (not sampled)
    round_tasks.append(run_prediction_round(
        guaranteed_links, 
        event, 
        "ROUND_1_GUARANTEED"
    ))
    
    # Rounds 2 to NUM_PREDICTION_ROUNDS: Uniformly sample from all_relevant
    for round_num in range(2, NUM_PREDICTION_ROUNDS + 1):
        if len(all_relevant) > MAX_FINAL_LINKS:
            sampled_links = random.sample(all_relevant, MAX_FINAL_LINKS)
        else:
            sampled_links = all_relevant.copy()  # Copy to avoid mutation issues
        
        round_tasks.append(run_prediction_round(
            sampled_links, 
            event, 
            f"ROUND_{round_num}_SAMPLED"
        ))
    
    # Execute all rounds in parallel
    round_results = await asyncio.gather(*round_tasks)
    
    # ----- STEP 5: Weighted average of round predictions -----
    guaranteed_prediction = round_results[0]
    sampled_predictions = list(round_results[1:])
    
    # Calculate weighted average
    # Round 1 (guaranteed) gets GUARANTEED_ROUND_WEIGHT, others get weight 1.0
    total_weight = GUARANTEED_ROUND_WEIGHT + len(sampled_predictions)
    weighted_sum = guaranteed_prediction * GUARANTEED_ROUND_WEIGHT + sum(sampled_predictions)
    final_prediction = weighted_sum / total_weight
    
    # Log results
    print(f"\n{'='*60}")
    print(f"[FINAL] Round predictions:")
    print(f"  Round 1 (guaranteed, weight={GUARANTEED_ROUND_WEIGHT}): {guaranteed_prediction:.4f}")
    for i, pred in enumerate(sampled_predictions, 2):
        print(f"  Round {i} (sampled, weight=1.0): {pred:.4f}")
    print(f"[FINAL] Weighted average: {final_prediction:.4f}")
    
    # Clip to valid range [0.01, 0.99] as per Numinous rules
    final_prediction = max(0.01, min(0.99, final_prediction))
    print(f"[FINAL] Clipped prediction: {final_prediction:.4f}")
    print(f"{'='*60}")
    
    return final_prediction


# ============================================================================
# AGENT MAIN
# ============================================================================
def agent_main(event_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Main forecasting function (sync entry point).
    
    Args:
        event_data: {
            "event_id": str,
            "title": str,
            "description": str,
            "cutoff": str,  # ISO 8601
            "metadata": dict
        }
    
    Returns:
        {"event_id": str, "prediction": float (0.0-1.0)}
    """
    global COST_TRACKER
    
    # Initialize cost tracker
    COST_TRACKER = CostTracker(COST_LIMIT)
    start_time = time.time()
    
    # Validate RUN_ID
    if not RUN_ID:
        raise ValueError("RUN_ID environment variable is required but not set")
    
    # Convert dict to AgentData
    event = AgentData.model_validate(event_data)
    print(f"\n{'='*60}")
    print(f"[AGENT] Event: {event.event_id}")
    print(f"[AGENT] Title: {event.title[:80]}...")
    print(f"{'='*60}")
    
    # Run async logic
    prediction = asyncio.run(run_agent(event))
    
    # Print summary
    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"[AGENT] Completed in {elapsed:.1f}s")
    print(f"[AGENT] Cost: {COST_TRACKER.summary()}")
    print(f"[AGENT] Prediction: {prediction:.4f}")
    print(f"{'='*60}\n")
    
    return {
        "event_id": event.event_id,
        "prediction": prediction
    }


