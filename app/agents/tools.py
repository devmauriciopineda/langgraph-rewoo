from core.config import settings
from langchain_tavily import TavilySearch

search = TavilySearch(
    tavily_api_key=settings.tavily_api_key, max_results=3, include_answer=True
)

TOOLS = [search]
