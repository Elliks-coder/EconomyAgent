from typing import List, Optional, Annotated, TypedDict, Any
from pydantic import BaseModel, Field
from langgraph.graph.message import add_messages
from langchain_core.messages import AnyMessage

class SubQuery(BaseModel):
    query: str = Field(..., description="拆解后的具体子查询 (Specific subquery after decomposition)")
    tool_name: str = Field(..., description="推荐使用的工具(web/vector/graph/fin_api) (Recommended tool)")

class RetrievedContext(BaseModel):
    content: str = Field(..., description="召回的文本片段 (Retrieved text snippet)")
    source: str = Field(..., description="信息来源标识(URL或文档ID) (Source identifier identifier)")
    score: float = Field(..., description="重排后的相关性得分 (Relevance score after reranking)")

class AgentState(TypedDict):
    original_query: str
    sub_queries: List[SubQuery]
    gathered_contexts: List[RetrievedContext]
    report_draft: Optional[str]
    current_iteration: int
    messages: Annotated[list[AnyMessage], add_messages]
