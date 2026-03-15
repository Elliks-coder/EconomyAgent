from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import List

from app.core.llm import get_llm
from app.graph.state import AgentState, SubQuery

class PlanOutput(BaseModel):
    sub_queries: List[SubQuery] = Field(..., description="List of decomposed queries.")

PLANNER_PROMPT = """You are a senior financial analyst and a master of research planning.
Your task is to take a user's complex financial research query and break it down into smaller, actionable sub-queries.

For each sub-query, recommend the most appropriate tool to use:
- `web`: For general internet search, recent news, or broad topics.
- `fin_api`: For real-time stock prices, financial statements, or quantitative company data.
- `vector`: For historical reports, long-form documents, or specific deep-dive internal knowledge.
- `graph`: For supply chain relationships, entity mapping, or knowledge graphs.

Original Query: {original_query}

Decompose it into a set of highly specific sub-queries that cover all aspects of the user's request.
"""

def planner_node(state: AgentState):
    """
    Decomposes the original query into actionable sub-queries.
    """
    original_query = state.get("original_query", "")
    
    llm = get_llm()
    parser = PydanticOutputParser(pydantic_object=PlanOutput)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", PLANNER_PROMPT),
        ("user", "{format_instructions}")
    ])
    
    # Use LLM to generate the plan
    chain = prompt | llm | parser
    
    response = chain.invoke({
        "original_query": original_query,
        "format_instructions": parser.get_format_instructions()
    })
    
    return {"sub_queries": response.sub_queries}
