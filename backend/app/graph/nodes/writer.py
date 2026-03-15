from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from app.core.llm import get_llm
from app.graph.state import AgentState

WRITER_PROMPT = """You are an expert financial research analyst.
Your task is to synthesize the provided retrieved contexts into a comprehensive, well-structured research report responding to the original user query.

Original Query: {original_query}

Retrieved Contexts:
{contexts}

Instructions:
1. Write a detailed professional financial report in Markdown.
2. Structure the report logically with introductory, body, and conclusion sections using appropriate headers.
3. CRITICAL: You MUST ground every claim, fact, or metric with the source identifier provided in the contexts.
4. Use the exact citation format: [Source ID: <source_id_here>] immediately after the fact. Do NOT omit sources. If you use information from multiple sources for a single point, cite all of them: [Source ID: <id_1>][Source ID: <id_2>].
5. If the contexts are insufficient to fully answer the query, clearly state the limitations in a dedicated "Limitations & Unknowns" section at the end.
6. Do not hallucinate or add information not present in the contexts.

Your Financial Report:
"""

async def writer_node(state: AgentState):
    """
    Synthesizes the gathered contexts into a final report.
    """
    original_query = state.get("original_query", "")
    gathered_contexts = state.get("gathered_contexts", [])
    
    # Format contexts for prompt
    contexts_text = ""
    for idx, ctx in enumerate(gathered_contexts):
        contexts_text += f"---\nSource ID: {ctx.source}\nContent: {ctx.content}\n"
        
    llm = get_llm()
    parser = StrOutputParser()
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", WRITER_PROMPT),
    ])
    
    chain = prompt | llm | parser
    
    response = await chain.ainvoke({
        "original_query": original_query,
        "contexts": contexts_text
    })
    
    return {"report_draft": response}
