from typing import List
from app.graph.state import RetrievedContext

def rerank_contexts(contexts: List[RetrievedContext], query: str) -> List[RetrievedContext]:
    """
    Mock reranking function. 
    In the future (Milestone 3+), this should use BGE-Reranker to score 
    contexts against the query and sort them.
    """
    # Simply sort by the existing score for now and return top 10
    sorted_contexts = sorted(contexts, key=lambda x: x.score, reverse=True)
    return sorted_contexts[:10]
