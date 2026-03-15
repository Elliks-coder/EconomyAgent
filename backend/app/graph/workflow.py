from langgraph.graph import StateGraph, START, END
from app.graph.state import AgentState
from app.graph.nodes.planner import planner_node
from app.graph.nodes.retriever import retriever_node
from app.graph.nodes.writer import writer_node

def create_workflow() -> StateGraph:
    """
    Builds the state machine graph.
    """
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("planner", planner_node)
    workflow.add_node("retriever", retriever_node)
    workflow.add_node("writer", writer_node)
    
    # Define edges
    workflow.add_edge(START, "planner")
    workflow.add_edge("planner", "retriever")
    workflow.add_edge("retriever", "writer")
    workflow.add_edge("writer", END)
    
    return workflow.compile()

# Single compiled instance to be used across the app
app_graph = create_workflow()
