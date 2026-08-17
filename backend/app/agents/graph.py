from langgraph.graph import StateGraph, START, END
from app.agents.state import CognisState
from app.agents.nodes.profiler_node import profiler_node
from app.agents.nodes.leakage_node import leakage_node
from app.agents.nodes.consultation_node import consultation_node
from app.agents.nodes.preprocessing_node import preprocessing_node
from app.agents.nodes.training_node import training_node
from app.agents.nodes.feature_engineering_node import feature_engineering_node
from app.agents.nodes.optimized_training_node import optimized_training_node
from app.agents.nodes.evaluation_node import evaluation_node
from app.agents.nodes.explainer_node import explainer_node
from app.agents.nodes.executive_summary_node import executive_summary_node

def create_cognis_graph() -> StateGraph:
    """
    Constructs the LangGraph state machine for the Cognis pipeline.
    """
    workflow = StateGraph(CognisState)

    # Add Nodes
    workflow.add_node("profiler", profiler_node)
    workflow.add_node("leakage", leakage_node)
    workflow.add_node("consultation", consultation_node)
    workflow.add_node("preprocessing", preprocessing_node)
    workflow.add_node("training", training_node)
    workflow.add_node("feature_engineering", feature_engineering_node)
    workflow.add_node("optimized_training", optimized_training_node)
    workflow.add_node("evaluation", evaluation_node)
    workflow.add_node("explainer", explainer_node)
    workflow.add_node("executive_summary", executive_summary_node)
    
    # Edges
    workflow.add_edge(START, "profiler")
    workflow.add_edge("profiler", "leakage")
    workflow.add_edge("leakage", "consultation")
    workflow.add_edge("consultation", "preprocessing")
    workflow.add_edge("preprocessing", "training")
    workflow.add_edge("training", "feature_engineering")
    workflow.add_edge("feature_engineering", "optimized_training")
    workflow.add_edge("optimized_training", "evaluation")
    workflow.add_edge("evaluation", "explainer")
    workflow.add_edge("explainer", "executive_summary")
    workflow.add_edge("executive_summary", END)

    # Compile Graph
    return workflow.compile()
