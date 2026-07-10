# Install required dependencies
!pip install -q langgraph langchain-core langchain-openai python-dotenv ipython
!pip install -q gradio

# Import modules
import os
import gradio as gr

from typing import TypedDict, Dict
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END


# Load API configuration
load_dotenv()

OPENAI_KEY = os.environ.get("OPENAI_API_KEY")

if OPENAI_KEY is None:
    raise ValueError("Missing OPENAI_API_KEY environment variable")

os.environ["OPENAI_API_KEY"] = OPENAI_KEY


# Define workflow state structure
class CustomerState(TypedDict, total=False):
    query: str
    category: str
    sentiment: str
    response: str


# Initialize language model
chat_model = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)


# Node: classify customer issue
def classify_issue(state: CustomerState) -> CustomerState:
    template = ChatPromptTemplate.from_template(
        "Classify the customer request into one category: "
        "Technical, Billing, or General.\n"
        "Customer request: {query}"
    )

    pipeline = template | chat_model
    result = pipeline.invoke({"query": state["query"]})

    return {"category": result.content}


# Node: detect sentiment
def detect_sentiment(state: CustomerState) -> CustomerState:
    template = ChatPromptTemplate.from_template(
        "Determine the sentiment of this customer request. "
        "Return only Positive, Neutral, or Negative.\n"
        "Customer request: {query}"
    )

    pipeline = template | chat_model
    result = pipeline.invoke({"query": state["query"]})

    return {"sentiment": result.content}


# Node: technical support handling
def generate_technical_reply(state: CustomerState) -> CustomerState:
    template = ChatPromptTemplate.from_template(
        "Generate a technical support answer for this customer issue: {query}"
    )

    pipeline = template | chat_model
    result = pipeline.invoke({"query": state["query"]})

    return {"response": result.content}


# Node: billing support handling
def generate_billing_reply(state: CustomerState) -> CustomerState:
    template = ChatPromptTemplate.from_template(
        "Generate a billing support answer for this customer issue: {query}"
    )

    pipeline = template | chat_model
    result = pipeline.invoke({"query": state["query"]})

    return {"response": result.content}


# Node: general support handling
def generate_general_reply(state: CustomerState) -> CustomerState:
    template = ChatPromptTemplate.from_template(
        "Generate a general customer support answer for this request: {query}"
    )

    pipeline = template | chat_model
    result = pipeline.invoke({"query": state["query"]})

    return {"response": result.content}


# Node: escalation handling
def escalate_case(state: CustomerState) -> CustomerState:
    return {
        "response": "The request has been escalated to a human support representative because of negative sentiment."
    }


# Routing logic
def determine_next_step(state: CustomerState) -> str:
    sentiment_value = state["sentiment"].lower()
    category_value = state["category"].lower()

    if "negative" in sentiment_value:
        return "escalate"

    if "technical" in category_value:
        return "technical_support"

    if "billing" in category_value:
        return "billing_support"

    return "general_support"


# Build LangGraph workflow
support_graph = StateGraph(CustomerState)


# Register workflow nodes
support_graph.add_node("classify_issue", classify_issue)
support_graph.add_node("detect_sentiment", detect_sentiment)
support_graph.add_node("technical_support", generate_technical_reply)
support_graph.add_node("billing_support", generate_billing_reply)
support_graph.add_node("general_support", generate_general_reply)
support_graph.add_node("escalate", escalate_case)


# Define workflow connections
support_graph.add_edge("classify_issue", "detect_sentiment")

support_graph.add_conditional_edges(
    "detect_sentiment",
    determine_next_step,
    {
        "technical_support": "technical_support",
        "billing_support": "billing_support",
        "general_support": "general_support",
        "escalate": "escalate"
    }
)

support_graph.add_edge("technical_support", END)
support_graph.add_edge("billing_support", END)
support_graph.add_edge("general_support", END)
support_graph.add_edge("escalate", END)


# Define starting node
support_graph.set_entry_point("classify_issue")


# Compile workflow
customer_agent = support_graph.compile()


# Execute customer support workflow
def process_customer_request(user_query: str) -> Dict[str, str]:
    output = customer_agent.invoke({"query": user_query})

    return {
        "category": output["category"],
        "sentiment": output["sentiment"],
        "response": output["response"]
    }


# Gradio interface function
def support_interface(user_query):
    output = process_customer_request(user_query)

    return (
        output["category"],
        output["sentiment"],
        output["response"]
    )


# Launch UI
interface = gr.Interface(
    fn=support_interface,
    inputs=gr.Textbox(
        label="Customer Query",
        placeholder="Type your customer question..."
    ),
    outputs=[
        gr.Textbox(label="Category"),
        gr.Textbox(label="Sentiment"),
        gr.Textbox(label="Response")
    ],
    title="AI Customer Support Agent",
    description="Customer service workflow implemented using LangGraph"
)

interface.launch()