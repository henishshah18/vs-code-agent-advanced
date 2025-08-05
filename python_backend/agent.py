# python_backend/agent.py

import json
import sys
import logging
from typing import List
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode
from dotenv import load_dotenv
import os
from .state import AgentState

# --- SANITY CHECK ---
print("PYTHON SANITY CHECK: agent.py is being imported.", file=sys.stderr)
sys.stderr.flush()

# --- LOGGING SETUP ---
logger = logging.getLogger(__name__)

# Load environment variables from .env file
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


# --- TOOL DEFINITIONS ---
# These are placeholder functions. They define the "signature" of the tool for the LLM.
# The actual implementation will be in extension.ts.
@tool
def listFiles(path: str = '.') -> str:
    """Lists all files and directories in a given path relative to the project root."""
    # This function's body is never actually called in Python.
    pass

@tool
def readFile(path: str) -> str:
    """Reads the entire content of a specified file."""
    pass

@tool
def createFile(path: str, content: str) -> str:
    """Creates a new file at the specified path with the given content."""
    pass

class VSAgent:
    def __init__(self):
        logger.info("AGENT: Initializing VSAgent with Tool Calling capabilities.")
        try:
            self.api_key = OPENAI_API_KEY
            self.llm_model = "gpt-4o-mini"
            
            self.llm = ChatOpenAI(
                model=self.llm_model, 
                api_key=self.api_key, 
                temperature=0.2
            )

            self.tools = [listFiles, readFile, createFile]
            self.llm_with_tools = self.llm.bind_tools(self.tools)
            
            # This is the new, simplified graph
            self.graph = self._build_graph()
            logger.info("AGENT: Simplified LangGraph workflow compiled successfully.")
        except Exception as e:
            logger.critical("AGENT: Failed to initialize VSAgent: %s", e, exc_info=True)
            raise


    def _build_graph(self):
        """
        Builds a simple graph that executes the agent node once and then stops.
        The agent's response (either a final answer or a tool call request)
        is the final output of the graph's invocation.
        """
        workflow = StateGraph(AgentState)

        # The single node in our graph: the "brain" that calls the LLM.
        workflow.add_node("agent", self.call_agent)
        
        # The graph always starts with the agent.
        workflow.set_entry_point("agent")

        # The graph ALWAYS ends after the agent node has run. This is the crucial fix.
        # It prevents the graph from looping internally.
        workflow.add_edge("agent", END)

        return workflow.compile()

    # --- NODE IMPLEMENTATION (Unchanged) ---
    def call_agent(self, state: AgentState):
        """Node that calls the LLM. The response is added to the state."""
        messages = state["messages"]
        logger.info("AGENT NODE: Calling LLM with %d messages.", len(messages))
        response = self.llm_with_tools.invoke(messages)
        logger.debug("AGENT NODE: LLM response: %s", response)
        # Add the AI's response to the list of messages
        return {"messages": [response]}

    def invoke(self, messages: List[BaseMessage]):
        """
        Public method to run the graph. It will run the 'agent' node once
        and return the final state.
        """
        final_state = self.graph.invoke({"messages": messages})
        # The last message in the final state is the agent's response
        return final_state['messages'][-1]