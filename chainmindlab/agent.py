import os
from typing import Annotated, Sequence, TypedDict
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

class ConversationalAgent:
    """A LangGraph-based conversational agent with multi-turn memory and tool access."""
    def __init__(self, tools: list = None, model_name: str = "gpt-4o-mini"):
        if "OPENAI_API_KEY" not in os.environ:
            raise ValueError("OPENAI_API_KEY environment variable is required.")
            
        self.tools = tools if tools else []
        self.llm = ChatOpenAI(model=model_name, temperature=0)
        
        if self.tools:
            self.llm_with_tools = self.llm.bind_tools(self.tools)
        else:
            self.llm_with_tools = self.llm

        self.app = self._build_graph()

    def _call_model(self, state: AgentState):
        messages = state["messages"]
        response = self.llm_with_tools.invoke(messages)
        return {"messages": [response]}

    def _should_continue(self, state: AgentState) -> str:
        last_message = state["messages"][-1]
        if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
            return "tools"
        return END

    def _build_graph(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("agent", self._call_model)
        
        if self.tools:
            tool_node = ToolNode(self.tools)
            workflow.add_node("tools", tool_node)
            workflow.add_edge("tools", "agent")
        
        workflow.add_edge(START, "agent")
        workflow.add_conditional_edges(
            "agent", 
            self._should_continue, 
            {"tools": "tools", END: END} if self.tools else {END: END}
        )
        
        memory = MemorySaver()
        return workflow.compile(checkpointer=memory)

    def run_cli(self, thread_id: str = "default_session"):
        print(f"Starting Conversational Agent [Session: {thread_id}]")
        print("Type 'exit' to quit.")
        config = {"configurable": {"thread_id": thread_id}}
        
        while True:
            try:
                user_input = input("\nYou: ").strip()
                if not user_input:
                    continue
                if user_input.lower() in ["quit", "exit"]:
                    break
                
                events = self.app.stream({"messages": [HumanMessage(content=user_input)]}, config, stream_mode="values")
                
                last_message = None
                for event in events:
                    last_message = event["messages"][-1]
                    if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
                        print(f" [Agent using tool: {last_message.tool_calls[0]['name']}]")
                        
                if last_message and last_message.type == "ai" and not getattr(last_message, 'tool_calls', None):
                     print(f"Assistant: {last_message.content}")

            except Exception as e:
                print(f"Error: {e}")
                break
