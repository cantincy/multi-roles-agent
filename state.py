from enum import Enum
from typing import TypedDict, Annotated, List

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages


class Role(Enum):
    Yi = "易大师"
    Ying = "小樱"


class AgentState(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]
    user_input: str
    role: Role
