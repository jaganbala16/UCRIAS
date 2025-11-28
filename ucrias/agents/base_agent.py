# agents/base_agent.py
from dataclasses import dataclass, field
from typing import Optional, Dict, Callable, List, Any
import uuid, datetime

@dataclass
class AgentMessage:
    sender: str
    receiver: Optional[str]
    content: dict
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = field(default_factory=lambda: datetime.datetime.utcnow().isoformat()+'Z')

class BaseAgent:
    def __init__(self, name: str, tools: Dict[str, Callable] = None, logger=None):
        self.name = name
        self.tools = tools or {}
        self.inbox: List[AgentMessage] = []
        self.logger = logger

    def receive(self, msg: AgentMessage):
        if self.logger:
            self.logger.log_trace(self.name, "Received message", {"from": msg.sender, "id": msg.id})
        self.inbox.append(msg)

    def process(self) -> List[AgentMessage]:
        out = []
        while self.inbox:
            msg = self.inbox.pop(0)
            if self.logger:
                self.logger.log_trace(self.name, "Processing message", {"id": msg.id})
            res = self.handle_message(msg)
            if res:
                out.extend(res)
        return out

    def handle_message(self, msg: AgentMessage) -> List[AgentMessage]:
        raise NotImplementedError

    def call_tool(self, tool_name: str, *args, **kwargs):
        if self.logger:
            self.logger.log_trace(self.name, "Calling tool", {"tool": tool_name})
        if tool_name not in self.tools:
            raise ValueError(f"Tool {tool_name} missing")
        return self.tools[tool_name](*args, **kwargs)
