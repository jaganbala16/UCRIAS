# agents/collector.py
from .base_agent import BaseAgent, AgentMessage
import pandas as pd

class DataCollectorAgent(BaseAgent):
    def handle_message(self, msg: AgentMessage):
        payload = msg.content or {}
        if payload.get("action") == "collect":
            path = payload.get("path")
            if path:
                df = self.call_tool("load_sensor_data", path)
            else:
                df = self.call_tool("load_sensor_data", None)
            agg = self.call_tool("aggregate_zone_temperatures", df)
            # store session summary
            self.call_tool("memory_write_session", msg.id, {"agent": self.name, "agg_rows": len(agg)})
            reply_to = payload.get("reply_to")
            if reply_to:
                return [AgentMessage(sender=self.name, receiver=reply_to, content={"action":"data_ready", "agg_df": agg.to_json(orient='records')})]
        return []
