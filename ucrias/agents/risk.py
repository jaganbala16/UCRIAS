# agents/risk.py
from .base_agent import BaseAgent, AgentMessage

class RiskAssessmentAgent(BaseAgent):
    def handle_message(self, msg: AgentMessage):
        payload = msg.content or {}
        if payload.get("action") == "assess_risk" or payload.get("action") == "analysis_ready":
            zone = payload.get("zone_id")
            preds = payload.get("preds", [])
            if not preds:
                # no preds -> low
                level = "LOW"
                score = 0.0
            else:
                threshold = 36.0
                high_hours = sum(1 for p in preds if p >= threshold)
                score = high_hours / max(len(preds),1)
                if score > 0.5:
                    level = "HIGH"
                elif score > 0.2:
                    level = "MEDIUM"
                else:
                    level = "LOW"
            # save to memory
            self.call_tool("memory_write_longterm", self.name, f"risk_{zone}", {"risk_score":score, "level":level})
            reply_to = payload.get("reply_to") or msg.sender
            return [AgentMessage(sender=self.name, receiver=reply_to, content={"action":"risk_ready","zone_id":zone,"level":level,"risk_score":score})]
        return []
