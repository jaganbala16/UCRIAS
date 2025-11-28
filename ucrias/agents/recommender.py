# agents/recommender.py
from .base_agent import BaseAgent, AgentMessage

class RecommendationAgent(BaseAgent):
    def handle_message(self, msg: AgentMessage):
        payload = msg.content or {}
        if payload.get("action") == "recommend" or payload.get("action") == "risk_ready":
            level = payload.get("level")
            zone = payload.get("zone_id")
            if level == "HIGH":
                suggestions = [
                    "Issue public heatwave advisory",
                    "Open cooling centers in high-risk zones",
                    "Implement temporary road-watering in selected locations",
                    "Advise vulnerable populations to stay hydrated and avoid outdoors 12-16h"
                ]
            elif level == "MEDIUM":
                suggestions = [
                    "Monitor sensors closely and prepare advisories",
                    "Recommend reduced outdoor labor around peak hours",
                    "Distribute water at transit hubs during afternoon"
                ]
            else:
                suggestions = ["Normal operations, continue monitoring."]
            self.call_tool("memory_write_longterm", self.name, f"rec_{zone}", {"level":level, "suggestions": suggestions})
            reply_to = payload.get("reply_to") or msg.sender
            return [AgentMessage(sender=self.name, receiver=reply_to, content={"action":"recommendation_ready","zone_id":zone,"suggestions":suggestions})]
        return []
