# agents/analyzer.py
from .base_agent import BaseAgent, AgentMessage
import pandas as pd

class ClimateAnalyzerAgent(BaseAgent):
    def handle_message(self, msg: AgentMessage):
        payload = msg.content or {}
        if payload.get("action") == "analyze" or payload.get("action") == "data_ready":
            agg_json = payload.get("agg_df")
            if not agg_json:
                return []
            agg_df = pd.read_json(agg_json, orient='records')
            agg_df['timestamp'] = pd.to_datetime(agg_df['timestamp'])
            # pick frequent zone
            zone = agg_df['zone_id'].mode().iloc[0]
            model, mse = self.call_tool("train_prediction_model", agg_df, zone)
            dfz = agg_df[agg_df['zone_id']==zone].sort_values('timestamp')
            dfz['hour'] = dfz['timestamp'].dt.hour
            dfz['temp_lag1'] = dfz['avg_temp'].shift(1).fillna(method='bfill')
            dfz['temp_lag24'] = dfz['avg_temp'].shift(24).fillna(method='bfill')
            preds = self.call_tool("run_prediction_model", model, dfz, hours=24)
            # save model summary
            self.call_tool("memory_write_longterm", self.name, f"zone_model_{zone}", {"mse":mse})
            reply_to = payload.get("reply_to") or msg.sender
            return [AgentMessage(sender=self.name, receiver=reply_to, content={"action":"analysis_ready","zone_id":zone,"preds":preds,"mse":mse})]
        return []
