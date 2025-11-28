# ucrias_main.py
from pathlib import Path
from tools.data_tools import generate_synthetic_urban_sensor_data, load_sensor_csv, save_json
from tools.ml_tools import aggregate_zone_temperatures, train_prediction_model, run_prediction_model
from tools.viz_tools import generate_visualization
from tools.approval_tools import approval_required_action
from memory.memory_db import MemoryDB
from agents.collector import DataCollectorAgent
from agents.analyzer import ClimateAnalyzerAgent
from agents.risk import RiskAssessmentAgent
from agents.recommender import RecommendationAgent
from agents.coordinator import CoordinatorAgent
from agents.base_agent import AgentMessage
import logging
import json

# set paths
OUTPUT = Path("./ucrias_outputs")
OUTPUT.mkdir(parents=True, exist_ok=True)

# simple tracer logger (lightweight)
class SimpleTracer:
    def __init__(self):
        self.traces = []
        self.metrics = {}
    def log_trace(self, agent_name, message, payload=None):
        import datetime
        rec = {"time": datetime.datetime.utcnow().isoformat()+"Z", "agent": agent_name, "message": message, "payload": payload or {}}
        self.traces.append(rec)
    def save(self, path):
        with open(path, "w") as f:
            json.dump({"traces": self.traces, "metrics": self.metrics}, f, indent=2)

tracer = SimpleTracer()

# memory
mem = MemoryDB(str(OUTPUT/"memory.db"))

# tools registry (functions that agents call)
tools_registry = {
    "load_sensor_data": lambda p=None: load_sensor_csv(str(OUTPUT/"synthetic_sensors.csv")),
    "aggregate_zone_temperatures": aggregate_zone_temperatures,
    "train_prediction_model": train_prediction_model,
    "run_prediction_model": run_prediction_model,
    "generate_visualization": lambda agg_df, zone, preds: generate_visualization(agg_df, zone, preds, OUTPUT),
    "approval_required_action": approval_required_action,
    # memory write helpers:
    "memory_write_longterm": lambda agent, key, val: mem.write_longterm(agent, key, val),
    "memory_write_session": lambda sid, content: mem.write_session(sid, content)
}

# instantiate agents (they receive the shared tools and tracer via tools that call memory or by closure)
collector = DataCollectorAgent("DataCollector", tools=tools_registry, logger=tracer)
analyzer = ClimateAnalyzerAgent("ClimateAnalyzer", tools=tools_registry, logger=tracer)
risk = RiskAssessmentAgent("RiskAgent", tools=tools_registry, logger=tracer)
recommender = RecommendationAgent("RecommendationAgent", tools=tools_registry, logger=tracer)
# coordinator keeps them
agents = {
    "DataCollector": collector,
    "ClimateAnalyzer": analyzer,
    "RiskAgent": risk,
    "RecommendationAgent": recommender
}
coord = CoordinatorAgent("Coordinator", agents_map=agents, tools=None, logger=tracer)
agents["Coordinator"] = coord

# ensure synthetic data exists
generate_synthetic_urban_sensor_data(output_dir=OUTPUT, num_sensors=24, days=10)

# run pipeline
coord.receive(AgentMessage(sender="user", receiver="Coordinator", content={"action":"run_pipeline"}))
coord.process()
coord.run_event_loop()

# after run save traces and produce a simple report
traces_path = OUTPUT / "traces_metrics.json"
tracer.save(str(traces_path))

# attempt to create final visual using last saved models in memory
lt = mem.read_longterm()
models = [m for m in lt if m["key"].startswith("zone_model_")]
if models:
    last = models[-1]
    zone = last["key"].replace("zone_model_","")
    agg = aggregate_zone_temperatures(load_sensor_csv(str(OUTPUT/"synthetic_sensors.csv")))
    model, mse = train_prediction_model(agg, zone)
    if model:
        dfz = agg[agg["zone_id"]==zone].sort_values("timestamp")
        dfz['hour'] = dfz['timestamp'].dt.hour
        dfz['temp_lag1'] = dfz['avg_temp'].shift(1).fillna(method='bfill')
        dfz['temp_lag24'] = dfz['avg_temp'].shift(24).fillna(method='bfill')
        preds = run_prediction_model(model, dfz, hours=24)
        generate_visualization(agg, zone, preds, OUTPUT)

# write a simple report
with open(OUTPUT/"report.json","w") as f:
    json.dump({"generated_at":str(__import__("datetime").datetime.utcnow()), "longterm_count": len(lt), "traces": len(tracer.traces)}, f, indent=2)

print("Run complete. Outputs in:", OUTPUT.resolve())
