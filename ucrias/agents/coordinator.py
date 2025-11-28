# agents/coordinator.py
from .base_agent import BaseAgent, AgentMessage

class CoordinatorAgent(BaseAgent):
    def __init__(self, name, agents_map, tools=None, logger=None):
        super().__init__(name, tools=tools, logger=logger)
        self.agents = agents_map

    def send_to(self, agent_name, msg):
        if agent_name in self.agents:
            self.agents[agent_name].receive(msg)
        else:
            raise KeyError(f"Agent {agent_name} not found")

    def run_event_loop(self, max_cycles=100):
        cycle = 0
        while cycle < max_cycles:
            any_output = False
            for name, agent in self.agents.items():
                outs = agent.process()
                for out in outs:
                    any_output = True
                    if out.receiver:
                        # route
                        if out.receiver in self.agents:
                            self.agents[out.receiver].receive(out)
                        else:
                            # if receiver is 'Coordinator' or external, handle here
                            if out.receiver == self.name:
                                self.receive(out)
                            else:
                                # ignore or log
                                pass
            cycle += 1
            if not any_output:
                break

    def handle_message(self, msg: AgentMessage):
        payload = msg.content or {}
        action = payload.get("action")
        if action == "start_pipeline" or action == "run_pipeline":
            # instruct collector
            self.send_to("DataCollector", AgentMessage(sender=self.name, receiver="DataCollector", content={"action":"collect","reply_to":"ClimateAnalyzer"}))
            # process events
            self.run_event_loop()
        return []
