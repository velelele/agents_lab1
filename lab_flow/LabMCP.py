import json

from lfx.custom.custom_component.component import Component
from lfx.io import DataFrameInput, Output
from lfx.schema.message import Message


class LabMCP(Component):
    name = "LabMCP"
    display_name = "MCP Tools · FastMCP"
    inputs = [DataFrameInput(name="request", display_name="Планы", required=True)]
    outputs = [Output(name="result", display_name="Результат", method="respond")]

    async def respond(self) -> Message:
        from lab_flow import agent

        rows = self.request.to_dict(orient="records")
        packet = json.loads(rows[0]["packet"])
        if not rows[0]["query"]:
            return Message(text="Пришлите от одного до шести запросов через точку с запятой.")
        plans = []
        for row in rows:
            try:
                plan = json.loads(row["model_response"])
            except (TypeError, ValueError):
                plan = {}
            plans.append((row["query"], plan if isinstance(plan, dict) else {}))
        packet["plans"] = plans
        return Message(text=await agent.execute(packet))
