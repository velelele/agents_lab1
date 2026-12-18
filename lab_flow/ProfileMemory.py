import json

from lfx.custom.custom_component.component import Component
from lfx.io import MessageInput, Output
from lfx.schema.message import Message


class ProfileMemory(Component):
    name = "ProfileMemory"
    display_name = "Memory · Qwen + SQLite"
    inputs = [MessageInput(name="request", display_name="Запрос", required=True)]
    outputs = [Output(name="result", display_name="Результат", method="respond")]

    async def respond(self) -> Message:
        from lab_flow import agent

        return Message(text=await agent.remember(self.request.text.strip(), self.graph.session_id or "default"))
