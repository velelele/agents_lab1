import json

from lfx.custom.custom_component.component import Component
from lfx.io import MessageInput, Output
from lfx.schema.message import Message


class KnowledgeSearch(Component):
    name = "KnowledgeSearch"
    display_name = "Knowledge · ChromaDB + E5"
    inputs = [MessageInput(name="request", display_name="Запрос", required=True)]
    outputs = [Output(name="result", display_name="Результат", method="respond")]

    async def respond(self) -> Message:
        from lab_flow.knowledge import knowledge

        packet = json.loads(self.request.text.split("|", 1)[1])
        return Message(text=await knowledge(packet))
