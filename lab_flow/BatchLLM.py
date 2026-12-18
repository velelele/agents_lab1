import json
import re

from lfx.custom.custom_component.component import Component
from lfx.io import MessageInput, Output
from lfx.schema.dataframe import DataFrame


class RequestRows(Component):
    name = "RequestRows"
    display_name = "Запросы для Batch Run"
    inputs = [MessageInput(name="request", display_name="Запрос", required=True)]
    outputs = [Output(name="result", display_name="Таблица", method="rows")]

    def rows(self) -> DataFrame:
        raw = self.request.text.split("|", 1)[1]
        packet = json.loads(raw)
        queries = [q.strip() for q in re.split(r"[;\n]", packet["text"]) if q.strip()]
        if not 1 <= len(queries) <= 6:
            queries = [""]
        return DataFrame([dict(packet=raw, query=q, prompt=f"Профиль: {packet['profile']}\nЗапрос: {q}")
                          for q in queries])
