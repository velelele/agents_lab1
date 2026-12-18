from langchain_openai import ChatOpenAI
from lfx.custom.custom_component.component import Component
from lfx.field_typing import LanguageModel
from lfx.io import Output


class Qwen(Component):
    name = "Qwen"
    display_name = "Qwen · llama.cpp"
    inputs = []
    outputs = [Output(name="result", display_name="Модель", method="model")]

    def model(self) -> LanguageModel:
        return ChatOpenAI(base_url="http://127.0.0.1:8792/v1", api_key="local",
                          model="qwen", temperature=0, max_tokens=280, timeout=120,
                          model_kwargs={"response_format": {"type": "json_object"}})
