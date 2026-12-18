import json
from pathlib import Path

from lfx.components.input_output.chat import ChatInput
from lfx.components.input_output.chat_output import ChatOutput
from lfx.components.flow_controls.conditional_router import ConditionalRouterComponent
from lab_flow.ProfileMemory import ProfileMemory
from lab_flow.KnowledgeSearch import KnowledgeSearch
from lab_flow.BatchLLM import RequestRows
from lab_flow.Qwen import Qwen
from lab_flow.agent import PLAN
from lfx.components.llm_operations.batch_run import BatchRunComponent
from lab_flow.LabMCP import LabMCP

nodes, edges = [], []


def node(component, x, y):
    component.set_id(f"{component.name or type(component).__name__}-lab0{len(nodes)}")
    obj = component.to_frontend_node()
    obj.update(type="genericNode", position=dict(x=x, y=y))
    nodes.append(obj)
    return obj


def connect(src, dst, output="result", field="request", kind="Message"):
    template = dst["data"]["node"]["template"][field]
    handles = dict(
        sourceHandle=dict(dataType=src["data"]["type"], id=src["id"], name=output, output_types=[kind]),
        targetHandle=dict(fieldName=field, id=dst["id"], inputTypes=template["input_types"], type=template["type"]),
    )
    encoded = {key: json.dumps(value, separators=(",", ":")).replace('"', "œ") for key, value in handles.items()}
    edges.append(dict(id=f"edge-{len(edges)}", source=src["id"], target=dst["id"], data=handles, **encoded))


chat = node(ChatInput(), 0, 220)
memory = node(ProfileMemory(), 400, 220)
router = node(ConditionalRouterComponent(), 800, 100)
template = router["data"]["node"]["template"]
template["operator"]["value"] = "starts with"
template["match_text"]["value"] = "knowledge|"
rag = node(KnowledgeSearch(), 1200, 0)
rows = node(RequestRows(), 1200, 480)
model = node(Qwen(), 1200, 800)
batch = node(BatchRunComponent(), 1600, 480)
fields = batch["data"]["node"]["template"]
fields["model"].update(input_types=["LanguageModel"], value="connect_other_models")
fields["column_name"]["value"] = "prompt"
fields["system_message"]["value"] = PLAN
fields["batch_size"]["value"] = 2
mcp = node(LabMCP(), 2000, 480)
connect(chat, memory, "message")
connect(memory, router, field="input_text")
connect(router, rag, "true_result")
connect(router, rows, "false_result")
connect(rows, batch, field="df", kind="Table")
connect(model, batch, field="model", kind="LanguageModel")
connect(batch, mcp, output="batch_results", kind="Table")
connect(rag, node(ChatOutput(), 1600, 0), field="input_value")
connect(mcp, node(ChatOutput(), 2400, 480), field="input_value")
flow = dict(name="Ассистент Qwen", description="Память, RAG и FastMCP", is_component=False,
            data=dict(nodes=nodes, edges=edges, viewport=dict(x=20, y=60, zoom=0.55)))
folder = Path(__file__).parent / "flows"
folder.mkdir(exist_ok=True)
(folder / "assistant.json").write_text(json.dumps(flow, ensure_ascii=False, indent=2), encoding="utf-8")
