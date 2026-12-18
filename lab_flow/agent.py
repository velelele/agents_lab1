import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from src.fact_extractor import EXTRACTION_SYSTEM_PROMPT, FACT_KEYS, rule_based_extract
from src.request_router import classify_request, weather_city

ROOT = Path(__file__).resolve().parents[1]


async def ask(system, text, structured=False):
    payload = dict(model="qwen", temperature=0, max_tokens=280, messages=[
        {"role": "system", "content": system},
        {"role": "user", "content": text},
    ])
    if structured:
        payload["response_format"] = {"type": "json_object"}
    async with httpx.AsyncClient(timeout=120, trust_env=False) as client:
        response = await client.post("http://127.0.0.1:8792/v1/chat/completions", json=payload)
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        return json.loads(content) if structured else content


async def remember(text, session):
    facts = {}
    if re.search(r"меня зовут|моё имя|живу в|проживаю|интересуюсь|люблю|предпочитаю|моя цель", text, re.I) and "?" not in text:
        raw = await ask(EXTRACTION_SYSTEM_PROMPT, text, True)
        facts = {k: v for k, v in raw.items() if k in FACT_KEYS and isinstance(v, str)
                 and v.strip() and v.casefold() in text.casefold()}
        facts.update(rule_based_extract(text))
    with closing(sqlite3.connect(ROOT / ".runtime/profile.db")) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS profile (sid TEXT, field TEXT, value TEXT, PRIMARY KEY(sid,field))")
        db.executemany("INSERT OR REPLACE INTO profile VALUES (?,?,?)",
                       [(session, k, v) for k, v in facts.items()])
        profile = dict(db.execute("SELECT field,value FROM profile WHERE sid=?", (session,)))
    route = classify_request(text)
    return route + "|" + json.dumps(dict(text=text, profile=profile, saved=facts), ensure_ascii=False)


PLAN = """Выбери действие. Верни JSON {"tool":"имя","value":"аргумент"}.
get_weather: город в именительном падеже, get_exchange_rate: USD/EUR/CNY,
get_crypto_price: BTC/ETH, get_stock_price: тикер, calculate: выражение,
get_device_status: прибор, get_current_time: Europe/Moscow.
Если инструмент не нужен, верни {"tool":"chat","value":"ответ по-русски с учётом профиля"}."""


async def execute(packet):
    if packet["saved"]:
        return "Запомнил: " + ", ".join(packet["saved"].values())
    if re.search("как меня зовут|где я живу|что ты (знаешь|помнишь) обо мне", packet["text"], re.I):
        return "Профиль: " + (", ".join(packet["profile"].values()) or "пока пуст")
    plans = packet["plans"]
    if isinstance(plans, str):
        return plans
    results = []
    async with streamablehttp_client("http://127.0.0.1:8791/mcp") as streams:
        async with ClientSession(streams[0], streams[1]) as client:
            await client.initialize()
            schema = {t.name: next(iter(t.inputSchema["properties"])) for t in (await client.list_tools()).tools}
            for query, plan in plans:
                tool, value = plan.get("tool"), str(plan.get("value", ""))
                if classify_request(query) == "weather":
                    tool = "get_weather"
                    value = weather_city(query, packet["profile"].get("city", ""))
                    if not value:
                        results.append("Укажите город.")
                        continue
                if tool == "chat":
                    results.append(value)
                elif tool not in schema or not value:
                    results.append("Уточните запрос.")
                elif tool == "calculate" and (len(value) > 80 or "**" in value or "^" in value):
                    results.append("Для калькулятора используйте короткое выражение без степеней.")
                else:
                    result = await client.call_tool(tool, {schema[tool]: value})
                    results.append(f"{result.content[0].text} · MCP ({tool})")
    return "\n\n".join(results)

