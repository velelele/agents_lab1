from mcp.server.fastmcp import FastMCP

from src import tools

server = FastMCP("Lab tools", host="127.0.0.1", port=8791, stateless_http=True, json_response=True)

for function in (
    tools.get_weather, tools.get_exchange_rate, tools.get_crypto_price,
    tools.get_stock_price, tools.get_device_status, tools.calculate,
    tools.get_current_time,
):
    server.tool()(function)

if __name__ == "__main__":
    server.run(transport="streamable-http")

