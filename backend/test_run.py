import asyncio
import httpx
import json

API_URL = "http://localhost:8000/api/v1/research/task"

async def test_workflow():
    async with httpx.AsyncClient(timeout=None) as client:
        # 1. Submit task
        response = await client.post(
            API_URL,
            json={"query": "我想要分析一下美国和伊朗当前战争局势对黄金走向的影响", "depth": "deep"}
        )
        data = response.json()
        task_id = data.get("task_id")
        print(f"[*] Task submitted: {task_id}")
        print(f"[*] Starting SSE stream reading...\n")
        
        # 2. Read SSE stream
        stream_url = f"http://localhost:8000/api/v1/research/stream/{task_id}"
        async with client.stream('GET', stream_url) as response:
            async for line in response.aiter_lines():
                if line:
                    if line.startswith("event:"):
                        event_type = line.split("event: ")[-1]
                        print(f"Event: {event_type}")
                    elif line.startswith("data:"):
                        event_data = line.split("data: ")[-1]
                        try:
                            parsed_data = json.loads(event_data)
                            print(f"Data: {json.dumps(parsed_data, indent=2, ensure_ascii=False)}\n")
                        except:
                            print(f"Data: {event_data}\n")

if __name__ == "__main__":
    asyncio.run(test_workflow())
