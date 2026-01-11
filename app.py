import json
import asyncio
from fastapi import FastAPI, Request
from sse_starlette.sse import EventSourceResponse
from pydantic import BaseModel
from src.agents import *


app = FastAPI(title="Real-time Deep Research Agent")

class ResearchRequest(BaseModel):
    query: str

@app.post("/research/stream")
async def stream_research(request: ResearchRequest):
    """
    Streams the state updates from LangGraph nodes as they happen.
    """
    graph = create_research_graph()
    
    initial_state = {
        "query": request.query,
        "safe_to_search": False,
        "search_results": [],
        "iteration_count": 0,
        "needs_more_info": False,
        "analysis": "",
        "final_report": ""
    }

    async def event_generator():
        # graph.astream returns updates as each node finishes
        # Note: Since we are using local Ollama, we wrap the sync call in an executor
        # or use the async version of the graph invoke.
        try:
            for event in graph.stream(initial_state, stream_mode="updates"):
                # 'event' is a dict like {'searcher': {'search_results': [...]}}
                node_name = list(event.keys())[0]
                data = event[node_name]
                # Format the message for the frontend
                yield {
                    "event": "node_update",
                    "data": json.dumps({
                        "node": node_name,
                        "status": f"Completed {node_name}",
                        # Send a snippet of the data so the user knows progress is happening
                        "preview": str(data)[:200] + "..." 
                    })
                }
                
                # If the final report is ready in the writer node, send it specifically
                if "final_report" in data:
                    yield {
                        "event": "final_result",
                        "data": data["final_report"]
                    }
        except Exception as e:
            yield {"event": "error", "data": str(e)}

    return EventSourceResponse(event_generator())

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)