import asyncio
from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import get_db, RunEvent

router = APIRouter(tags=["Streaming"])

@router.get("/{run_id}/stream")
async def stream_pipeline_events(run_id: str, db: AsyncSession = Depends(get_db)):
    """
    Streams LangGraph pipeline events using Server-Sent Events (SSE).
    """
    async def event_generator():
        last_event_id = 0
        
        while True:
            # Query for new events since last poll
            result = await db.execute(
                select(RunEvent)
                .where(RunEvent.run_id == run_id)
                .where(RunEvent.id > last_event_id)
                .order_by(RunEvent.id.asc())
            )
            events = result.scalars().all()
            
            for event in events:
                last_event_id = event.id
                payload_str = event.payload_json if event.payload_json is not None else {}
                import json
                data = json.dumps({"type": event.event_type, "payload": payload_str})
                yield f"data: {data}\n\n"
                
                # Close stream if terminal event reached
                if event.event_type in ["PIPELINE_COMPLETED", "PIPELINE_FAILED", "PIPELINE_PARTIAL_SUCCESS"]:
                    return
                    
            await asyncio.sleep(1) # Poll every second to prevent DB overload
            
            # Since we maintain the generator, we need to refresh the session 
            # so we get fresh data from SQLite
            await db.commit() 
            
    return StreamingResponse(event_generator(), media_type="text/event-stream")
