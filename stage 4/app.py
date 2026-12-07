import os
from contextlib import asynccontextmanager
from typing import Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from database import GateDatabase
from lpr_service import LPRService

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "lpr_gate.db")
CAPTURES_DIR = os.path.join(BASE_DIR, "captures")
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
INDEX_HTML = os.path.join(TEMPLATES_DIR, "index.html")

os.makedirs(CAPTURES_DIR, exist_ok=True)
os.makedirs(TEMPLATES_DIR, exist_ok=True)

if not os.path.exists(INDEX_HTML):
    print(f"⚠️ فایل index.html در این مسیر وجود ندارد:\n   {INDEX_HTML}")

db = GateDatabase(DB_PATH)
lpr_service = LPRService(db=db, captures_dir=CAPTURES_DIR)


@asynccontextmanager
async def lifespan(app: FastAPI):
    lpr_service.start()
    try:
        yield
    finally:
        lpr_service.stop()


app = FastAPI(title="LPR Gate Management Panel - Phase 4", lifespan=lifespan)
app.mount("/captures", StaticFiles(directory=CAPTURES_DIR), name="captures")


class VisitUpdateRequest(BaseModel):
    plate: Optional[str] = None
    vehicle_category: Optional[str] = None
    driver_name: Optional[str] = None
    operation_type: Optional[str] = None
    notes: Optional[str] = None
    manual_waybills: Optional[str] = None
    waybill_ids: Optional[list[int]] = None
    status: Optional[str] = None
    needs_review: Optional[bool] = None
    rematch_on_plate_change: bool = True


class ManualVisitRequest(BaseModel):
    plate: str
    direction: str = "IN"
    driver_name: Optional[str] = ""
    operation_type: Optional[str] = None
    manual_waybills: Optional[str] = ""
    notes: Optional[str] = ""


@app.get("/")
def serve_index():
    if not os.path.exists(INDEX_HTML):
        raise HTTPException(
            status_code=500,
            detail=f"فایل رابط کاربری پیدا نشد. لطفاً index.html را در این مسیر قرار دهید: {INDEX_HTML}",
        )
    return FileResponse(INDEX_HTML)


@app.get("/video_feed")
def video_feed():
    return StreamingResponse(
        lpr_service.mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/dashboard")
def get_dashboard(limit: int = 100):
    return {
        "summary": db.get_summary_stats(),
        "live": lpr_service.get_live_stats(),
        "visits": db.get_visits(limit=limit),
    }


@app.get("/api/reference")
def get_reference():
    return db.get_reference_data()


@app.put("/api/visits/{visit_id}")
def update_visit(visit_id: int, req: VisitUpdateRequest):
    updated = db.update_visit(visit_id, req.model_dump(exclude_unset=True))
    if not updated:
        raise HTTPException(status_code=404, detail="رکورد تردد پیدا نشد")
    return {"ok": True, "visit": updated}


@app.post("/api/visits/{visit_id}/force-exit")
def force_exit(visit_id: int):
    updated = db.force_exit_visit(visit_id)
    if not updated:
        raise HTTPException(status_code=404, detail="رکورد تردد پیدا نشد")
    return {"ok": True, "visit": updated}


@app.post("/api/visits/manual")
def create_manual_visit(req: ManualVisitRequest):
    if not req.plate.strip():
        raise HTTPException(status_code=400, detail="پلاک الزامی است")
    res = db.create_manual_visit(req.model_dump())
    return {"ok": True, "event": res}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=False)