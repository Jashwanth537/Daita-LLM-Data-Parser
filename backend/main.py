from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from motor.motor_asyncio import AsyncIOMotorClient
from typing import List, Dict, Any, Optional
from datetime import datetime
import os
import logging
from contextlib import asynccontextmanager
from fastapi.exceptions import RequestValidationError
from starlette.requests import Request
from dotenv import load_dotenv
from openai_client import OpenAIService
from models import ProductionItem, ProductionItemsResponse, ProductionStatus
import pandas as pd
from io import BytesIO
from services.llm import map_headers_to_fields
from pydantic import ValidationError

# Load environment variables from .env if present
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# MongoDB connection
MONGODB_URL = os.getenv("MONGODB_URL", "mongodb://admin:pass1234@localhost:27017/production?authSource=admin")
client: Optional[AsyncIOMotorClient] = None
db = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    global client, db
    try:
        client = AsyncIOMotorClient(MONGODB_URL)
        db = client.production
        await client.server_info()  # Test connection
        logger.info("Connected to MongoDB successfully")
    except Exception as e:
        logger.error(f"Failed to connect to MongoDB: {e}")

    # Initialize OpenAI service and attach to app state
    try:
        app.state.openai_service = OpenAIService()
        if app.state.openai_service.is_configured():
            logger.info("OpenAI service configured")
        else:
            logger.warning("OpenAI service not configured (missing API key?)")
    except Exception as e:
        logger.error(f"Failed to initialize OpenAI service: {e}")
        app.state.openai_service = None

    yield

    # Shutdown
    if client:
        client.close()
        logger.info("Disconnected from MongoDB")

# Create FastAPI app
app = FastAPI(
    title="Production Planning Parser API",
    description="API for parsing and managing production planning data",
    version="1.0.0",
    lifespan=lifespan
)

# Configure CORS
origins = os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global exception handlers
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    logger.warning(f"Validation error at {request.url}: {exc.errors()}")
    return JSONResponse(
        status_code=422,
        content={"detail": exc.errors()},
    )

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    # Preserve original HTTPException status code and detail
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail},
    )
 
@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception(f"Unhandled error at {request.url}: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Production Planning Parser API",
        "status": "running",
        "version": "1.0.0"
    }

@app.get("/api/openai-test")
async def openai_test(prompt: Optional[str] = None):
    """
    Test endpoint to verify OpenAI client configuration and get a simple response.
    """
    service = getattr(app.state, "openai_service", None)
    configured = bool(service and service.is_configured())
    if not configured:
        return {"configured": False, "response": None}

    test_prompt = prompt or "Say 'hello' in one short sentence."
    result = service.simple_chat(test_prompt)
    # Trim response for safety
    trimmed = (result or "")[:500]
    return {"configured": True, "response": trimmed}

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        # Check MongoDB connection
        if client:
            await client.server_info()
            mongo_status = "connected"
        else:
            mongo_status = "disconnected"
    except:
        mongo_status = "error"

    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "mongodb": mongo_status
    }

@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    """
    Upload and parse production planning sheet
    """
    # Validate file type
    if not file.filename.endswith(('.xlsx', '.xls')):
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Please upload an Excel file (.xlsx or .xls)"
        )

    try:
        content_bytes = await file.read()
        if not content_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        # Read excel into DataFrame
        df = pd.read_excel(BytesIO(content_bytes))
        if df.empty:
            raise HTTPException(status_code=400, detail="No rows found in the uploaded sheet.")
        # Drop fully empty columns/rows
        df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")
        if df.empty:
            raise HTTPException(status_code=400, detail="No usable data after cleaning the sheet.")
        headers: List[str] = [str(c) if c is not None else "" for c in list(df.columns)]

        # Canonical fields we care about
        core_fields: List[str] = [
            "order_number",
            "style",
            "fabric",
            "color",
            "quantity",
            "status",
        ]
        date_fields: List[str] = [
            "fabric_in",
            "cutting",
            "sewing",
            "washing",
            "printing",
            "embroidery",
            "finishing",
            "qc",
            "packing",
            "shipment",
            "shipping",
            "ex_factory",
            "etd",
            "eta",
            "delivery",
        ]
        target_fields: List[str] = core_fields + date_fields

        # Helpful synonyms for heuristic fallback
        synonyms: Dict[str, List[str]] = {
            "order_number": ["po", "po number", "order no", "order id", "purchase order", "po#", "po no."],
            "style": ["style no", "style code", "style name", "style#", "model", "article"],
            "fabric": ["material", "fabrication", "fabric type"],
            "color": ["colour", "clr"],
            "quantity": ["qty", "order qty", "total qty", "quantity pcs", "pcs", "units", "qty pcs"],
            "status": ["state", "progress", "stage", "current status"],
            "fabric_in": ["fabric in", "fabric arrival", "fabric eta", "fabric date"],
            "cutting": ["cut", "cut date", "cutting date"],
            "sewing": ["sew", "stitching", "sewing date"],
            "washing": ["wash", "washing date"],
            "printing": ["print", "printing date"],
            "embroidery": ["embro", "embroidery date"],
            "finishing": ["finish", "finishing date"],
            "qc": ["quality control", "inspection", "inspection date", "qc date"],
            "packing": ["pack", "packing date"],
            "shipment": ["shipment date", "shipment", "dispatch"],
            "shipping": ["ship", "ship date", "shipping date"],
            "ex_factory": ["ex factory", "ex-factory", "exfactory"],
            "etd": ["etd", "departure"],
            "eta": ["eta", "arrival"],
            "delivery": ["delivery date", "deliver", "delivered"],
        }

        guidelines = (
            "Map spreadsheet headers to canonical fields. "
            "For milestone columns, map to the closest stage name (e.g., 'cutting', 'sewing', 'shipping'). "
            "Return strict JSON only."
        )

        service = getattr(app.state, "openai_service", None)
        mapping = map_headers_to_fields(
            headers=headers,
            target_fields=target_fields,
            service=service,
            synonyms=synonyms,
            guidelines=guidelines,
        )

        # Normalize status values to enum where possible
        def normalize_status(value: Any) -> Optional[str]:
            if value is None:
                return None
            text = str(value).strip().lower()
            if not text:
                return None
            if text in {"draft"}:
                return "draft"
            if text in {"pending", "on hold", "awaiting", "queued"}:
                return "pending"
            if text in {"in production", "in_production", "wip", "processing", "production"}:
                return "in_production"
            if text in {"completed", "done", "finished"}:
                return "completed"
            if text in {"cancelled", "canceled"}:
                return "cancelled"
            return None

        # Build documents
        records: List[Dict[str, Any]] = []
        for _, row in df.iterrows():
            doc: Dict[str, Any] = {
                "metadata": {},
                "variants": [],
                "dates": {},
                "created_at": datetime.utcnow(),
                "updated_at": datetime.utcnow(),
            }
            # Assign mapped fields
            for original_header, target in mapping.items():
                if not target:
                    continue
                value = row.get(original_header, None)
                if pd.isna(value):
                    value = None
                if target in core_fields:
                    if target == "quantity":
                        try:
                            if value is None or value == "":
                                doc["quantity"] = None
                            else:
                                # pandas might deliver float for numeric cells
                                doc["quantity"] = int(float(value))
                        except Exception:
                            doc["quantity"] = None
                    elif target == "status":
                        doc["status"] = normalize_status(value)
                    else:
                        doc[target] = None if value is None else str(value).strip()
                elif target in date_fields:
                    # Parse to ISO date string (YYYY-MM-DD) or None
                    parsed_date: Optional[str] = None
                    if value is not None and str(value).strip():
                        try:
                            ts = pd.to_datetime(value, errors="coerce")
                            if pd.isna(ts):
                                parsed_date = None
                            else:
                                parsed_date = ts.date().isoformat()
                        except Exception:
                            parsed_date = None
                    doc.setdefault("dates", {})[target] = parsed_date
                else:
                    # Anything unmapped falls under metadata
                    doc["metadata"][target] = value

            # Coerce to ProductionItem for validation where possible
            try:
                item = ProductionItem(**doc)
                # Convert back to plain dict suitable for Mongo
                as_dict = item.model_dump(mode="python")
                # Ensure Mongo-safe types:
                # - Convert date objects in dates mapping to ISO strings
                # - Convert enum status to its value
                if isinstance(as_dict.get("dates"), dict):
                    safe_dates: Dict[str, Any] = {}
                    for k, v in as_dict["dates"].items():
                        if isinstance(v, datetime):
                            safe_dates[k] = v.date().isoformat()
                        elif hasattr(v, "isoformat"):
                            try:
                                safe_dates[k] = v.isoformat()
                            except Exception:
                                safe_dates[k] = None
                        else:
                            safe_dates[k] = v
                    as_dict["dates"] = safe_dates
                st = as_dict.get("status")
                if st is not None and hasattr(st, "value"):
                    as_dict["status"] = st.value
            except ValidationError:
                # If validation fails, still attempt to store minimal doc
                as_dict = doc
            records.append(as_dict)

        if not records:
            raise HTTPException(status_code=400, detail="No valid rows found to insert.")

        # Persist to MongoDB
        if db is None:
            raise HTTPException(status_code=500, detail="Database not initialized.")
        collection = db.get_collection("production_items")
        result = await collection.insert_many(records)

        return JSONResponse(
            status_code=200,
            content={
                "message": "File processed successfully",
                "filename": file.filename,
                "inserted_count": len(result.inserted_ids),
                "mapped_headers": mapping,
            },
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Failed to process upload: {e}")
        raise HTTPException(status_code=500, detail="Failed to process uploaded file.")

@app.get("/api/production-items", response_model=ProductionItemsResponse)
async def get_production_items(
    skip: int = 0,
    limit: int = 100,
    style: Optional[str] = None,
    status: Optional[str] = None
):
    """
    Get production line items with optional filtering
    """
    if db is None:
        raise HTTPException(status_code=500, detail="Database not initialized.")

    query: Dict[str, Any] = {}
    if style:
        query["style"] = style
    if status:
        query["status"] = status

    collection = db.get_collection("production_items")

    # Total matching before pagination
    total_count = await collection.count_documents(query)

    # Fetch page of documents
    cursor = collection.find(query).skip(skip).limit(limit)
    docs = await cursor.to_list(length=limit)

    items: List[ProductionItem] = []
    for doc in docs:
        # Map Mongo _id to id string field
        mongo_id = doc.get("_id")
        if mongo_id is not None:
            doc["id"] = str(mongo_id)
            del doc["_id"]
        # Coerce to pydantic model (handles dates normalization)
        try:
            items.append(ProductionItem(**doc))
        except Exception:
            # Skip documents that fail validation rather than breaking the whole response
            logger.warning("Skipping document due to validation failure", extra={"id": doc.get("id")})
            continue

    return ProductionItemsResponse(
        items=items,
        total=total_count,
        skip=skip,
        limit=limit,
    )

@app.get("/api/production-items/{item_id}", response_model=ProductionItem)
async def get_production_item(item_id: str):
    """
    Get a specific production item by ID
    """
    # TODO: Implement database query logic
    return ProductionItem(
        id=item_id,
        order_number="PO-001",
        style="STYLE-ABC",
        fabric="100% Cotton",
        color="Navy Blue",
        quantity=1000,
        status="in_production",
        dates={
            "fabric": "2024-01-15",
            "cutting": "2024-01-20",
            "sewing": "2024-01-25",
            "shipping": "2024-02-01"
        },
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow()
    )

@app.delete("/api/production-items/{item_id}")
async def delete_production_item(item_id: str):
    """
    Delete a production item
    """
    # TODO: Implement database deletion logic
    return {
        "message": f"Item {item_id} deleted successfully",
        "id": item_id
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)