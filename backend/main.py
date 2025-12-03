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
from services.llm import LLMMappingError
from pydantic import ValidationError
import re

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

def _normalize_token(text: Any) -> str:
    if text is None:
        return ""
    s = str(text).strip().lower()
    s = re.sub(r"[_\-\./]+", " ", s)
    s = re.sub(r"\\s+", " ", s)
    return s

def _header_tokens() -> List[str]:
    return [
        # identifiers
        "order", "order #", "order no", "order number", "po", "po #", "io number", "io #",
        "style", "style code", "style no", "style name",
        # core fields
        "fabric", "fabric spec", "color", "colour", "quantity", "qty", "total qty",
        # schedule/milestones
        "cut", "cutting", "feeding", "sewing", "vap", "printing", "embroidery",
        "washing", "finishing", "qc", "inspection", "packing", "shipment", "shipping",
        "ex factory", "ex-factory", "exfactory", "etd", "eta", "delivery", "handover date",
        "plan date", "planned date", "planed date", "supplier", "reqd wt", "plan qty"
    ]

def _detect_header_row(content: bytes, max_scan_rows: int = 8) -> Optional[int]:
    try:
        probe = pd.read_excel(BytesIO(content), header=None, nrows=max_scan_rows)
    except Exception:
        return None
    tokens = set(_header_tokens())
    best_row = None
    best_score = 0
    for idx in range(min(max_scan_rows, len(probe))):
        row = probe.iloc[idx].tolist()
        norms = [_normalize_token(x) for x in row if str(x).strip() != ""]
        # Score: count of cells that match or contain any known header token
        score = 0
        for cell in norms:
            for t in tokens:
                if t in cell:
                    score += 1
                    break
        if score > best_score:
            best_score = score
            best_row = idx
    # Require at least 3 matches to trust as header
    if best_row is not None and best_score >= 3:
        return best_row
    return None

# Date utilities
def _parse_iso_date_str(value: Optional[str]) -> Optional[datetime]:
    if value is None:
        return None
    try:
        # Accept YYYY-MM-DD or full ISO; only date is needed
        s = str(value).strip()
        if not s:
            return None
        d = pd.to_datetime(s, errors="coerce", dayfirst=True)
        if pd.isna(d):
            return None
        return pd.Timestamp(d).to_pydatetime()
    except Exception:
        return None

def _is_plausible_date_str(value: Optional[str]) -> bool:
    dt = _parse_iso_date_str(value)
    if not dt:
        return False
    # Allow range roughly 2015..2035
    return datetime(2015, 1, 1) <= dt <= datetime(2035, 12, 31)

# Group helpers for propagating fields within variants of same order/style
def _norm_key(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    s = str(value).strip().lower()
    return s or None

def _propagate_group_fields(records: List[Dict[str, Any]], fields: Optional[List[str]] = None) -> None:
    """
    Propagate group-level fields (e.g., style, fabric, supplier) across variants.
    Grouping strategy (in order):
    1) order_number only
    2) style only
    3) (style, order_number)
    First non-empty value within a group is used as canonical.
    In-place modification of records.
    """
    fields = fields or ["fabric", "style", "supplier"]

    def collectCanonical(key_func):
        canons: Dict[Any, Optional[str]] = {}
        for rec in records:
            key = key_func(rec)
            if key is None:
                continue
            for f in fields:
                val = rec.get(f)
                if isinstance(val, str):
                    val = val.strip()
                # initialize container
                if key not in canons:
                    canons[key] = {}
                # type: ignore[assignment]
                if f not in canons[key] or (not canons[key][f] and val):
                    if val:
                        canons[key][f] = val
                    else:
                        canons[key].setdefault(f, None)
        return canons  # Dict[key, Dict[field, value]]

    # Build canonical maps
    order_canons = collectCanonical(lambda r: _norm_key(r.get("order_number")))
    style_canons = collectCanonical(lambda r: _norm_key(r.get("style")))
    both_canons = collectCanonical(lambda r: (_norm_key(r.get("style")), _norm_key(r.get("order_number"))) if (_norm_key(r.get("style")) is not None or _norm_key(r.get("order_number")) is not None) else None)

    # Apply propagation
    for rec in records:
        order_key = _norm_key(rec.get("order_number"))
        style_key = _norm_key(rec.get("style"))
        both_key = (style_key, order_key) if (style_key is not None or order_key is not None) else None
        for f in fields:
            current = rec.get(f)
            if current not in (None, "", "N/A", "n/a"):
                continue
            candidate = None
            if order_key is not None and order_key in order_canons and f in order_canons[order_key]:
                candidate = order_canons[order_key][f]
            if candidate is None and style_key is not None and style_key in style_canons and f in style_canons[style_key]:
                candidate = style_canons[style_key][f]
            if candidate is None and both_key is not None and both_key in both_canons and f in both_canons[both_key]:
                candidate = both_canons[both_key][f]
            if candidate:
                rec[f] = candidate

# Compute lifecycle status from milestone dates
def _compute_status_from_dates(dates: Dict[str, Optional[str]]) -> str:
    """
    Rules:
    - If shipping/shipment/ex_factory date is present and in the past or today => completed
    - Else if any plausible milestone date exists => in_production
    - Else => pending
    """
    if not isinstance(dates, dict) or not dates:
        return "pending"
    today = datetime.utcnow().date()

    # Completed if any ship-like milestone is <= today
    for key in ("shipping", "shipment", "ex_factory"):
        v = dates.get(key)
        dt = _parse_iso_date_str(v)
        if dt and dt.date() <= today:
            return "completed"

    # Any plausible milestone present => in_production
    any_plausible = any(_is_plausible_date_str(v) for v in dates.values())
    if any_plausible:
        return "in_production"

    return "pending"

# Helper to determine if a document is publishable (good enough to show on dashboard)
# ToDO:  API flag data-quality views instead of hard-filtering.
def _is_publishable(doc: Dict[str, Any]) -> bool:
    """
    Criteria:
    - At least one of order_number or style present (non-empty), OR
    - quantity is a positive integer, OR
    - at least two plausible milestone dates present, OR
    - a plausible 'shipping'/'shipment'/'ex_factory' date present
    """
    order_number = (doc.get("order_number") or "").strip() if isinstance(doc.get("order_number"), str) else doc.get("order_number")
    style = (doc.get("style") or "").strip() if isinstance(doc.get("style"), str) else doc.get("style")
    quantity = doc.get("quantity")
    dates = doc.get("dates") or {}
    has_identifier = bool(order_number) or bool(style)
    has_quantity = isinstance(quantity, int) and quantity > 0
    plausible_dates = 0
    if isinstance(dates, dict):
        for v in dates.values():
            if _is_plausible_date_str(v):
                plausible_dates += 1
    has_two_plausible = plausible_dates >= 2
    ship_candidates = [dates.get("shipping"), dates.get("shipment"), dates.get("ex_factory")]
    has_ship_like = any(_is_plausible_date_str(v) for v in ship_candidates)
    return bool(has_identifier or has_quantity or has_two_plausible or has_ship_like)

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
        # Read excel into DataFrame with header auto-detection
        hdr_idx = _detect_header_row(content_bytes)
        if hdr_idx is None:
            df = pd.read_excel(BytesIO(content_bytes))
        else:
            df = pd.read_excel(BytesIO(content_bytes), header=hdr_idx)
        if df.empty:
            raise HTTPException(status_code=400, detail="No rows found in the uploaded sheet.")
        # Drop fully empty columns/rows
        df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")
        if df.empty:
            raise HTTPException(status_code=400, detail="No usable data after cleaning the sheet.")
        headers: List[str] = [str(c) if c is not None else "" for c in list(df.columns)]
        # Heuristic: if many 'Unnamed' headers, attempt to shift header row down by 1
        if headers and sum(1 for h in headers if str(h).startswith("Unnamed")) > max(2, len(headers) // 2):
            try:
                df_alt = pd.read_excel(BytesIO(content_bytes), header=1)
                df_alt = df_alt.dropna(axis=0, how="all").dropna(axis=1, how="all")
                if not df_alt.empty:
                    df = df_alt
                    headers = [str(c) if c is not None else "" for c in list(df.columns)]
            except Exception:
                pass

        # Canonical fields we care about
        core_fields: List[str] = [
            "order_number",
            "style",
            "fabric",
            "supplier",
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
            "supplier": ["supplier", "vendor"],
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
        # Dev/prod safety: require LLM to be configured for header mapping; fail fast with 503
        if not (service and service.is_configured()):
            raise LLMMappingError("OpenAI service not configured")
        mapping = map_headers_to_fields(
            headers=headers,
            target_fields=target_fields,
            service=service,
            synonyms=synonyms,
            guidelines=guidelines,
            require_llm=True,
        )
        # Post-process ambiguous mappings:
        # If schedule-like columns exist and 'Fabric' mapped to material 'fabric', remap to 'fabric_in'
        schedule_like_present = any(v in {"cutting", "sewing", "printing"} for v in mapping.values() if v)
        if schedule_like_present and "Fabric" in mapping and mapping.get("Fabric") == "fabric":
            mapping["Fabric"] = "fabric_in"

        # Forward-fill identifiers commonly merged in sheets (style/fabric) to cover variant rows
        try:
            fabric_cols = [h for h, t in mapping.items() if t == "fabric" and h in df.columns]
            for col in fabric_cols:
                df[col] = df[col].ffill()
        except Exception:
            # Non-fatal; continue without ffill
            pass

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
                            ts = pd.to_datetime(value, errors="coerce", dayfirst=True)
                            if pd.isna(ts):
                                parsed_date = None
                            else:
                                candidate = ts.date().isoformat()
                                # Only keep plausible dates
                                parsed_date = candidate if _is_plausible_date_str(candidate) else None
                        except Exception:
                            parsed_date = None
                    doc.setdefault("dates", {})[target] = parsed_date
                else:
                    # Anything unmapped falls under metadata
                    doc["metadata"][target] = value

            # Skip non-item rows: require at least one identifier or any milestone date present
            if not any(doc.get(k) for k in ["order_number", "style"]) and not any(
                v for v in doc.get("dates", {}).values()
            ):
                continue

            # Compute status from dates
            doc["status"] = _compute_status_from_dates(doc.get("dates", {}))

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

        # Propagate style/fabric/supplier across variant groups
        _propagate_group_fields(records, fields=["style", "fabric", "supplier"])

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
    except LLMMappingError as e:
        logger.error(f"LLM required for mapping but unavailable/failing: {e}")
        raise HTTPException(status_code=503, detail="LLM mapping unavailable. Please try again later.")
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
    Note: For the dashboard, non-publishable items are filtered out by default.
    DEV-ONLY behavior for the assignment — in a real deployment, prefer a query
    parameter or role-based access to include/exclude such items.
    """
    if db is None:
        raise HTTPException(status_code=500, detail="Database not initialized.")

    query: Dict[str, Any] = {}
    if style:
        query["style"] = style
    if status:
        query["status"] = status

    collection = db.get_collection("production_items")

    # Stream all matching docs, but only count/paginate publishable ones
    cursor = collection.find(query).sort("_id", 1)
    items: List[ProductionItem] = []
    total_publishable = 0

    async for doc in cursor:
        # Map Mongo _id to id string field
        mongo_id = doc.get("_id")
        if mongo_id is not None:
            doc["id"] = str(mongo_id)
            del doc["_id"]
        # Ensure status is computed from dates if missing/invalid
        st = doc.get("status")
        if st not in {"draft", "pending", "in_production", "completed", "cancelled"}:
            doc["status"] = _compute_status_from_dates(doc.get("dates", {}))
        # Coerce to pydantic model (handles dates normalization)
        try:
            item = ProductionItem(**doc)
            payload = item.model_dump(mode="python")
            # Filter out non-publishable before returning to dashboard
            if not _is_publishable(payload):
                continue
            # Publishable: update total and page selection
            total_publishable += 1
            if total_publishable > skip and len(items) < limit:
                items.append(item)
        except Exception:
            # Skip documents that fail validation rather than breaking the whole response
            logger.warning("Skipping document due to validation failure", extra={"id": doc.get("id")})
            continue

    return ProductionItemsResponse(
        items=items,
        total=total_publishable,
        skip=skip,
        limit=limit,
    )

@app.delete("/api/production-items/cleanup")
async def cleanup_production_items():
    """
    DEV-ONLY: Delete non-publishable items from the database to keep demo data clean.
    Returns the number of deleted documents.
    IMPORTANT: Protect or remove this endpoint in production.
    """
    if db is None:
        raise HTTPException(status_code=500, detail="Database not initialized.")
    collection = db.get_collection("production_items")
    # Iterate and find non-publishable IDs
    cursor = collection.find({})
    docs = await cursor.to_list(length=10000)
    to_delete_ids: List[Any] = []
    for d in docs:
        # Do not mutate original doc when checking
        check_doc = dict(d)
        if "_id" in check_doc:
            check_doc["id"] = str(check_doc["_id"])
            del check_doc["_id"]
        try:
            item = ProductionItem(**check_doc)
            payload = item.model_dump(mode="python")
            # Sanitize implausible dates before deciding
            if isinstance(payload.get("dates"), dict):
                for k, v in list(payload["dates"].items()):
                    if not _is_plausible_date_str(v):
                        payload["dates"][k] = None
            publishable = _is_publishable(payload)
        except Exception:
            # If it doesn't validate, treat as non-publishable
            publishable = False
        if not publishable:
            to_delete_ids.append(d.get("_id"))
    deleted_count = 0
    if to_delete_ids:
        result = await collection.delete_many({"_id": {"$in": to_delete_ids}})
        deleted_count = getattr(result, "deleted_count", 0)
    return {"deleted": deleted_count}

@app.post("/api/production-items/sanitize")
async def sanitize_production_items():
    """
    DEV-ONLY: Sanitize documents by nulling implausible milestone dates outside 2015..2035.
    Returns number of documents updated and fields nulled.
    IMPORTANT: Protect or remove this endpoint in production.
    """
    if db is None:
        raise HTTPException(status_code=500, detail="Database not initialized.")
    collection = db.get_collection("production_items")
    cursor = collection.find({})
    docs = await cursor.to_list(length=10000)
    updated_docs = 0
    nulled_fields = 0
    for d in docs:
        dates = d.get("dates")
        if not isinstance(dates, dict):
            continue
        to_unset: Dict[str, Any] = {}
        for k, v in dates.items():
            if v is not None and not _is_plausible_date_str(v):
                to_unset[f"dates.{k}"] = ""
        if to_unset:
            # Use $set to null those fields
            set_payload = {path: None for path in to_unset.keys()}
            await collection.update_one({"_id": d["_id"]}, {"$set": set_payload})
            updated_docs += 1
            nulled_fields += len(set_payload)
    return {"updated_documents": updated_docs, "nulled_fields": nulled_fields}

@app.post("/api/production-items/backfill-fabric")
async def backfill_fabric():
    """
    DEV-ONLY: Backfill missing fabric values within groups (style, order_number).
    Uses the first non-empty fabric within each group as canonical.
    Returns number of documents updated.
    """
    if db is None:
        raise HTTPException(status_code=500, detail="Database not initialized.")
    collection = db.get_collection("production_items")
    cursor = collection.find({})
    docs = await cursor.to_list(length=10000)
    # Build group canonical fabric
    group_to_fabric: Dict[tuple, Optional[str]] = {}
    for d in docs:
        style = _norm_key(d.get("style"))
        order_no = _norm_key(d.get("order_number"))
        if style is None and order_no is None:
            continue
        key = (style, order_no)
        fab = d.get("fabric")
        if isinstance(fab, str):
            fab = fab.strip()
        if key not in group_to_fabric or (not group_to_fabric[key] and fab):
            if fab:
                group_to_fabric[key] = fab
            else:
                group_to_fabric.setdefault(key, None)
    # Update missing fabrics
    updated = 0
    for d in docs:
        style = _norm_key(d.get("style"))
        order_no = _norm_key(d.get("order_number"))
        if style is None and order_no is None:
            continue
        key = (style, order_no)
        current = d.get("fabric")
        if current in (None, "", "N/A", "n/a"):
            canonical = group_to_fabric.get(key)
            if canonical:
                await collection.update_one({"_id": d["_id"]}, {"$set": {"fabric": canonical}})
                updated += 1
    return {"updated": updated}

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