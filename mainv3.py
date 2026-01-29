import uvicorn
import shutil
import os
import httpx
import re
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from typing import Optional
from core.multimodal import FinsmartBrain
from qdrant_client import QdrantClient

# --- CONFIG ---
QDRANT_URL = "https://42cdf35b-ac5d-474a-a783-c96835d3e3cb.europe-west3-0.gcp.cloud.qdrant.io"
QDRANT_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.uimBBa-5yUfQF1EQa61Ikd-03AQKK9rNQ_h5VsIQmHw"
COLLECTION_NAME = "finsmart_products"
SCORE_THRESHOLD = 0.22

app = FastAPI(title="Finsmart Pro API")
brain = FinsmartBrain()

# We need a local client for the category check (it's faster than HTTP for this)
q_client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_KEY)

print("✅ Server Online!")


def extract_price_limit(text: str):
    if not text: return None
    match = re.search(r'(?i)(?:under|below|less than|<)\s*?(\d+)', text)
    return float(match.group(1)) if match else None


# --- NEW ENDPOINT: GET CATEGORIES FROM DB ---
@app.get("/categories")
async def get_categories():
    """
    Scans the database to find what topics are actually supported.
    """
    try:
        # We scroll through the first 500 points to see what categories exist
        # This is a 'sampling' method.
        scroll_result, _ = q_client.scroll(
            collection_name=COLLECTION_NAME,
            limit=500,
            with_payload=True
        )

        # Extract unique categories from the payload
        found_categories = set()
        for point in scroll_result:
            payload = point.payload
            # We look for 'category' (which we saved in ingest_data.py)
            cat = payload.get("category", payload.get("main_category", "Autre"))
            if cat:
                # Clean up: take only the first 2 words to keep tags short
                # e.g. "Men's Clothing T-shirts" -> "Men's Clothing"
                short_cat = " ".join(str(cat).split()[:2])
                found_categories.add(short_cat)

        return {"categories": list(found_categories)}
    except Exception as e:
        print(f"⚠️ Error fetching categories: {e}")
        return {"categories": []}


@app.post("/search_multimodal")
async def search(
        query_text: Optional[str] = Form(None),
        file: Optional[UploadFile] = File(None),
        input_type: str = Form(...)
):
    vector = []
    detected_info = ""
    price_filter = None

    try:
        if input_type == "image" and file:
            vector = brain.process_image(file.file)
            detected_info = "Image Analysis"
        elif input_type == "audio" and file:
            temp_filename = f"temp_{file.filename}"
            with open(temp_filename, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            vector, trans_text = brain.process_audio(temp_filename)
            detected_info = f"Audio: '{trans_text}'"
            price_filter = extract_price_limit(trans_text)
            if os.path.exists(temp_filename): os.remove(temp_filename)
        elif input_type == "text" and query_text:
            vector = brain.process_text(query_text)
            detected_info = query_text
            price_filter = extract_price_limit(query_text)

        search_payload = {
            "vector": vector,
            "limit": 10,
            "with_payload": True,
            "score_threshold": SCORE_THRESHOLD
        }

        if price_filter:
            search_payload["filter"] = {
                "must": [{"key": "price", "range": {"lte": price_filter}}]
            }
            detected_info += f" (Budget: < {price_filter})"

        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{QDRANT_URL}/collections/{COLLECTION_NAME}/points/search",
                json=search_payload,
                headers={"api-key": QDRANT_KEY},
                timeout=10.0
            )
            response.raise_for_status()
            raw_results = response.json()["result"]

        results = []
        for hit in raw_results:
            payload = hit.get("payload", {})
            results.append({
                "product_name": payload.get("product_name", "Unknown"),
                "price": payload.get("price", 0),
                "image_url": payload.get("image_url", ""),
                "score": hit.get("score", 0)
            })

        return {"detected_query": detected_info, "results": results}

    except Exception as e:
        print(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)