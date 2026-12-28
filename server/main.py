import base64
import hashlib
import json
import os
import re
import time
from typing import Literal

import cv2
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI
from pydantic import Field

from db import Base, DB_NAME, DB_TYPE, SessionLocal, engine
from models import MedicineScan, ScanCache
from schemas import (
    MedicineInfo,
    MedicineResponse,
    SafetyMatch,
    SafetyMedicineLLMOutput,
    SafetyMedicineResponse,
)

# 1. Basic setup
load_dotenv(override=True)
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

api_key = os.getenv("NVIDIA_API_KEY")
if not api_key:
    raise RuntimeError("NVIDIA_API_KEY .env ya Render Environment me missing hai.")

NVIDIA_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=api_key,
    timeout=25.0,
    max_retries=0,  # Double retry rokne ke liye retry hamara helper karega
)

DEFAULT_LANGUAGE = "hinglish"
MAX_IMAGE_SIZE = 5 * 1024 * 1024  # 5 MB
DEFAULT_WARNING = (
    "Yeh jaankari sirf samajhne ke liye hai. "
    "Koi bhi dawai lene se pehle apne doctor se zaroor salah lein."
)
NOT_MEDICINE_DEFAULT_MSG = (
    "Yeh kisi dawai se related photo ya naam nahi hai. "
    "Kripya medicine ka patta (strip), tablet, syrup bottle/shishi, "
    "cream/ointment tube, ya sahi dawai ka naam scan/search karein."
)


# 2. Strict Medicine-Only Gatekeeper schemas (schemas.py ko bina edit kiye wrap karta hai)
VALID_MEDICINE_TYPE = Literal[
    "tablet_strip",
    "bottle_syrup",
    "cream_ointment",
    "drops_inhaler",
    "injection_sachet",
    "medicine_name",
    "not_medicine",
]
GATE_FIELDS = {"is_medicine", "detected_type", "rejection_reason"}


class GeneralMedicineGateOutput(MedicineInfo):
    is_medicine: bool = Field(
        ...,
        description=(
            "True sirf tab jab photo ya text clearly kisi asli dawai ka ho "
            "(patta/strip, tablet, capsule, medicine bottle/syrup/shishi, "
            "cream/ointment/gel tube, drops, inhaler, injection/vial, sachet/ORS, "
            "medicine box, ya real medicine brand/salt naam). Baaki sabke liye false."
        ),
    )
    detected_type: VALID_MEDICINE_TYPE = Field(
        ...,
        description="Medicine category chuno, ya non-medicine ke liye 'not_medicine'.",
    )
    rejection_reason: str = Field(
        ...,
        description=(
            "Agar is_medicine false hai to 1 chhoti simple Hinglish line me batao kya dikha. "
            "True hone par empty string ''."
        ),
    )


class SafetyMedicineGateOutput(SafetyMedicineLLMOutput):
    is_medicine: bool = Field(
        ...,
        description=(
            "True sirf tab jab photo ya text clearly kisi asli dawai ka ho "
            "(patta/strip, tablet, capsule, medicine bottle/syrup/shishi, "
            "cream/ointment/gel tube, drops, inhaler, injection/vial, sachet/ORS, "
            "medicine box, ya real medicine brand/salt naam). Baaki sabke liye false."
        ),
    )
    detected_type: VALID_MEDICINE_TYPE = Field(
        ...,
        description="Medicine category chuno, ya non-medicine ke liye 'not_medicine'.",
    )
    rejection_reason: str = Field(
        ...,
        description=(
            "Agar is_medicine false hai to 1 chhoti simple Hinglish line me batao kya dikha. "
            "True hone par empty string ''."
        ),
    )


# 3. Database helpers (medicine_scans + scan_cache, fail-open design)
_db_ready = False
_ocr_engine = None


def init_db() -> bool:
    global _db_ready
    if _db_ready:
        return True
    try:
        Base.metadata.create_all(bind=engine)
        _db_ready = True
        print(f"[MediScan] DB ready ({DB_TYPE}: {DB_NAME})")
        return True
    except Exception as e:
        print(f"[MediScan] DB init warning: {e}")
        return False


def normalize_composition(value) -> str:
    if isinstance(value, list):
        return ", ".join(str(x).strip() for x in value if str(x).strip())
    return str(value or "").strip()


def normalize_list(value) -> list[str]:
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def row_to_medicine_response(row: MedicineScan, from_cache: bool) -> dict:
    return MedicineResponse(
        scan_id=row.id,
        language=row.language or DEFAULT_LANGUAGE,
        scan_type=row.scan_type or "text",
        from_cache=from_cache,
        medicine_name=row.medicine_name,
        composition=normalize_composition(row.composition),
        uses=normalize_list(row.uses),
        general_dosage=row.general_dosage or "",
        side_effects=normalize_list(row.side_effects),
        precautions=normalize_list(row.precautions),
        voice_script=row.voice_script or "",
        disclaimer=row.disclaimer or DEFAULT_WARNING,
    ).model_dump()


def get_general_from_medicine_scans(norm_name: str) -> dict | None:
    if not norm_name or not init_db():
        return None
    db = SessionLocal()
    try:
        row = (
            db.query(MedicineScan)
            .filter(
                MedicineScan.normalized_name == norm_name[:255],
                MedicineScan.language == DEFAULT_LANGUAGE,
            )
            .order_by(MedicineScan.id.desc())
            .first()
        )
        return row_to_medicine_response(row, from_cache=True) if row else None
    except Exception as e:
        print(f"[MediScan] medicine_scans read warning: {e}")
        return None
    finally:
        db.close()


def save_general_to_medicine_scans(med_data: MedicineInfo, scan_type: str) -> dict:
    """medicine_scans me clean row save karta hai (duplicate avoid karke)."""
    norm_name = clean_text(med_data.medicine_name)[:255]
    if init_db():
        db = SessionLocal()
        try:
            existing = (
                db.query(MedicineScan)
                .filter(
                    MedicineScan.normalized_name == norm_name,
                    MedicineScan.language == DEFAULT_LANGUAGE,
                )
                .order_by(MedicineScan.id.desc())
                .first()
            )
            if existing:
                return row_to_medicine_response(existing, from_cache=False)

            new_row = MedicineScan(
                normalized_name=norm_name,
                medicine_name=med_data.medicine_name.strip()[:255],
                language=DEFAULT_LANGUAGE,
                scan_type=scan_type,
                identification_status="identified",
                composition=med_data.composition,
                uses=med_data.uses,
                general_dosage=med_data.general_dosage,
                side_effects=med_data.side_effects,
                precautions=med_data.precautions,
                voice_script=med_data.voice_script,
                disclaimer=med_data.disclaimer,
            )
            db.add(new_row)
            db.commit()
            db.refresh(new_row)
            return row_to_medicine_response(new_row, from_cache=False)
        except Exception as e:
            db.rollback()
            print(f"[MediScan] medicine_scans save warning: {e}")
        finally:
            db.close()

    # Fail-open fallback agar kisi pal DB unreachable ho
    return MedicineResponse(
        scan_id=0,
        language=DEFAULT_LANGUAGE,
        scan_type=scan_type,
        from_cache=False,
        **med_data.model_dump(),
    ).model_dump()


def get_from_scan_cache(cache_key: str) -> dict | None:
    if not init_db():
        return None
    db = SessionLocal()
    try:
        row = db.get(ScanCache, cache_key)
        if not row:
            return None
        data = json.loads(row.data_json)
        if "from_cache" in data:
            data["from_cache"] = True
        return data
    except Exception as e:
        print(f"[MediScan] scan_cache read warning: {e}")
        return None
    finally:
        db.close()


def save_to_scan_cache(
    cache_key: str,
    medicine_name: str,
    data: dict,
    detected_type: str = "",
) -> None:
    if not init_db():
        return
    db = SessionLocal()
    try:
        payload = json.dumps(data, ensure_ascii=False)
        existing = db.get(ScanCache, cache_key)
        if existing:
            existing.medicine_name = medicine_name[:255]
            existing.detected_type = detected_type[:50]
            existing.data_json = payload
        else:
            db.add(
                ScanCache(
                    cache_key=cache_key[:255],
                    medicine_name=medicine_name[:255],
                    detected_type=detected_type[:50],
                    data_json=payload,
                )
            )
        db.commit()
    except Exception as e:
        db.rollback()
        print(f"[MediScan] scan_cache save warning: {e}")
    finally:
        db.close()


init_db()


# 4. Helpers: Pre-Checks, Smart QR, Resize & Cache Keys
def clean_text(text: str) -> str:
    return " ".join((text or "").lower().strip().split())


def safe_name_part(text: str) -> str:
    cleaned = clean_text(text)
    if len(cleaned) <= 120:
        return cleaned
    return hashlib.sha256(cleaned.encode()).hexdigest()[:32]


PAYMENT_PATTERN = re.compile(
    r"\b(upi|bhim|gpay|paytm|phonepe|qrcode)\b"
    r"|upi://|@(paytm|ybl|oksbi|okaxis|okhdfcbank|ibl|axl|apl|upi|waicici|wahdfcbank)\b",
    re.IGNORECASE,
)
BLOCK_PHRASES = (
    "google pay",
    "qr code",
    "scan and pay",
    "scan & pay",
    "accepted here",
    "payment accepted",
    "accepts payment",
    "merchant id",
)
OBVIOUS_CHAT_WORDS = {
    "hi", "hii", "hello", "hey", "namaste", "bye", "ok", "okay",
    "thanks", "thank you", "test", "testing", "kaise ho", "kya haal hai",
    "good morning", "good evening", "good night",
}


def is_payment_text(text: str) -> bool:
    if not text:
        return False
    low = text.lower()
    return bool(PAYMENT_PATTERN.search(low)) or any(p in low for p in BLOCK_PHRASES)


def is_obvious_non_medicine_query(text: str) -> tuple[bool, str]:
    cleaned = clean_text(text)
    if not cleaned:
        return False, ""
    if is_payment_text(cleaned):
        return True, "Yeh payment QR ya non-medicine text hai. Kripya sahi dawai ka naam daalein."
    if not re.search(r"[a-zA-Z]", cleaned):
        return True, "Sirf number ya symbol dawai ka naam nahi hota. Kripya sahi medicine ka naam daalein."
    if cleaned in OBVIOUS_CHAT_WORDS:
        return True, NOT_MEDICINE_DEFAULT_MSG
    return False, ""


def check_ai_medicine_gate(parsed: dict) -> tuple[bool, str, str]:
    if not isinstance(parsed, dict):
        return False, NOT_MEDICINE_DEFAULT_MSG, "not_medicine"

    raw_flag = parsed.get("is_medicine")
    if isinstance(raw_flag, str):
        is_med = raw_flag.strip().lower() == "true"
    elif isinstance(raw_flag, bool):
        is_med = raw_flag
    else:
        is_med = False

    detected_type = str(parsed.get("detected_type", "")).strip().lower()
    med_name = str(parsed.get("medicine_name", "")).strip()
    comp = str(parsed.get("composition", "")).strip()
    reason = str(parsed.get("rejection_reason", "")).strip()

    if (not is_med) or detected_type == "not_medicine":
        return False, reason or NOT_MEDICINE_DEFAULT_MSG, "not_medicine"

    if (
        not med_name
        or med_name.lower() in {"n/a", "na", "none", "null", "unknown", "not a medicine", "not_medicine"}
        or is_payment_text(med_name)
        or is_payment_text(comp)
    ):
        return False, reason or NOT_MEDICINE_DEFAULT_MSG, "not_medicine"

    return True, "", detected_type


def check_image(image_bytes: bytes) -> dict:
    img = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return {"valid": False, "status": "invalid", "message": "Image open nahi ho rahi."}

    h, w = img.shape
    if w < 300 or h < 300:
        return {"valid": False, "status": "low_resolution", "message": "Image resolution bahut low hai."}

    try:
        scale = min(1000 / max(h, w), 1.0)
        scan = (
            cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else img
        )
        nh, nw = scan.shape
        detector = cv2.QRCodeDetector()
        _, thresh = cv2.threshold(scan, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        for candidate in (scan, thresh):
            decoded, points, _ = detector.detectAndDecode(candidate)
            if decoded and is_payment_text(decoded):
                return {
                    "valid": False,
                    "status": "qr_code",
                    "message": "Yeh payment QR code hai, dawai nahi. Kripya medicine photo upload karein.",
                }
            if points is not None and len(points) > 0:
                _, _, bw, bh = cv2.boundingRect(points.reshape(-1, 2).astype(np.float32))
                if (
                    bw > 0
                    and bh > 0
                    and (bw * bh) / max(nh * nw, 1) >= 0.08
                    and 0.60 <= (bw / bh) <= 1.60
                ):
                    return {
                        "valid": False,
                        "status": "qr_code",
                        "message": "Yeh QR code hai, dawai nahi. Kripya medicine photo upload karein.",
                    }
    except Exception as e:
        print(f"[MediScan] QR check skipped: {e}")

    if cv2.Laplacian(img, cv2.CV_64F).var() < 50:
        return {
            "valid": False,
            "status": "blurry",
            "message": "Image blurry hai. Kripya clear photo upload karein.",
        }

    return {"valid": True}


def resize_image(
    image_bytes: bytes,
    fallback_mime: str = "image/jpeg",
    max_side: int = 1024,
    quality: int = 80,
) -> tuple[bytes, str]:
    img = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return image_bytes, fallback_mime
    h, w = img.shape[:2]
    scale = min(max_side / max(h, w), 1.0)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return (buf.tobytes(), "image/jpeg") if ok else (image_bytes, fallback_mime)


def parse_conditions(raw: str) -> list[str]:
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except (json.JSONDecodeError, TypeError):
        pass
    return []


def extract_json(raw: str) -> str:
    text = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if start != -1 and end > start else text


def make_cache_key(
    typed_name: str,
    image_bytes: bytes,
    is_safety: bool,
    problem: str,
    conditions: list[str],
    meds_or_allergy: str,
) -> tuple[str, str]:
    if is_safety:
        conds = ",".join(sorted(clean_text(c) for c in conditions))
        profile = f"{clean_text(problem)}|{conds}|{clean_text(meds_or_allergy)}"
        profile_hash = hashlib.sha256(profile.encode()).hexdigest()[:16]
        prefix = f"safety:{profile_hash}"
    else:
        prefix = "general"

    name_part = safe_name_part(typed_name)
    if image_bytes:
        img_hash = hashlib.sha256(image_bytes).hexdigest()
        key = f"{prefix}:img:{img_hash}:{name_part}" if name_part else f"{prefix}:img:{img_hash}"
    else:
        key = f"{prefix}:name:{name_part}"

    return prefix, key


# 5. RapidOCR Fallback & NVIDIA Retry Helpers
def get_ocr_engine():
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR

        _ocr_engine = RapidOCR()
    return _ocr_engine


def extract_text_local_ocr(image_bytes: bytes) -> str:
    try:
        img = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return ""
        h, w = img.shape[:2]
        scale = min(1280 / max(h, w), 1.0)
        if scale < 1.0:
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

        result, _ = get_ocr_engine()(img)
        if not result:
            return ""

        lines = [
            str(item[1]).strip()
            for item in result
            if len(item) >= 3 and str(item[1]).strip() and float(item[2]) >= 0.45
        ]
        return " ".join(lines).strip()
    except ImportError:
        print("[MediScan] rapidocr-onnxruntime installed nahi hai (Linux/Render par chalega).")
        return ""
    except Exception as e:
        print(f"[MediScan] Local OCR error: {e}")
        return ""


def is_transient_nvidia_error(err: Exception) -> bool:
    msg = str(err).lower()
    keywords = (
        "503",
        "502",
        "504",
        "content safety screening",
        "temporarily unavailable",
        "service unavailable",
        "overloaded",
    )
    return any(k in msg for k in keywords)


def call_nvidia_with_retry(request_fn, max_retries: int = 2, base_delay: float = 1.0):
    last_error = None
    for attempt in range(max_retries + 1):
        try:
            return request_fn()
        except Exception as e:
            last_error = e
            if (not is_transient_nvidia_error(e)) or attempt == max_retries:
                raise
            wait_sec = base_delay * (2 ** attempt)
            print(f"[NVIDIA retry {attempt + 1}/{max_retries}] 503/temp error, {wait_sec}s wait...")
            time.sleep(wait_sec)
    raise last_error


def call_nvidia_completion(
    prompt: str,
    user_content,
    schema_name: str,
    schema_dict: dict,
    temp: float,
    max_tokens: int,
) -> str:
    def _do_request():
        return client.chat.completions.create(
            model=NVIDIA_MODEL,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": user_content},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": schema_name, "schema": schema_dict},
            },
            temperature=temp,
            max_tokens=max_tokens,
            extra_body={"reasoning_effort": "none"},
        )

    response = call_nvidia_with_retry(_do_request, max_retries=2, base_delay=1.0)
    return response.choices[0].message.content or ""


# 6. Prompts (Strict Medicine-Only Gatekeeper + Simple Hinglish)
STRICT_GATE_RULES = (
    "SABSE PEHLA AUR ZARURI RULE (STRICT MEDICINE-ONLY FILTER):\n"
    "Sirf yeh items ALLOW karo (is_medicine = true):\n"
    "- tablet_strip: dawai ka patta / blister strip / box / loose goli ya capsule jiska label ya imprint saaf ho\n"
    "- bottle_syrup: medicine bottle, syrup, tonic, suspension, ya liquid shishi\n"
    "- cream_ointment: medicated cream, ointment, gel, balm, ya spray tube\n"
    "- drops_inhaler: eye/ear/nasal drops, inhaler, ya rotacap\n"
    "- injection_sachet: injection vial/ampoule, ORS/powder sachet\n"
    "- medicine_name: kisi asli medicine brand ya generic/salt ka naam (jaise Dolo 650, Paracetamol, "
    "Pan-D, Omez, Moxovas 0.2, Augmentin, Crocin, Digene, Betnovate, Shelcal, Volini, Eno, Becosules — "
    "chhoti spelling ya OCR galti ho to bhi sahi pehchankar is_medicine = true rakho!)\n\n"
    "In SABKO REJECT karo (is_medicine = false, detected_type = 'not_medicine'):\n"
    "- Payment QR, ID card (Aadhaar/PAN), bill/receipt, bank slip, kitab/notes\n"
    "- Insan/selfie, janwar, paudha, khana-peena, fruits, cold drink, chai\n"
    "- Cosmetics (lipstick, shampoo, facewash, sabun, perfume, normal moisturizer)\n"
    "- Kapde, bike/car, laptop/phone, diwar, pen, ya koi bhi non-medicine cheez\n"
    "- General sawal, gibberish text, ya aisi photo jisme kuch padha hi na jaa sake\n\n"
    "Agar is_medicine = false ho:\n"
    "- detected_type = 'not_medicine'\n"
    "- rejection_reason me 1 chhoti simple Hinglish line likho\n"
    "- baaki medicine string fields me '' (aur list fields me []) rakhna.\n\n"
)

SYSTEM_PROMPT = (
    STRICT_GATE_RULES
    + "Agar is_medicine = true hai, to tum ek helpful medical assistant ho jo dawai ki jaankari "
    "bilkul aasan bol-chaal wali Hinglish me samjhata hai.\n"
    "- Kathin Urdu ya shuddh Hindi shabd mat likho (doctor ki salah, kidney, liver, pregnant mahila, doodh pilane wali maa, goli use karo).\n"
    "- uses: 1-2 aasan lines me sirf isi dawai ka asli kaam.\n"
    "- general_dosage: kitni goli/dose, din me kitni baar, kab leni hai. High-risk/Rx dawai ho to likho: 'Iski dose sirf doctor ki salah se hi lein.'\n"
    "- side_effects: 3-4 aam side effects.\n"
    "- precautions: 3 zaroori savdhaniyan.\n"
    "- voice_script: sirf yeh field aasan Devanagari Hindi me 2 chhoti lines me (naam + kaam, phir dose/doctor salah).\n"
    f"- disclaimer: '{DEFAULT_WARNING}'"
)


def build_safety_prompt(problem: str, conditions: list[str], meds_or_allergy: str) -> str:
    cond_text = ", ".join(conditions) if conditions else "None"
    meds_text = meds_or_allergy.strip() or "None"
    return (
        SYSTEM_PROMPT
        + "\n\nSAFETY CHECK (sirf jab is_medicine = true ho; agar false ho to safety_color='red' aur is_problem_match=false bhar do):\n"
        f"- Problem: {problem}\n- Conditions: {cond_text}\n- Allergy/Current meds: {meds_text}\n"
        "- safety_color='green': problem se match aur koi conflict nahi.\n"
        "- safety_color='yellow': partial match, same salt double-dose risk, ya saved condition caution.\n"
        "- safety_color='red': mismatch, direct allergy, ya serious condition clash.\n"
        "- red/yellow par bhi asli medicine ke uses, general_dosage, side_effects, precautions zaroor bharo.\n"
        "- composition_warning: same salt overlap ho to naam likho, warna ''.\n"
        "- final_warning: 1-2 line ki clear Hinglish warning.\n"
        "- voice_script (Devanagari): pehle match status+reason, phir use/side effect, phir doctor warning."
    )


# 7. Routes
@app.get("/")
def health_check():
    return {
        "status": "ok",
        "service": "MediScan AI",
        "database_type": DB_TYPE,
        "database_name": DB_NAME,
        "tables": [MedicineScan.__tablename__, ScanCache.__tablename__],
    }


@app.post("/analyze-medicine")
async def analyze_medicine(
    medicine_name: str | None = Form(None),
    image: UploadFile | None = File(None),
    mode: str = Form("general"),
    problem: str = Form(""),
    conditions: str = Form("[]"),
    current_meds_or_allergy: str = Form(""),
):
    typed_name = (medicine_name or "").strip()
    if not typed_name and not image:
        raise HTTPException(
            status_code=400,
            detail={"status": "empty_input", "message": "Medicine ka naam ya photo zaroori hai."},
        )

    if typed_name:
        is_bad, bad_msg = is_obvious_non_medicine_query(typed_name)
        if is_bad:
            raise HTTPException(
                status_code=400,
                detail={"status": "not_medicine", "message": bad_msg},
            )

    image_bytes = b""
    fallback_mime = "image/jpeg"
    if image:
        image_bytes = await image.read()
        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail={"status": "empty_image", "message": "Valid medicine image select karein."},
            )
        if len(image_bytes) > MAX_IMAGE_SIZE:
            raise HTTPException(
                status_code=400,
                detail={"status": "file_too_large", "message": "Photo 5 MB se badi hai."},
            )
        quality = check_image(image_bytes)
        if not quality["valid"]:
            raise HTTPException(
                status_code=400,
                detail={"status": quality["status"], "message": quality["message"]},
            )
        if image.content_type and image.content_type.startswith("image/"):
            fallback_mime = image.content_type

    scan_type = "image" if image_bytes else "text"
    is_safety = mode.strip().lower() == "safety" and bool(problem.strip())
    cond_list = parse_conditions(conditions)
    prefix, cache_key = make_cache_key(
        typed_name, image_bytes, is_safety, problem, cond_list, current_meds_or_allergy
    )

    # Step 1: Pehle DATABASE check karo (no API call agar mil jaye)
    if not is_safety and not image_bytes:
        # Purani + nayi pre-cached rows ke liye seedha medicine_scans check
        hit = get_general_from_medicine_scans(clean_text(typed_name))
        if hit:
            print(f"[MediScan] DB HIT (medicine_scans): {clean_text(typed_name)}")
            return hit

    cached_data = get_from_scan_cache(cache_key)
    if cached_data:
        print(f"[MediScan] DB HIT (scan_cache): {cache_key}")
        return cached_data

    # Step 2: DB me nahi mila -> NVIDIA AI Gatekeeper + Analysis call
    user_content = []
    if image_bytes:
        comp_bytes, comp_mime = resize_image(image_bytes, fallback_mime=fallback_mime)
        b64 = base64.b64encode(comp_bytes).decode("utf-8")
        user_content.append({"type": "image_url", "image_url": {"url": f"data:{comp_mime};base64,{b64}"}})
        user_content.append({
            "type": "text",
            "text": "Pehle check karo ki photo medicine (patta/tablet/bottle/syrup/cream/drops/box) hai ya nahi. Agar hai to poori jaankari JSON me do, warna is_medicine=false karo.",
        })
    if typed_name:
        user_content.append({
            "type": "text",
            "text": f"Pehle check karo ki yeh asli medicine ka naam hai ya nahi: '{typed_name}'. Agar hai to poori jaankari JSON me do, warna is_medicine=false karo.",
        })

    if is_safety:
        prompt = build_safety_prompt(problem.strip(), cond_list, current_meds_or_allergy)
        schema_cls, schema_name, temp, max_tokens = (
            SafetyMedicineGateOutput,
            "SafetyMedicineGateOutput",
            0.15,
            1050,
        )
    else:
        prompt = SYSTEM_PROMPT
        schema_cls, schema_name, temp, max_tokens = (
            GeneralMedicineGateOutput,
            "GeneralMedicineGateOutput",
            0.15,
            650,
        )

    schema_dict = schema_cls.model_json_schema()

    try:
        try:
            raw = call_nvidia_completion(prompt, user_content, schema_name, schema_dict, temp, max_tokens)
            print("[MediScan] Success via NVIDIA direct call")
        except Exception as vision_err:
            if not (image_bytes and is_transient_nvidia_error(vision_err)):
                raise

            print(f"[MediScan] Vision 503/temp error -> Local OCR fallback start: {vision_err}")
            ocr_text = extract_text_local_ocr(image_bytes)
            print(f"[MediScan] OCR extracted text: {ocr_text}")

            if ocr_text and is_payment_text(ocr_text):
                raise HTTPException(
                    status_code=400,
                    detail={"status": "qr_code", "message": "Yeh payment QR ya non-medicine card hai."},
                )

            fallback_inputs = []
            if typed_name:
                fallback_inputs.append(f"User typed name: {typed_name}")
            if ocr_text:
                fallback_inputs.append(f"OCR extracted text: {ocr_text}")

            if not fallback_inputs:
                raise HTTPException(
                    status_code=400,
                    detail={
                        "status": "ocr_empty",
                        "message": "AI image server busy hai aur photo se text saaf nahi padha gaya. Clear medicine photo lein ya naam search karein.",
                    },
                )

            fallback_prompt = (
                "Yeh text photo se local OCR dwara nikala gaya hai (0/O ya 1/I jaisi chhoti galti ho sakti hai). "
                "Pehle strict check karo ki yeh kisi medicine strip/bottle/cream/box ka text hai ya nahi. "
                "Agar kisi bill, ID card, QR, menu, kitab ya random cheez ka text hai to is_medicine=false karo:\n\n"
                + "\n".join(fallback_inputs)
            )
            raw = call_nvidia_completion(prompt, fallback_prompt, schema_name, schema_dict, temp, max_tokens)
            print("[MediScan] Success via Local OCR + NVIDIA Text Fallback")

        clean_json = extract_json(raw)
        parsed = json.loads(clean_json)

        # Step 3: Strict Medicine-Only check (reject hone par DB me kuch save nahi hoga)
        is_allowed, reject_msg, detected_type = check_ai_medicine_gate(parsed)
        if not is_allowed:
            print(f"[MediScan] REJECTED (not medicine): {reject_msg}")
            raise HTTPException(
                status_code=400,
                detail={"status": "not_medicine", "message": reject_msg},
            )

        payload_only = {k: v for k, v in parsed.items() if k not in GATE_FIELDS}

        if is_safety:
            med_llm = SafetyMedicineLLMOutput.model_validate(payload_only)
            result = SafetyMedicineResponse(
                medicine_name=med_llm.medicine_name,
                composition=med_llm.composition,
                uses=med_llm.uses,
                general_dosage=med_llm.general_dosage,
                side_effects=med_llm.side_effects,
                precautions=med_llm.precautions,
                voice_script=med_llm.voice_script,
                disclaimer=med_llm.disclaimer,
                safety_match=SafetyMatch(
                    color=med_llm.safety_color,
                    is_problem_match=med_llm.is_problem_match,
                    headline=med_llm.safety_headline,
                    reason=med_llm.safety_reason,
                    composition_warning=med_llm.composition_warning.strip(),
                ),
                final_warning=med_llm.final_warning.strip() or DEFAULT_WARNING,
            ).model_dump()

            save_to_scan_cache(cache_key, result["medicine_name"], result, detected_type)
            ai_name_part = safe_name_part(result["medicine_name"])
            if ai_name_part:
                name_key = f"{prefix}:name:{ai_name_part}"
                if name_key != cache_key:
                    save_to_scan_cache(name_key, result["medicine_name"], result, detected_type)

            print(f"[MediScan] SAFETY SAVED [{detected_type}]: {result['medicine_name']}")
            return result

        # General Mode: medicine_scans me 1 clean row + scan_cache me image/alias key
        med_info = MedicineInfo.model_validate(payload_only)
        result = save_general_to_medicine_scans(med_info, scan_type=scan_type)

        save_to_scan_cache(cache_key, result["medicine_name"], result, detected_type)
        ai_name_part = safe_name_part(result["medicine_name"])
        if ai_name_part:
            name_key = f"{prefix}:name:{ai_name_part}"
            if name_key != cache_key:
                save_to_scan_cache(name_key, result["medicine_name"], result, detected_type)

        print(f"[MediScan] GENERAL SAVED [{detected_type}]: {result['medicine_name']}")
        return result

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"NVIDIA NIM API error: {str(e)}")