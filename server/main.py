import base64
import json
import os
import re
import time
import cv2
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI
from schemas import (
    MedicineInfo,
    SafetyMatch,
    SafetyMedicineLLMOutput,
    SafetyMedicineResponse,
)

# 1. Environment variables & FastAPI app setup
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
    raise RuntimeError("NVIDIA_API_KEY .env file me missing hai.")

NVIDIA_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=api_key,
    timeout=25.0,
)

MAX_IMAGE_SIZE = 5 * 1024 * 1024  # 5 MB
DEFAULT_WARNING = (
    "Yeh jaankari sirf samajhne ke liye hai. "
    "Koi bhi dawai lene se pehle apne doctor se zaroor salah lein."
)

# Word-boundary regex taaki "Lupin" jaise pharma naam kabhi "upi" se block na hon
PAYMENT_TOKEN_PATTERN = re.compile(
    r"\b(upi|bhim|gpay|paytm|phonepe|qrcode)\b", re.IGNORECASE
)
UPI_HANDLE_PATTERN = re.compile(
    r"(upi://|@(paytm|ybl|oksbi|okaxis|okhdfcbank|ibl|axl|apl|upi|waicici|wahdfcbank)\b)",
    re.IGNORECASE,
)
NON_MEDICINE_PHRASES = (
    "google pay",
    "qr code",
    "scan and pay",
    "scan & pay",
    "accepted here",
    "payment accepted",
    "accepts payment",
    "merchant id",
)

# Lazy-loaded RapidOCR engine (sirf 503 aane par RAM me load hoga)
_ocr_engine = None


# 2. Validation, QR Check, Image Compression & OCR Helpers
def is_non_medicine_text(text: str) -> bool:
    """Paytm / UPI / PhonePe / QR card text pehchanta hai."""
    if not text:
        return False
    low = text.lower()
    if UPI_HANDLE_PATTERN.search(low) or PAYMENT_TOKEN_PATTERN.search(low):
        return True
    return any(phrase in low for phrase in NON_MEDICINE_PHRASES)


def detect_qr_code(gray_image: np.ndarray) -> tuple[bool, str]:
    """
    Payment QR code ya bade QR card ko reject karta hai.
    Medicine box ke corner wale chhote manufacturer QR ko allow karta hai.
    """
    try:
        sh, sw = gray_image.shape[:2]
        scale = min(1000 / max(sh, sw), 1.0)
        scan_img = (
            cv2.resize(
                gray_image,
                (int(sw * scale), int(sh * scale)),
                interpolation=cv2.INTER_AREA,
            )
            if scale < 1.0
            else gray_image
        )
        nh, nw = scan_img.shape[:2]
        img_area = max(nh * nw, 1)

        detector = cv2.QRCodeDetector()
        candidates = [scan_img]

        # Colored/logo QR (jaise Paytm banner) ke liye Otsu binary backup check
        _, thresh = cv2.threshold(
            scan_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        candidates.append(thresh)

        for candidate in candidates:
            decoded, points, _ = detector.detectAndDecode(candidate)

            if decoded and is_non_medicine_text(decoded):
                return (
                    True,
                    "Yeh ek payment QR code hai, dawai ka photo nahi. Kripya medicine strip ya box scan karein.",
                )

            if points is not None and len(points) > 0:
                pts = points.reshape(-1, 2).astype(np.float32)
                _, _, bw, bh = cv2.boundingRect(pts)
                if bw > 0 and bh > 0:
                    area_ratio = (bw * bh) / img_area
                    aspect_ratio = bw / bh
                    if area_ratio >= 0.08 and 0.60 <= aspect_ratio <= 1.60:
                        return (
                            True,
                            "Yeh ek QR code hai, dawai ka photo nahi. Kripya medicine strip ya box scan karein.",
                        )
    except Exception as e:
        print(f"[MediScan] QR check skipped: {e}")

    return False, ""


def check_image_quality(image_bytes: bytes) -> dict:
    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_GRAYSCALE)

    if image is None:
        return {
            "valid": False,
            "status": "invalid",
            "message": "Image open nahi ho rahi.",
        }

    height, width = image.shape
    if width < 300 or height < 300:
        return {
            "valid": False,
            "status": "low_resolution",
            "message": "Image resolution bahut low hai.",
        }

    # Blur check se pehle QR check taaki halka blurry Paytm QR bhi turant pakda jaye
    is_qr, qr_message = detect_qr_code(image)
    if is_qr:
        return {
            "valid": False,
            "status": "qr_code",
            "message": qr_message,
        }

    blur_score = cv2.Laplacian(image, cv2.CV_64F).var()
    if blur_score < 50:
        return {
            "valid": False,
            "status": "blurry",
            "message": "Image blurry hai. Please clear photo upload karein.",
        }

    return {
        "valid": True,
        "status": "good",
        "blur_score": round(float(blur_score), 2),
    }


def resize_image_for_vlm(
    image_bytes: bytes,
    fallback_mime: str = "image/jpeg",
    max_side: int = 1024,
    quality: int = 80,
) -> tuple[bytes, str]:
    """Phone ki badi photo ko Vision API ke liye compress karta hai (fast upload)."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return image_bytes, fallback_mime

    h, w = img.shape[:2]
    scale = min(max_side / max(h, w), 1.0)
    if scale < 1.0:
        img = cv2.resize(
            img,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA,
        )

    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if ok:
        return buf.tobytes(), "image/jpeg"
    return image_bytes, fallback_mime


def get_ocr_engine():
    """Render (Linux) par lazy-load karta hai; Mac par skip ho jata hai."""
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR

        _ocr_engine = RapidOCR()
    return _ocr_engine


def extract_text_local_ocr(image_bytes: bytes) -> str:
    """NVIDIA Vision 503 aane par original photo se local OCR text nikalta hai."""
    try:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return ""

        h, w = img.shape[:2]
        scale = min(1280 / max(h, w), 1.0)
        if scale < 1.0:
            img = cv2.resize(
                img,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_AREA,
            )

        engine = get_ocr_engine()
        result, _ = engine(img)
        if not result:
            return ""

        lines = []
        for item in result:
            if len(item) >= 3:
                text = str(item[1]).strip()
                score = float(item[2])
                if text and score >= 0.45:
                    lines.append(text)

        return " ".join(lines).strip()
    except ImportError:
        print("[MediScan] rapidocr-onnxruntime installed nahi hai (Linux/Render only).")
        return ""
    except Exception as e:
        print(f"[MediScan] Local OCR error: {e}")
        return ""


def is_transient_nvidia_error(err: Exception) -> bool:
    """503 / content safety screening / temporary outage pehchanta hai."""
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
    """Demo-friendly max 2 quick retries (1s, 2s delay)."""
    last_error = None
    for attempt in range(max_retries + 1):
        try:
            return request_fn()
        except Exception as e:
            last_error = e
            if (not is_transient_nvidia_error(e)) or attempt == max_retries:
                raise
            wait_sec = base_delay * (2 ** attempt)
            print(
                f"[NVIDIA retry {attempt + 1}/{max_retries}] 503/temp error mila, {wait_sec}s wait..."
            )
            time.sleep(wait_sec)
    raise last_error


def call_nvidia_completion(
    messages: list[dict],
    schema_name: str,
    schema_dict: dict,
    temperature: float,
    max_tokens: int,
) -> str:
    """Vision aur text-only dono calls ke liye single reusable NVIDIA helper."""

    def _do_request():
        return client.chat.completions.create(
            model=NVIDIA_MODEL,
            messages=messages,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "schema": schema_dict,
                },
            },
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body={"reasoning_effort": "none"},
        )

    response = call_nvidia_with_retry(_do_request, max_retries=2, base_delay=1.0)
    return response.choices[0].message.content or ""


# 3. Helper functions for Safety Mode & JSON parsing
def parse_conditions_form(raw: str) -> list[str]:
    """Frontend se aayi JSON list string ko Python list me badalta hai."""
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()]
    except (json.JSONDecodeError, TypeError):
        pass
    return []


def extract_json_object(raw_content: str) -> str:
    """AI response ke extra text ya ```json fences hata kar sirf JSON nikalta hai."""
    cleaned = (
        raw_content.strip()
        .removeprefix("```json")
        .removeprefix("```")
        .removesuffix("```")
        .strip()
    )
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def is_rejected_by_ai(clean_json: str) -> bool:
    """Model ke NOT_A_MEDICINE signal ya payment name ko DB/response se pehle pakadta hai."""
    try:
        data = json.loads(clean_json)
    except json.JSONDecodeError:
        return False

    if not isinstance(data, dict):
        return False

    name = str(data.get("medicine_name", "")).strip()
    comp = str(data.get("composition", "")).strip()

    if not name or name.upper() == "NOT_A_MEDICINE" or "not_a_medicine" in name.lower():
        return True
    if is_non_medicine_text(name) or is_non_medicine_text(comp):
        return True
    return False


# 4. General Mode prompt (hardcoded fever examples hata kar strict validation add ki gayi hai)
SYSTEM_PROMPT = (
    "Tum ek helpful medical assistant ho jo gaon aur shehar ke aam logon ko "
    "dawai ki jaankari bilkul aasan bol-chaal wali Hinglish me samjhata hai.\n\n"
    "CRITICAL RULE 0 (CHECK FIRST — NON-MEDICINE GUARD):\n"
    "- Sabse pehle check karo ki photo ya text sach me kisi real dawai (tablet, capsule, syrup, "
    "injection, ointment, drops, strip ya medicine box) ka hai ya nahi.\n"
    "- Agar yeh QR code, UPI/Paytm/PhonePe/GPay scanner, payment receipt, selfie, insaan, "
    "jaanwar, khaana, electronics, currency note, blank page, ya koi bhi non-medicine cheez hai:\n"
    "  * medicine_name me exact 'NOT_A_MEDICINE' likho.\n"
    "  * composition, uses, general_dosage, side_effects, precautions, aur voice_script me sirf khaali string '' rakho.\n"
    f"  * disclaimer me '{DEFAULT_WARNING}' rakho.\n"
    "  * Non-medicine input ke liye kabhi bhi bukhar, dard ya kisi dawai ki fake jaankari mat bharo.\n\n"
    "Strict Language Rules:\n"
    "- Kathin Urdu ya shuddh Hindi shabd BILKUL use mat karo (jaise 'mashwara', 'gurde', "
    "'jigar', 'garbhvati', 'stanpan', 'upyog', 'sunn hataaye').\n"
    "- Unki jagah rozmarra ke aasan shabd likho: 'doctor ki salah', 'kidney', 'liver', "
    "'pregnant mahila', 'doodh pilane wali maa', 'khane ke baad', 'goli'.\n\n"
    "Field Rules (sirf asli dawai ke liye):\n"
    "1. uses: 1-2 aasan lines me sirf isi dawai ka asli kaam batao (kis bimari ya takleef me li jaati hai).\n"
    "2. general_dosage: Bilkul aasan bhasha me batao ki kitni goli, din me kitni baar, "
    "aur kab leni hai. Agar high-risk ya prescription-only dawai hai toh likho: "
    "'Iski dose sirf doctor ki salah se hi lein.'\n"
    "3. side_effects: Is dawai ke 3-4 aam side effects aasan shabdon me likho.\n"
    "4. precautions: Is dawai ki 3 zaroori savdhaniyan aasan shabdon me likho.\n"
    "5. voice_script: Sirf is field ko aasan bol-chaal wali Hindi (Devanagari script) me "
    "2 chhoti lines me likho — pehli line me is dawai ka asli naam aur kaam, doosri line me dose/doctor salah. "
    "Sentences ke beech '।' ya ',' lagao taaki voice clear aur natural pause ke saath bole.\n"
    f"6. disclaimer: Bilkul yahi line likho — '{DEFAULT_WARNING}'"
)


# 5. Safety Mode prompt (user ke saved problem se medicine match karta hai)
def build_safety_system_prompt(
    problem: str,
    conditions: list[str],
    current_meds_or_allergy: str,
) -> str:
    cond_text = ", ".join(conditions) if conditions else "None"
    meds_text = current_meds_or_allergy.strip() or "None"

    return (
        SYSTEM_PROMPT
        + "\n\nSAFETY MODE CHECK (USER SAVED PROFILE):\n"
        f"- Problem / Symptom: {problem}\n"
        f"- Purani Bimari / Conditions: {cond_text}\n"
        f"- Allergy ya abhi chal rahi dawai: {meds_text}\n\n"
        "Non-medicine Reminder:\n"
        "- Agar Rule 0 trigger ho (medicine_name = 'NOT_A_MEDICINE'), toh safety_color = 'red', "
        "is_problem_match = false rakho, aur baaki extra safety text fields '' chhod do.\n\n"
        "3-Color Match Rules:\n"
        "1. safety_color = 'green': Medicine user ke problem ke liye aam taur par use hoti hai "
        "AUR saved conditions, allergy, ya chal rahi dawai se koi bada conflict nahi hai. "
        "('pakka kha lo' mat likho; 'match karti hai / aam taur par use hoti hai' likho.)\n"
        "2. safety_color = 'yellow': Inme se koi bhi ho:\n"
        "   - Partial match (sirf thoda problem cover kare)\n"
        "   - Same salt / composition overlap user ki chal rahi dawai ke saath (double-dose risk)\n"
        "   - Saved condition (jaise High BP, Diabetes, Kidney/Liver, Pregnancy, Acidity, Asthma) ki wajah se caution zaroori ho\n"
        "3. safety_color = 'red': Inme se koi bhi ho:\n"
        "   - Medicine user ke problem se match hi nahi karti\n"
        "   - Direct allergy match ya serious condition clash ho\n\n"
        "Extra Safety Field Rules:\n"
        "- safety_color 'red' ya 'yellow' hone par BHI asli medicine ke poore uses, general_dosage, side_effects, aur precautions zaroor bharo.\n"
        "- composition_warning: Agar user ki chal rahi dawai aur is dawai ka koi salt same hai toh us salt ka naam likho, warna khaali string '' rakho.\n"
        "- final_warning: Sabse neeche dikhane ke liye 1-2 line ki clear Hinglish warning likho.\n"
        "- voice_script (Devanagari): Is order me 3 chhoti lines likho — pehle green/yellow/red match status aur reason, phir short use/side effect, phir doctor warning."
    )


# 6. Main API endpoint (General Mode + Safety Mode + QR Guard + OCR Fallback)
@app.post("/analyze-medicine")
async def analyze_medicine(
    medicine_name: str | None = Form(None),
    image: UploadFile | None = File(None),
    mode: str = Form("general"),
    problem: str = Form(""),
    conditions: str = Form("[]"),
    current_meds_or_allergy: str = Form(""),
):
    typed_name = medicine_name.strip() if medicine_name else ""

    if not typed_name and not image:
        raise HTTPException(
            status_code=400,
            detail="Medicine name ya image required hai.",
        )

    # Text search par bhi payment/QR keyword guard
    if typed_name and is_non_medicine_text(typed_name):
        raise HTTPException(
            status_code=400,
            detail={
                "status": "not_medicine",
                "message": "Yeh kisi dawai ka naam nahi hai. Kripya sahi medicine ka naam daalein.",
            },
        )

    user_content = []
    image_bytes = b""

    # Step A: Agar photo aayi hai to size, smart QR aur blur check + compression
    if image:
        image_bytes = await image.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail={
                    "status": "empty_image",
                    "message": "Please select a valid medicine image.",
                },
            )

        if len(image_bytes) > MAX_IMAGE_SIZE:
            raise HTTPException(
                status_code=400,
                detail={
                    "status": "file_too_large",
                    "message": "Photo 5 MB se badi hai. Chhoti ya crop ki hui photo upload karein.",
                },
            )

        quality_result = check_image_quality(image_bytes)
        if not quality_result["valid"]:
            raise HTTPException(
                status_code=400,
                detail={
                    "status": quality_result["status"],
                    "message": quality_result["message"],
                },
            )

        fallback_mime = (
            image.content_type
            if image.content_type and image.content_type.startswith("image/")
            else "image/jpeg"
        )
        compressed_bytes, compressed_mime = resize_image_for_vlm(
            image_bytes, fallback_mime=fallback_mime, max_side=1024, quality=80
        )
        base64_image = base64.b64encode(compressed_bytes).decode("utf-8")

        user_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{compressed_mime};base64,{base64_image}"},
        })
        user_content.append({
            "type": "text",
            "text": "Is photo ko pehle check karo ki yeh asli dawai hai ya nahi. Agar dawai hai toh analyze karke poori jaankari JSON me do, warna Rule 0 ke hisaab se medicine_name me 'NOT_A_MEDICINE' likho.",
        })

    # Step B: Agar dawai ka naam type kiya gaya hai
    if typed_name:
        user_content.append({
            "type": "text",
            "text": f"Is medicine ki poori jaankari JSON me do: {typed_name}",
        })

    # Step C: Choose General Mode vs Safety Mode
    is_safety = mode.strip().lower() == "safety" and bool(problem.strip())

    if is_safety:
        active_prompt = build_safety_system_prompt(
            problem=problem.strip(),
            conditions=parse_conditions_form(conditions),
            current_meds_or_allergy=current_meds_or_allergy,
        )
        schema_cls = SafetyMedicineLLMOutput
        schema_name = "SafetyMedicineLLMOutput"
        max_tokens = 1000
        temperature = 0.15
    else:
        active_prompt = SYSTEM_PROMPT
        schema_cls = MedicineInfo
        schema_name = "MedicineInfo"
        max_tokens = 600
        temperature = 0.2

    schema_dict = schema_cls.model_json_schema()

    # Step D: NVIDIA Vision (max 2 quick retries) -> 503 par Local RapidOCR + NVIDIA Text Fallback
    try:
        try:
            raw_content = call_nvidia_completion(
                messages=[
                    {"role": "system", "content": active_prompt},
                    {"role": "user", "content": user_content},
                ],
                schema_name=schema_name,
                schema_dict=schema_dict,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            print("[MediScan] Success via NVIDIA direct call")

        except Exception as vision_err:
            # Sirf image upload + 503/temp error par Local OCR fallback chalega
            if not (image_bytes and is_transient_nvidia_error(vision_err)):
                raise

            print(
                f"[MediScan] Vision 503/temp error mila -> Local OCR fallback start: {vision_err}"
            )
            ocr_text = extract_text_local_ocr(image_bytes)
            print(f"[MediScan] OCR extracted text: {ocr_text}")

            if ocr_text and is_non_medicine_text(ocr_text):
                raise HTTPException(
                    status_code=400,
                    detail={
                        "status": "qr_code",
                        "message": "Yeh kisi payment QR ya non-medicine card ka photo hai. Kripya medicine strip ya box scan karein.",
                    },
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
                        "message": "AI image server abhi busy hai aur photo se text bhi saaf nahi padha gaya. Kripya clear photo lein ya naam search karein.",
                    },
                )

            # Optional future hook: agar DB cache joda ho to yahin ocr_text par cache lookup kar sakte ho

            fallback_prompt = (
                "Yeh text ek photo se local OCR dwara nikala gaya hai "
                "(isme chhoti OCR spelling galti jaise 0/O ya 1/I ho sakti hai). "
                "Pehle verify karo ki yeh sach me koi dawai hai ya nahi. "
                "Agar dawai hai toh sahi naam pehchaankar poori jaankari JSON me do, "
                "warna Rule 0 ke hisaab se medicine_name me exact 'NOT_A_MEDICINE' likho:\n\n"
                + "\n".join(fallback_inputs)
            )

            raw_content = call_nvidia_completion(
                messages=[
                    {"role": "system", "content": active_prompt},
                    {"role": "user", "content": fallback_prompt},
                ],
                schema_name=schema_name,
                schema_dict=schema_dict,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            print("[MediScan] Success via Local OCR + NVIDIA Text Fallback")

        clean_json = extract_json_object(raw_content)

        # Pydantic validation se pehle hi NOT_A_MEDICINE / QR guard check
        if is_rejected_by_ai(clean_json):
            raise HTTPException(
                status_code=400,
                detail={
                    "status": "not_medicine",
                    "message": "Yeh photo kisi dawai ki nahi lag rahi. Kripya medicine strip ya box ka saaf photo scan karein.",
                },
            )

        if is_safety:
            med_llm = SafetyMedicineLLMOutput.model_validate_json(clean_json)
            print(
                "Safety Mode:",
                med_llm.medicine_name,
                "| Color:",
                med_llm.safety_color,
            )

            return SafetyMedicineResponse(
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
            )

        med_data = MedicineInfo.model_validate_json(clean_json)
        print("General Mode:", med_data.medicine_name, "| Salts:", med_data.composition)
        return med_data

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"NVIDIA NIM API error: {str(e)}",
        )