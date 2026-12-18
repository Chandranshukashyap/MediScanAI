import base64
import json
import os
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

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=api_key,
)

MAX_IMAGE_SIZE = 5 * 1024 * 1024  # 5 MB
DEFAULT_WARNING = (
    "Yeh jaankari sirf samajhne ke liye hai. "
    "Koi bhi dawai lene se pehle apne doctor se zaroor salah lein."
)


# 2. Image quality check (OpenCV blur & size validation)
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


# 4. General Mode prompt (existing rules untouched)
SYSTEM_PROMPT = (
    "Tum ek helpful medical assistant ho jo gaon aur shehar ke aam logon ko "
    "dawai ki jaankari bilkul aasan bol-chaal wali Hinglish me samjhata hai.\n\n"
    "Strict Language Rules:\n"
    "- Kathin Urdu ya shuddh Hindi shabd BILKUL use mat karo (jaise 'mashwara', 'gurde', "
    "'jigar', 'garbhvati', 'stanpan', 'upyog', 'sunn hataaye').\n"
    "- Unki jagah rozmarra ke aasan shabd likho: 'doctor ki salah', 'kidney', 'liver', "
    "'pregnant mahila', 'doodh pilane wali maa', 'khane ke baad', 'goli'.\n\n"
    "Field Rules:\n"
    "1. uses: 1-2 aasan lines me batao ki yeh dawai kis bimari ya takleef me li jaati hai "
    "(jaise: 'Yeh dawai bukhar, sir dard aur badan dard kam karne ke liye li jaati hai').\n"
    "2. general_dosage: Bilkul aasan bhasha me batao ki kitni goli, din me kitni baar, "
    "aur kab leni hai (jaise: 'Bade logon ke liye aam taur par 1 goli subah-shaam khane ke baad. "
    "1 din me 3 goli se zyada na lein'). Agar high-risk dawai hai toh likho: "
    "'Iski dose sirf doctor ki salah se hi lein.'\n"
    "3. side_effects: 3-4 aam side effects aasan shabdon me likho (jaise: 'Pet me jalan', 'Chakkar aana', 'Neend aana').\n"
    "4. precautions: 3 zaroori savdhaniyan aasan shabdon me likho (jaise: 'Sharab ke saath na lein', 'Pregnant mahila doctor se puchein').\n"
    "5. voice_script: Sirf is field ko aasan bol-chaal wali Hindi (Devanagari script) me "
    "2 chhoti lines me likho aur sentences ke beech '।' ya ',' lagao taaki voice clear aur "
    "natural pause ke saath bole (jaise: 'सेरिडॉन सिर दर्द और बुखार के लिए ली जाती है। एक गोली खाने के बाद लें, लेकिन डॉक्टर की सलाह ज़रूर लें।').\n"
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
        "- safety_color 'red' ya 'yellow' hone par BHI medicine ke poore uses, general_dosage, side_effects, aur precautions zaroor bharo.\n"
        "- composition_warning: Agar user ki chal rahi dawai aur is dawai ka koi salt same hai toh us salt ka naam likho, warna khaali string '' rakho.\n"
        "- final_warning: Sabse neeche dikhane ke liye 1-2 line ki clear Hinglish warning likho.\n"
        "- voice_script (Devanagari): Is order me 3 chhoti lines likho — pehle green/yellow/red match status aur reason, phir short use/side effect, phir doctor warning."
    )


# 6. Main API endpoint (General Mode + Safety Mode dono handle karta hai)
@app.post("/analyze-medicine")
async def analyze_medicine(
    medicine_name: str | None = Form(None),
    image: UploadFile | None = File(None),
    mode: str = Form("general"),
    problem: str = Form(""),
    conditions: str = Form("[]"),
    current_meds_or_allergy: str = Form(""),
):
    if (not medicine_name or not medicine_name.strip()) and not image:
        raise HTTPException(
            status_code=400,
            detail="Medicine name ya image required hai.",
        )

    user_content = []

    # Step A: Agar photo aayi hai to size aur blur check karein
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

        base64_image = base64.b64encode(image_bytes).decode("utf-8")
        mime_type = (
            image.content_type
            if image.content_type and image.content_type.startswith("image/")
            else "image/jpeg"
        )

        user_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{mime_type};base64,{base64_image}"},
        })
        user_content.append({
            "type": "text",
            "text": "Is medicine ki photo ko analyze karke poori jaankari JSON me do.",
        })

    # Step B: Agar dawai ka naam type kiya gaya hai
    if medicine_name and medicine_name.strip():
        user_content.append({
            "type": "text",
            "text": f"Is medicine ki poori jaankari JSON me do: {medicine_name.strip()}",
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
    else:
        active_prompt = SYSTEM_PROMPT
        schema_cls = MedicineInfo
        schema_name = "MedicineInfo"
        max_tokens = 600

    # Step D: NVIDIA NIM API call & structured JSON response
    try:
        response = client.chat.completions.create(
            model="nvidia/nemotron-3.5-super-vl-120b-a12b",
            messages=[
                {"role": "system", "content": active_prompt},
                {"role": "user", "content": user_content},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "schema": schema_cls.model_json_schema(),
                },
            },
            temperature=0.15 if is_safety else 0.2,
            max_tokens=max_tokens,
            extra_body={"reasoning_effort": "none"},
        )

        raw_content = response.choices[0].message.content or ""
        clean_json = extract_json_object(raw_content)

        if is_safety:
            med_llm = SafetyMedicineLLMOutput.model_validate_json(clean_json)
            print("Safety Mode:", med_llm.medicine_name, "| Color:", med_llm.safety_color)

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

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"NVIDIA NIM API error: {str(e)}",
        )