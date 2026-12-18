from pydantic import BaseModel, Field
from typing import Literal

class MedicineInfo(BaseModel):
    medicine_name: str = Field(description="Dawai ka sahi brand naam aur power (mg)")
    composition: str = Field(description="Isme kaun-kaun se salts hain")
    uses: list[str] = Field(description="1-2 simple sentences batate hue ki yeh dawai kis takleef ya bimari me li jaati hai")
    general_dosage: str = Field(description="Aasan bol-chaal me batayein kitni goli, kab aur din me kitni baar leni hai")
    side_effects: list[str] = Field(description="3-4 common side effects bilkul aasan shabdon me")
    precautions: list[str] = Field(description="3 zaroori savdhaniyan simple shabdon me")
    voice_script: str = Field(description="2 simple conversational sentences in Hindi Devanagari script with proper punctuation for clear audio")
    disclaimer: str = Field(description="Simple 1-line warning ki dawai lene se pehle doctor se zaroor salah lein")

#sefty mood check class
class SafetyMatch(BaseModel):
    color: Literal["green", "yellow", "red"]
    is_problem_match: bool
    headline: str
    reason: str
    composition_warning: str = ""


class SafetyMedicineLLMOutput(MedicineInfo):
    safety_color: Literal["green", "yellow", "red"] = Field(
        description="Sirf 'green', 'yellow', ya 'red' do"
    )
    is_problem_match: bool = Field(
        description="Kya yeh dawai user ki saved problem se match karti hai"
    )
    safety_headline: str = Field(
        description="Short 3-6 word Hinglish verdict jaise 'Match karti hai', 'Same salt warning', ya 'Problem se match nahi'"
    )
    safety_reason: str = Field(
        description="1-2 short Hinglish lines explaining match plus condition, allergy, aur duplicate salt check"
    )
    composition_warning: str = Field(
        description="Agar user ki chal rahi dawai se same salt overlap ho to salt ka naam likho, warna khaali string '' do"
    )
    final_warning: str = Field(
        description="Result ke sabse neeche dikhne wali clear Hinglish warning"
    )


class SafetyMedicineResponse(MedicineInfo):
    safety_match: SafetyMatch
    final_warning: str



class MedicineResponse(MedicineInfo):
    scan_id: int
    language: str
    scan_type: str
    from_cache: bool = False


class FeedbackRequest(BaseModel):
    scan_id: int
    rating: int = Field(ge=1, le=5)