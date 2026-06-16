# ============================================================
# S-Report — Final Optimized App
# Voice Transcription (Whisper + Gemini) + Text Classification
# ============================================================

import os
import re
import time
import struct
import shutil
import logging
import warnings
import asyncio
from concurrent.futures import ThreadPoolExecutor

import torch
import numpy as np
import librosa
import webrtcvad
import joblib
import transformers

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import uvicorn

from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import google.generativeai as genai


# ── suppress noisy logs ──────────────────────────────────────
warnings.filterwarnings('ignore')
transformers.logging.set_verbosity_error()
for _log in ["tornado.access", "tornado.application",
             "tornado.general", "google.generativeai"]:
    logging.getLogger(_log).setLevel(logging.CRITICAL)


# ============================================================
# 1. DEVICE SETUP
# ============================================================
device = 'cuda' if torch.cuda.is_available() else 'cpu'
dtype  = torch.float16 if torch.cuda.is_available() else torch.float32
print(f">>> Device: {device.upper()}")


# ============================================================
# 2. WHISPER — whisper-large-v3
# ============================================================
print(">>> جاري تحميل موديل Whisper...")
WHISPER_MODEL_ID = 'openai/whisper-large-v3'

whisper_model = AutoModelForSpeechSeq2Seq.from_pretrained(
    WHISPER_MODEL_ID,
    torch_dtype=dtype,
    low_cpu_mem_usage=True,
    use_safetensors=True,
    attn_implementation='sdpa',
).to(device)

if device == 'cuda':
    whisper_model = torch.compile(whisper_model)

whisper_processor = AutoProcessor.from_pretrained(WHISPER_MODEL_ID)
print(">>> Whisper جاهز ")


# ============================================================
# 3. GEMINI — Dialect Correction
# ============================================================
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "")
genai.configure(api_key=GOOGLE_API_KEY)

try:
    available_models = [
        m.name for m in genai.list_models()
        if 'generateContent' in m.supported_generation_methods
    ]
    priority_models = [
        'models/gemini-1.5-flash',
        'models/gemini-1.5-flash-latest',
        'models/gemini-1.0-pro',
        'models/gemini-pro',
    ]
    target_model = next(
        (m.replace('models/', '') for m in priority_models if m in available_models),
        available_models[0].replace('models/', '') if available_models else 'gemini-1.0-pro'
    )
    print(f">>> Gemini Model: {target_model} ")
    gemini_model = genai.GenerativeModel(target_model)

except Exception as e:
    print(f">>> تحذير Gemini: {e} — سيتم استخدام gemini-1.0-pro")
    gemini_model = genai.GenerativeModel('gemini-1.0-pro')


# ============================================================
# 4. CLASSIFICATION MODEL
# ============================================================
print(">>> جاري تحميل موديل التصنيف...")
clf_model = joblib.load("best_model.pkl")
embedder  = SentenceTransformer(
    'sentence-transformers/paraphrase-multilingual-mpnet-base-v2'
)
print(">>> موديل التصنيف جاهز ")

# ── Keywords & Priorities ────────────────────────────────────
Keywords = {
    'FIRE': ['حريق', 'نار', 'دخان', 'ماس كهربائي', 'اخلاء', 'لهب', 'انفجار', 'مولع', 'حريقة'],
    'MEDICAL_EMERGENCY': ['حكيم', 'مغمي عليه', 'ممدد', 'دكتور', 'طاح', 'مريض',
                          'اغماء', 'نزيف', 'تسمم', 'جلطة', 'فاقد للوعي', 'مصاب'],
    'TRAFFIC_ACCIDENT': ['موتسيكل', 'تعطل مروري', 'سيارة نقل', 'انقلاب', 'تصادم',
                         'حادث', 'ميكروباص', 'عجلة القيادة', 'اتوبيس',
                         'عربية خبطت', 'عربية كبوت', 'الترعة'],
    'WATER_DISASTER': ['المصرف طفح', 'المية دخلت البيوت', 'فيضان',
                       'تجمعات امطار', 'غرق', 'تسرب مياه', 'سيول'],
    'HARASSMENT': ['ازعاج', 'معاكسة', 'تتبع', 'تحرش', 'واد صايع',
                   'بيلاحق', 'حكي ماسخ', 'قليل الحيا', 'بيعاكس'],
    'INFRASTRUCTURE_DAMAGE': ['الرصيف انهار', 'الماسورة طقت', 'سقوط نخلة',
                               'سقوط عمود', 'حفرة عميقة', 'تصدع', 'انهيار', 'عمود نور'],
    'NORMAL': ['استفسر', 'كيف الحال', 'الدار', 'ضوضاء', 'شكوي', 'نظافة', 'فقدان',
               'سؤال', 'مواعيد', 'مطلوب', 'اوراق', 'ترخيص', 'استفسار', 'عايز اعرف',
               'بدون اصابات', 'بسيط', 'خفيف', 'محدود', 'مش خطير', 'تحت السيطرة',
               'حالة مستقرة', 'بدون ضرر كبير', 'تم اطفاء', 'عايز أعرف', 'إزاي',
               'فين', 'أوراق', 'لو سمحت', 'مطلوب', 'واشتريت', 'لا يوجد', 'بدون', 'مفيش'],
    'CRIME_SCENE': ['مجزرة', 'خناجة', 'آلي', 'ضرب نار', 'تلطيش', 'سلاح',
                    'اقتحام', 'مشاجرة', 'اعتداء', 'سرقة', 'بلطجة', 'حرامي', 'تكسير', 'خناقة'],
}

base_priority = {
    'FIRE': 85, 'MEDICAL_EMERGENCY': 80,
    'TRAFFIC_ACCIDENT': 75, 'WATER_DISASTER': 70,
    'HARASSMENT': 65, 'INFRASTRUCTURE_DAMAGE': 75,
    'NORMAL': 0,  'CRIME_SCENE': 75,
}

extra_priority = {
    'single_injured':    ['اغماء', 'نزيف', 'مصاب', 'بينزف', 'ممدد', 'مخبوط'],
    'multiple_injured':  ['كوم مصابين', 'اكثر من مصاب', 'مصابين'],
    'critical_keywords': ['إلحقونا', 'مزنوقين', 'ضرب نار', 'موت', 'وفاة',
                          'جثث', 'انفجار', 'بينزف', 'غرق', 'حريق ضخم'],
}

extra_priority_embeddings = {}
for key, words in extra_priority.items():
    cleaned = [re.sub(r'(.)\1{2,}', r'\1',
               re.sub(r'[^ا-ي٠-٩\w\s]', ' ',
               re.sub('[إأآا]', 'ا', w))).strip() for w in words]
    extra_priority_embeddings[key] = embedder.encode(cleaned, normalize_embeddings=True)

executor = ThreadPoolExecutor(max_workers=2)


# ============================================================
# 5. HELPER FUNCTIONS
# ============================================================

def clean_audio(audio: np.ndarray, sr: int = 16000) -> np.ndarray:
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val * 0.95
    return audio.astype(np.float32)


def detect_voice_segments(audio: np.ndarray, sr: int = 16000) -> np.ndarray:
    vad           = webrtcvad.Vad(3)
    audio_int16   = (audio * 32768).astype(np.int16)
    frame_samples = int(sr * 30 / 1000)
    voice_frames  = []

    for start in range(0, len(audio_int16) - frame_samples, frame_samples):
        frame       = audio_int16[start: start + frame_samples]
        frame_bytes = struct.pack(f'{len(frame)}h', *frame)
        try:
            is_voice = vad.is_speech(frame_bytes, sr)
        except Exception:
            is_voice = True
        if is_voice:
            voice_frames.append(audio[start: start + frame_samples])

    return np.concatenate(voice_frames).astype(np.float32) if voice_frames else audio


def fix_egyptian_dialect(raw_text: str) -> str:
    if not raw_text.strip():
        return raw_text

    prompt = f"""
أنت محرر نصوص متخصص في بلاغات الطوارئ المصرية.
مهمتك الوحيدة: تصحيح أخطاء التحويل الصوتي (Speech-to-Text) فقط.

═══════════════════════════════════════
 القاعدة الذهبية:
═══════════════════════════════════════
النص الناتج يجب أن يكون طبق الأصل لما قاله المتحدث،
لا طبق الأصل لما كتبه الموديل.

- لو المتحدث اتكلم عامية  → النتيجة عامية
- لو المتحدث اتكلم فصحى  → النتيجة فصحى
- لو المتحدث خلّط → خلّط زيه بالظبط

═══════════════════════════════════════
 أخطاء STT الشائعة اللي بتصلحها:
═══════════════════════════════════════
1. تفصيح العامية القسري (أخطر خطأ في STT):
   - "يغرق"     → "بيغرق"     لو السياق عامي
   - "الآن"     → "دلوقتي"    لو السياق عامي
   - "يوجد"     → "فيه"       لو السياق عامي
   - "ذهبت"     → "رحت"       لو السياق عامي

2. أخطاء صوتية (حروف متشابهة نطقاً):
   - ط ↔ ت  →  "طرعة"   الصح "ترعة"
   - ق ↔ أ  →  حسب اللهجة
   - ص ↔ س  →  حسب السياق
   - ذ ↔ ز  →  "ذراع" ↔ "زراع"
   - ث ↔ ت  →  "ثلاثة" ↔ "تلاتة" في العامية

3. كلمات ملتصقة:
   - "فلمستشفى"  → "في المستشفى"
   - "وصيارة"    → "وسيارة"

4. كلمات مبتورة بسبب الضوضاء:
   - أكملها من السياق فقط، لا تضف معلومات جديدة.

═══════════════════════════════════════
 ما لا تفعله إطلاقاً:
═══════════════════════════════════════
✗ لا تترجم العامية لفصحى أو العكس
✗ لا تضيف كلمات لم تُقَل
✗ لا تحذف أي كلمة
✗ لا تغير ترتيب الكلمات
✗ لا تضيف علامات ترقيم زيادة

═══════════════════════════════════════
النص المراد تصحيحه:
═══════════════════════════════════════
{raw_text}

أرجع النص المصحح فقط، بدون أي تعليق أو شرح أو أي اضافات من عندك.
"""
    try:
        response = gemini_model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(temperature=0.1),
        )
        return response.text.strip() if response and response.text else raw_text
    except Exception as e:
        print(f">>> Gemini غير متاح ({e}) — سيتم استخدام النص الخام")
        return raw_text


def clean_text(text: str) -> str:
    text = re.sub(r'(.)\1{2,}', r'\1', text)
    text = re.sub(r'[^ا-ي٠-٩\w\s]', ' ', text)
    text = re.sub('[إأآا]', 'ا', text)
    return text.strip()


def semantic_similarity(text_vec, category: str, confidence: float = 0.6):
    if category not in extra_priority_embeddings:
        return 0, False
    word_vec = extra_priority_embeddings[category]
    scores   = cosine_similarity(text_vec, word_vec)[0]
    max_s    = float(max(scores))
    return max_s, max_s > confidence


def predict_category(text: str) -> str:
    text = clean_text(text)

    emergency_words = ['انفجار', 'خناقة', 'سرقة', 'دم', 'موت', 'بينزف', 'نار', 'حريق']
    normal_words    = ['مفيش اصابات', 'بدون اصابات', 'بسيط', 'خفيف', 'محدود', 'مش خطير',
                       'تحت السيطرة', 'حالة مستقرة', 'بدون ضرر كبير', 'تم اطفاء',
                       'عايز أعرف', 'إزاي', 'فين', 'أوراق', 'لو سمحت', 'مطلوب',
                       'واشتريت', 'لا يوجد', 'بدون', 'مفيش', 'حادث بسيط']

    if not any(w in text for w in emergency_words):
        if any(w in text for w in normal_words):
            return 'NORMAL'

    text_em = embedder.encode([text], normalize_embeddings=True)
    prob    = clf_model.predict_proba(text_em)
    scores  = dict(zip(clf_model.classes_, prob[0]))

    for category, words in Keywords.items():
        if category == 'NORMAL':
            continue
        matches = sum(word in text for word in words)
        if matches > 0:
            scores[category] += matches * 0.15

    final_pred = max(scores, key=scores.get)
    return final_pred if scores[final_pred] >= 0.5 else 'NORMAL'


def calculate_priority(text: str, category: str, text_vec) -> int:
    text  = clean_text(text)
    score = base_priority.get(category, 0)
    if category == 'NORMAL':
        return 0

    def kw_match(words):
        return any(clean_text(w) in text for w in words)

    if kw_match(extra_priority['single_injured']):
        score += 10
    elif semantic_similarity(text_vec, 'single_injured')[1]:
        score += 5

    if kw_match(extra_priority['multiple_injured']):
        score += 20
    elif semantic_similarity(text_vec, 'multiple_injured')[1]:
        score += 10

    if kw_match(extra_priority['critical_keywords']):
        score += 40
    elif semantic_similarity(text_vec, 'critical_keywords')[1]:
        score += 20

    return min(score, 100)


def get_priority_level(score: int) -> str:
    if score >= 75:
        return 'High'
    elif score >= 45:
        return 'Medium'
    return 'Low'


def _classify_text(text: str) -> dict:
    """تصنيف النص مباشرة بدون Whisper أو Gemini"""
    clean    = clean_text(text)
    text_vec = embedder.encode([clean], normalize_embeddings=True)
    category = predict_category(text)
    score    = calculate_priority(text, category, text_vec)
    level    = get_priority_level(score)

    return {
        "text"     : clean,
        "category" : category,
        "priority" : level,
    }


def _run_pipeline(audio_path: str) -> dict:
    """الـ pipeline الكاملة صوت → نص → تصنيف"""
    audio, sr = librosa.load(audio_path, sr=16000, mono=True)
    duration  = len(audio) / sr
    filename  = os.path.basename(audio_path)

    if duration > 120:
        audio    = audio[:int(120 * sr)]
        duration = 120.0

    audio = clean_audio(audio, sr)
    audio = detect_voice_segments(audio, sr)

    chunk_samples = 30 * sr
    text_chunks   = []

    for i in range(0, len(audio), chunk_samples):
        chunk  = audio[i: i + chunk_samples]
        inputs = whisper_processor(chunk, sampling_rate=16000, return_tensors="pt")
        feats  = inputs.input_features.to(device).to(dtype)

        with torch.no_grad():
            ids = whisper_model.generate(
                feats,
                language="arabic",
                task="transcribe",
                num_beams=5,
                temperature=0.0,
                max_new_tokens=444,
                condition_on_prev_tokens=False,
                compression_ratio_threshold=2.4,
                no_speech_threshold=0.6,
                logprob_threshold=-1.0,
            )

        chunk_text = whisper_processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        if chunk_text:
            text_chunks.append(chunk_text)

    raw_text   = " ".join(text_chunks)
    final_text = fix_egyptian_dialect(raw_text)

    clean    = clean_text(final_text)
    text_vec = embedder.encode([clean], normalize_embeddings=True)
    category = predict_category(final_text)
    score    = calculate_priority(final_text, category, text_vec)
    level    = get_priority_level(score)

    return {
        "raw_text"   : raw_text,
        "final_text" : final_text,
        "category"   : category,
        "priority"   : level,
        "duration"   : round(duration, 2),
        "filename"   : filename,
    }


# ============================================================
# 6. FASTAPI APP
# ============================================================
app = FastAPI(title="S-Report API")

class TextInput(BaseModel):
    text: str


@app.post("/predict")
async def predict_voice(file: UploadFile = File(...)):
    """
    يستقبل ملف صوتي ويرجع:
    - raw_text   : النص الخام من Whisper
    - final_text : النص بعد تصحيح Gemini
    - category   : تصنيف البلاغ
    - priority   : مستوى الأولوية (High / Medium / Low)
    - duration   : مدة الصوت بالثواني
    - filename   : اسم الملف
    """
    temp_file = f"temp_{int(time.time() * 1000)}_{file.filename}"
    print(f"--- [VOICE] معالجة: {file.filename} ---")

    with open(temp_file, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        loop   = asyncio.get_event_loop()
        result = await loop.run_in_executor(executor, _run_pipeline, temp_file)
        print(f"--- [VOICE] تمت المعالجة: {result['category']} | {result['priority']} ---")
        return {"status": "success", "result": result}

    except Exception as e:
        import traceback
        print(f"!!! خطأ: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if os.path.exists(temp_file):
            os.remove(temp_file)


@app.post("/predict-text")
def predict_text(data: TextInput):
    """
    يستقبل نص مباشرة ويرجع:
    - text     : النص بعد التنظيف
    - category : تصنيف البلاغ
    - priority : مستوى الأولوية (High / Medium / Low)
    """
    if not data.text.strip():
        raise HTTPException(status_code=400, detail="النص فاضي")

    print(f"--- [TEXT] معالجة: {data.text[:50]}... ---")
    result = _classify_text(data.text)
    print(f"--- [TEXT] تمت المعالجة: {result['category']} | {result['priority']} ---")
    return {"status": "success", "result": result}


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=port,
        timeout_keep_alive=90,
        workers=1,
    )
