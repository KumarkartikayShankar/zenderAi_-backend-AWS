# app.py
import os
import asyncio
import tempfile
from uuid import uuid4
from typing import List, Optional

import uvicorn
import easyocr
import requests
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from mangum import Mangum

# --- INITIALIZATION ---
print("Initializing EasyOCR Reader...")
reader = easyocr.Reader(['en'])   # models should be pre-baked in the image
print("EasyOCR Reader initialized.")

app = FastAPI(title="AI Student Tutor API")
handler = Mangum(app)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- CORE LOGIC ---

async def extract_text_from_image_async(image_path: str) -> str:
    loop = asyncio.get_running_loop()
    try:
        result = await loop.run_in_executor(None, reader.readtext, image_path)
        extracted_text = " ".join([detection[1] for detection in result])
        print(f"Extracted from {os.path.basename(image_path)}: '{extracted_text[:70]}...'")
        return extracted_text
    except Exception as e:
        print(f"Error during OCR for {image_path}: {e}")
        return ""

def get_ai_tutor_response(user_prompt: str, context_text: str) -> str:
    print("Getting AI Tutor response...")
    api_url = "https://openrouter.ai/api/v1/chat/completions"

    # 🔐 Rotate your key in OpenRouter and paste the NEW one here
    OPENROUTER_API_KEY = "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"

    if not OPENROUTER_API_KEY:
        return "Server configuration error: OPENROUTER_API_KEY is not set."

    # ✅ Add site headers (harmless for server keys, required for many project keys)
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://neuronex.app",  # use your app/site or repo URL
        "X-Title": "NeuroNex"
    }

    system_prompt = (
        "You are an expert AI Tutor for students. Your goal is to provide clear, "
        "encouraging, and educational explanations. When presented with a user's "
        "question and context from their documents, explain the concepts in a "
        "structured way. Break down complex topics into simple, understandable parts. "
        "Be patient and supportive in your tone."
    )

    full_prompt = f"User's question: '{user_prompt}'"
    if context_text:
        full_prompt += (
            "\n\nHere is some relevant context extracted from the user's uploaded documents:"
            f"\n---CONTEXT---\n{context_text}\n---END CONTEXT---"
        )

    payload = {
        # If 403 persists, temporarily try a broadly-allowed model:
        # "model": "openrouter/auto",
        "model": "openai/gpt-4o",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": full_prompt}
        ],
        "max_tokens": 1024
    }

    try:
        resp = requests.post(api_url, headers=headers, json=payload, timeout=120)
    except requests.exceptions.RequestException as err:
        print(f"Network error calling OpenRouter: {err}")
        return f"Sorry, there was a network error contacting the AI service: {err}"

    # 👇 Don't raise-for-status; surface the real reason so you can fix it
    if resp.status_code == 200:
        try:
            return resp.json()["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"Parse error: {e}; body={resp.text[:400]}")
            return "Sorry, I received an invalid response from the AI service."
    else:
        print(f"OpenRouter error {resp.status_code}: {resp.text[:800]}")
        return f"OpenRouter error {resp.status_code}: {resp.text}"

# --- API ENDPOINT ---

@app.post("/student-assistant")
async def student_assistant(
    prompt: str = Form(...),
    files: Optional[List[UploadFile]] = File(None)
):
    temp_files = []
    try:
        if files:
            if len(files) > 4:
                raise HTTPException(status_code=400, detail="You can upload a maximum of 4 files.")
            for file in files:
                # Save to Lambda's writable /tmp with a random prefix to avoid clashes
                tmp_name = f"temp_{uuid4().hex}_{file.filename}"
                file_path = os.path.join(tempfile.gettempdir(), tmp_name)
                with open(file_path, "wb") as buffer:
                    buffer.write(await file.read())
                temp_files.append(file_path)
                print(f"Saved temporary file: {file_path}")

        extracted_texts = []
        if temp_files:
            print("Starting text extraction from all files...")
            tasks = [extract_text_from_image_async(path) for path in temp_files]
            extracted_texts = await asyncio.gather(*tasks)

        context_from_files = "\n\n".join(filter(None, extracted_texts))

        #ai_response = get_ai_tutor_response(prompt, context_from_files)
        return {"response": "THis is the response"}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {e}")
    finally:
        if temp_files:
            print("Cleaning up temporary files...")
            for path in temp_files:
                try:
                    if os.path.exists(path):
                        os.remove(path)
                except Exception as cleanup_err:
                    print(f"Cleanup warning for {path}: {cleanup_err}")
            print("Cleanup complete.")

# --- RUN THE APP (local only) ---
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
