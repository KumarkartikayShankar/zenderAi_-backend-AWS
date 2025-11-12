import os
import asyncio
from typing import List, Optional

import uvicorn
import easyocr
import requests
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# --- INITIALIZATION ---

# Initialize the EasyOCR reader for English
# This will download the model the first time it's run
print("Initializing EasyOCR Reader...")
reader = easyocr.Reader(['en'])
print("EasyOCR Reader initialized.")

# Initialize the FastAPI application
app = FastAPI(title="GG AI powered by KnowledgeSun")

# Add CORS middleware to allow requests from any origin (convenient for development)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- CORE LOGIC ---

async def extract_text_from_image_async(image_path: str) -> str:
    """
    Asynchronously extracts text from a single image file using EasyOCR.
    Runs the synchronous EasyOCR library in a separate thread to avoid blocking.
    """
    loop = asyncio.get_running_loop()
    try:
        # reader.readtext is a blocking I/O-bound operation
        result = await loop.run_in_executor(None, reader.readtext, image_path)
        extracted_text = " ".join([detection[1] for detection in result])
        print(f"Extracted from {os.path.basename(image_path)}: '{extracted_text[:70]}...'")
        return extracted_text
    except Exception as e:
        print(f"Error during OCR for {image_path}: {e}")
        return "" # Return empty string on failure

def get_ai_tutor_response(user_prompt: str, context_text: str) -> str:
    """
    Calls the OpenRouter API with a structured prompt to get an educational response.
    """
    print("Getting AI Tutor response...")
    api_url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        # IMPORTANT: Replace with your actual OpenRouter API key
        "Authorization": "Bearer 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",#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
        "Content-Type": "application/json"
    }

    # Construct a detailed prompt for the AI model
    system_prompt = (
        "Your name is 'GG AI powered by KnowledgeSun', an expert AI Tutor for students. Your goal is to provide clear, "
        "encouraging, and educational explanations. When presented with a user's "
        "question and context from their documents, explain the concepts in a "
        "structured way. Break down complex topics into simple, understandable parts. "
        "Be patient and supportive in your tone."
    )

    full_prompt = f"User's question: '{user_prompt}'"
    if context_text:
        full_prompt += f"\n\nHere is some relevant context extracted from the user's uploaded documents:\n---CONTEXT---\n{context_text}\n---END CONTEXT---"
    
    payload = {
        "model":"openai/gpt-4o",#"meta-llama/llama-3.1-405b-instruct:free",# mistralai/mistral-nemo meta-llama/llama-3.1-405b-instruct#"model":"openai/gpt-4o",#"model": "google/gemini-flash-1.5", # A capable and fast model
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": full_prompt}
        ],
        "max_tokens": 1024 # Allow for more detailed explanations
    }

    try:
        response = requests.post(api_url, headers=headers, json=payload, timeout=120)
        response.raise_for_status()
        ai_response = response.json()["choices"][0]["message"]["content"]
        print("Successfully received AI response.")
        return ai_response
    except requests.exceptions.RequestException as err:
        print(f"Error calling OpenRouter API: {err}")
        return f"Sorry, there was an error contacting the AI service: {err}"
    except (KeyError, IndexError) as e:
        print(f"Error parsing AI response: {e}")
        return "Sorry, I received an invalid response from the AI service."


# --- API ENDPOINT ---

@app.post("/student-assistant")
async def student_assistant(
    prompt: str = Form(...),
    files: Optional[List[UploadFile]] = File(None)
):
    """
    Main endpoint to handle student queries.
    Accepts a text prompt and up to 4 optional files.
    """
    temp_files = []
    try:
        # Handle file uploads if they exist
        if files:
            if len(files) > 4:
                raise HTTPException(status_code=400, detail="You can upload a maximum of 4 files.")

            for file in files:
                # Save the uploaded file temporarily
                file_path = f"temp_{file.filename}"
                with open(file_path, "wb") as buffer:
                    buffer.write(await file.read())
                temp_files.append(file_path)
                print(f"Saved temporary file: {file_path}")

        # Step 1: Extract text from all saved images concurrently
        extracted_texts = []
        if temp_files:
            print("Starting text extraction from all files...")
            tasks = [extract_text_from_image_async(path) for path in temp_files]
            extracted_texts = await asyncio.gather(*tasks)
        
        # Combine all extracted text into a single context string
        context_from_files = "\n\n".join(filter(None, extracted_texts))

        # Step 2: Get the AI tutor response using the prompt and context
        ai_response = get_ai_tutor_response(prompt, context_from_files)

        # Return the final response
        return {"response": ai_response}

    except Exception as e:
        # Raise a generic server error for any unexpected issues
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {e}")

    finally:
        # Step 3: Clean up by deleting all temporary files
        if temp_files:
            print("Cleaning up temporary files...")
            for file_path in temp_files:
                if os.path.exists(file_path):
                    os.remove(file_path)
            print("Cleanup complete.")

# --- RUN THE APP ---

if __name__ == "__main__":
    # To run this app:
    # 1. Make sure you have all dependencies: pip install "fastapi[all]" easyocr requests
    # 2. Run in your terminal: uvicorn main:app --host 0.0.0.0 --port 8001 --reload
    uvicorn.run(app, host="0.0.0.0", port=8001)
