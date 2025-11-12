import json
import os
import boto3
import requests
import uuid
import time
import base64
import easyocr
from typing import List, Dict

# --- INITIALIZATION (runs on Lambda cold start) ---
print("Initializing EasyOCR Reader...")
reader = easyocr.Reader(['en'])
print("EasyOCR Reader initialized.")

# Get configuration from environment variables set in serverless.yml
DYNAMODB_TABLE = os.environ.get("DYNAMODB_TABLE")
S3_BUCKET = os.environ.get("S3_BUCKET")
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY") # Securely get API key

# Initialize AWS clients
dynamodb = boto3.resource('dynamodb')
table = dynamodb.Table(DYNAMODB_TABLE)
s3 = boto3.client('s3')

# --- CORE LOGIC ---
def get_ai_response(conversation_history: List[Dict]) -> str:
    # This function is mostly the same as your get_ai_tutor_response
    api_url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = { "model": "openai/gpt-4o", "messages": conversation_history }

    try:
        response = requests.post(api_url, headers=headers, json=payload, timeout=120)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]
    except Exception as e:
        print(f"Error calling AI service: {e}")
        return "Sorry, there was an error with the AI service."

def lambda_handler(event, context):
    """ Main entry point for the AWS Lambda function. """
    try:
        body = json.loads(event.get("body", "{}"))
        user_prompt = body.get("prompt")
        session_id = body.get("session_id")
        base64_image = body.get("base64_image")

        if not user_prompt:
            return {"statusCode": 400, "body": json.dumps({"error": "A 'prompt' is required."})}

        # --- RAG: Text Extraction from Image ---
        context_from_files = ""
        if base64_image:
            try:
                image_bytes = base64.b64decode(base64_image)
                temp_file_path = f"/tmp/{uuid.uuid4()}.png"
                with open(temp_file_path, "wb") as f:
                    f.write(image_bytes)
                
                result = reader.readtext(temp_file_path)
                context_from_files = " ".join([d[1] for d in result])
                os.remove(temp_file_path)
            except Exception as e:
                print(f"Error during OCR: {e}")

        # --- Session Management ---
        if not session_id:
            session_id = str(uuid.uuid4())
            system_prompt = "Your name is 'GG AI powered by KnowledgeSun'..." # Your original system prompt
            conversation_history = [{"role": "system", "content": system_prompt}]
        else:
            response = table.get_item(Key={'session_id': session_id})
            conversation_history = response.get('Item', {}).get('history', [])
            if not conversation_history:
                return {"statusCode": 404, "body": json.dumps({"error": "Session not found."})}
        
        # Augment the prompt with extracted text
        full_user_prompt = user_prompt
        if context_from_files:
            full_user_prompt += f"\n\n--- CONTEXT FROM DOCUMENT ---\n{context_from_files}\n--- END CONTEXT ---"

        conversation_history.append({"role": "user", "content": full_user_prompt})
        ai_response = get_ai_response(conversation_history)
        conversation_history.append({"role": "assistant", "content": ai_response})

        # Save session to DynamoDB with a 20-minute TTL
        ttl = int(time.time()) + (20 * 60)
        table.put_item(Item={'session_id': session_id, 'history': conversation_history, 'ttl': ttl})
        
        return {
            "statusCode": 200,
            "headers": {"Content-Type": "application/json", "Access-Control-Allow-Origin": "*"},
            "body": json.dumps({"response": ai_response, "session_id": session_id})
        }
    except Exception as e:
        print(f"Handler error: {e}")
        return {"statusCode": 500, "body": json.dumps({"error": "Internal server error."})}