# app.py - Enhanced Session-Based AI Tutor with Multi-Format File Support

import os
import json
import time
import hashlib
import asyncio
import tempfile
import mimetypes
from uuid import uuid4
from datetime import datetime
from typing import List, Optional, Dict, Any, Tuple
from pathlib import Path

import boto3
import uvicorn
import easyocr
import requests
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from mangum import Mangum
from botocore.exceptions import ClientError

# Document processing libraries
try:
    import PyPDF2
    import pdfplumber
except ImportError:
    print("Warning: PDF processing libraries not available")
    
try:
    import docx
except ImportError:
    print("Warning: Word document processing not available")
    
try:
    from openpyxl import load_workbook
except ImportError:
    print("Warning: Excel processing not available")

# Fix cache directories for Lambda
os.environ["HF_HOME"] = "/tmp/huggingface"
os.environ["TRANSFORMERS_CACHE"] = "/tmp/huggingface"
os.environ["EASYOCR_MODULE_PATH"] = "/tmp/easyocr"
os.makedirs("/tmp/huggingface", exist_ok=True)
os.makedirs("/tmp/easyocr", exist_ok=True)

print("Initializing services...")

# Initialize EasyOCR
reader = easyocr.Reader(['en'])
print("EasyOCR Reader initialized.")

# Initialize DynamoDB
sessions_table = None
try:
    dynamodb = boto3.resource('dynamodb', region_name=os.getenv('AWS_REGION', 'ap-south-1'))
    table_name = os.getenv('DYNAMODB_TABLE', 'ai-student-tutor-sessions')
    sessions_table = dynamodb.Table(table_name)
    print(f"Connected to DynamoDB table: {table_name}")
except Exception as e:
    print(f"Warning: DynamoDB not available: {e}")

# FastAPI app
app = FastAPI(title="AI Student Tutor API")
handler = Mangum(app)

#app.add_middleware(
#    CORSMiddleware,
#    allow_origins=["*"],
#    allow_credentials=True,
#    allow_methods=["*"],
#    allow_headers=["*"],
#)

# Helper Functions
def create_session_id() -> str:
    return hashlib.md5(f"{time.time()}_{uuid4()}".encode()).hexdigest()

def save_session(session_id: str, data: Dict[str, Any]) -> bool:
    if not sessions_table:
        return False
    try:
        ttl = int(time.time()) + 1200  # 20 minutes
        item = {
            'session_id': session_id,
            'created_at': data.get('created_at', datetime.now().isoformat()),
            'last_activity': datetime.now().isoformat(),
            'conversation_history': data.get('conversation_history', []),
            'document_texts': data.get('document_texts', []),
            'ttl': ttl
        }
        sessions_table.put_item(Item=item)
        print(f"Session {session_id} saved")
        return True
    except Exception as e:
        print(f"Save error: {e}")
        return False

def load_session(session_id: str) -> Optional[Dict[str, Any]]:
    if not sessions_table:
        return None
    try:
        response = sessions_table.get_item(Key={'session_id': session_id})
        if 'Item' not in response:
            return None
        item = response['Item']
        if item.get('ttl', 0) < time.time():
            sessions_table.delete_item(Key={'session_id': session_id})
            return None
        return {
            'session_id': item['session_id'],
            'created_at': item.get('created_at'),
            'last_activity': item.get('last_activity'),
            'conversation_history': item.get('conversation_history', []),
            'document_texts': item.get('document_texts', [])
        }
    except Exception as e:
        print(f"Load error: {e}")
        return None

def update_session_activity(session_id: str):
    if not sessions_table:
        return
    try:
        ttl = int(time.time()) + 1200
        sessions_table.update_item(
            Key={'session_id': session_id},
            UpdateExpression='SET last_activity = :activity, #ttl = :ttl',  # Fixed reserved keyword
            ExpressionAttributeNames={
                '#ttl': 'ttl'  # Escape reserved keyword
            },
            ExpressionAttributeValues={
                ':activity': datetime.now().isoformat(),
                ':ttl': ttl
            }
        )
    except Exception as e:
        print(f"Update error: {e}")

# File Processing Functions
def extract_pdf_text(file_path: str) -> str:
    """Extract text from PDF using pdfplumber (better than PyPDF2)"""
    try:
        with pdfplumber.open(file_path) as pdf:
            text = ""
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text.strip()
    except Exception as e:
        print(f"PDF extraction error: {e}")
        # Fallback to PyPDF2
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text = ""
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
                return text.strip()
        except Exception as e2:
            print(f"PyPDF2 fallback error: {e2}")
            return ""

def extract_docx_text(file_path: str) -> str:
    """Extract text from Word documents"""
    try:
        doc = docx.Document(file_path)
        text = ""
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        return text.strip()
    except Exception as e:
        print(f"DOCX extraction error: {e}")
        return ""

def extract_txt_text(file_path: str) -> str:
    """Extract text from plain text files"""
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            return file.read()
    except UnicodeDecodeError:
        # Try with different encoding
        try:
            with open(file_path, 'r', encoding='latin-1') as file:
                return file.read()
        except Exception as e:
            print(f"TXT extraction error: {e}")
            return ""
    except Exception as e:
        print(f"TXT extraction error: {e}")
        return ""

def extract_excel_text(file_path: str) -> str:
    """Extract text from Excel files"""
    try:
        workbook = load_workbook(file_path, data_only=True)
        text = ""
        for sheet_name in workbook.sheetnames:
            sheet = workbook[sheet_name]
            text += f"Sheet: {sheet_name}\n"
            for row in sheet.iter_rows(values_only=True):
                row_text = "\t".join([str(cell) if cell is not None else "" for cell in row])
                if row_text.strip():
                    text += row_text + "\n"
            text += "\n"
        return text.strip()
    except Exception as e:
        print(f"Excel extraction error: {e}")
        return ""

async def extract_text_from_file_async(file_path: str) -> Tuple[str, str, str]:
    """
    Extract text from various file types
    Returns (extracted_text, status, message)
    """
    loop = asyncio.get_running_loop()
    filename = Path(file_path).name.split('_', 2)[-1]  # Get original filename
    file_extension = Path(file_path).suffix.lower()
    
    try:
        # Determine file type and process accordingly
        if file_extension in ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp']:
            # Image files - use OCR
            result = await loop.run_in_executor(None, reader.readtext, file_path)
            text = " ".join([detection[1] for detection in result])
            if text.strip():
                return text, "success", f"✅ {filename}: Text extracted from image"
            else:
                return "", "no_text", f"⚠️ {filename}: No text found in image"
                
        elif file_extension == '.pdf':
            # PDF files
            text = await loop.run_in_executor(None, extract_pdf_text, file_path)
            if text.strip():
                return text, "success", f"✅ {filename}: Text extracted from PDF"
            else:
                return "", "no_text", f"⚠️ {filename}: No text found in PDF"
                
        elif file_extension in ['.docx', '.doc']:
            # Word documents
            text = await loop.run_in_executor(None, extract_docx_text, file_path)
            if text.strip():
                return text, "success", f"✅ {filename}: Text extracted from Word document"
            else:
                return "", "no_text", f"⚠️ {filename}: No text found in Word document"
                
        elif file_extension == '.txt':
            # Text files
            text = await loop.run_in_executor(None, extract_txt_text, file_path)
            if text.strip():
                return text, "success", f"✅ {filename}: Text file processed"
            else:
                return "", "no_text", f"⚠️ {filename}: Text file is empty"
                
        elif file_extension in ['.xlsx', '.xls']:
            # Excel files
            text = await loop.run_in_executor(None, extract_excel_text, file_path)
            if text.strip():
                return text, "success", f"✅ {filename}: Text extracted from Excel"
            else:
                return "", "no_text", f"⚠️ {filename}: No text found in Excel"
                
        else:
            return "", "unsupported", f"❌ {filename}: Unsupported file type ({file_extension})"
            
    except Exception as e:
        error_msg = f"❌ {filename}: Processing failed - {str(e)}"
        print(f"File processing error: {e}")
        return "", "error", error_msg

def get_ai_response(prompt: str, context: str, conversation_history: List = None) -> str:
    api_key = os.getenv("OPENROUTER_API_KEY", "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")
    if not api_key:
        return "API key not configured"
    
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    
    system_prompt = (
        "You are 'Zender AI Made by Kumar Kartikay shankar', an expert AI Constitution Guide. "
        "Use the conversation history and document context to provide helpful responses. "
        "Be patient, supportive, and build on previous discussions when relevant."
    )
    
    # Build prompt with context
    full_prompt = f"User's question: {prompt}"
    if conversation_history and len(conversation_history) > 0:
        recent = conversation_history[-3:]  # Last 3 exchanges
        history = "\n".join([f"Q: {item['user']}\nA: {item['ai']}" for item in recent])
        full_prompt += f"\n\nRecent conversation:\n{history}"
    if context:
        full_prompt += f"\n\nDocument context:\n{context}"
    
    payload = {
        "model": "openai/gpt-4o",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": full_prompt}
        ],
        "max_tokens": 1024
    }
    
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=120)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]
    except Exception as e:
        print(f"AI API error: {e}")
        return "Sorry, there was an error getting the AI response."

# Main API Endpoint
@app.post("/student-assistant")
async def student_assistant(
    prompt: str = Form(...),
    session_id: Optional[str] = Form(None),
    files: Optional[List[UploadFile]] = File(None)
):
    """Main endpoint - automatically creates session if not provided"""
    temp_files = []
    try:
        # Create new session if no session_id provided
        if not session_id:
            session_id = create_session_id()
            session_data = {
                'created_at': datetime.now().isoformat(),
                'conversation_history': [],
                'document_texts': []
            }
            save_session(session_id, session_data)
            print(f"Created new session: {session_id}")
        else:
            # Load existing session or create new if expired/not found
            session_data = load_session(session_id)
            if not session_data:
                session_id = create_session_id()  # Create new if old one expired
                session_data = {
                    'created_at': datetime.now().isoformat(),
                    'conversation_history': [],
                    'document_texts': []
                }
                save_session(session_id, session_data)
                print(f"Session expired, created new: {session_id}")

        # Process uploaded files
        file_processing_results = []
        new_documents = 0
        if files:
            if len(files) > 4:
                raise HTTPException(status_code=400, detail="Maximum 4 files allowed per request")
            
            for file in files:
                tmp_name = f"temp_{uuid4().hex}_{file.filename}"
                tmp_path = os.path.join(tempfile.gettempdir(), tmp_name)
                with open(tmp_path, "wb") as f:
                    f.write(await file.read())
                temp_files.append(tmp_path)
            
            # Process all files with universal handler
            print(f"Processing {len(temp_files)} files...")
            results = await asyncio.gather(*(extract_text_from_file_async(path) for path in temp_files))
            
            for text, status, message in results:
                file_processing_results.append(message)
                if text.strip() and status == "success":
                    session_data['document_texts'].append(text)
                    new_documents += 1
            
            print(f"=== FILE PROCESSING SUMMARY ===")
            print(f"Files processed: {len(results)}")
            print(f"Successful extractions: {new_documents}")
            print(f"Results: {file_processing_results}")

        # Prepare context from all session documents
        document_context = "\n\n".join(session_data.get('document_texts', []))
        
        # Get AI response with full context
        ai_response = get_ai_response(prompt, document_context, session_data.get('conversation_history', []))
        
        # Add to conversation history
        session_data['conversation_history'].append({
            "timestamp": datetime.now().isoformat(),
            "user": prompt,
            "ai": ai_response
        })
        
        # Keep only last 10 exchanges
        if len(session_data['conversation_history']) > 10:
            session_data['conversation_history'] = session_data['conversation_history'][-10:]
        
        # Save updated session
        save_session(session_id, session_data)
        update_session_activity(session_id)
        
        return {
            "response": ai_response,
            "session_id": session_id,
            "session_active": True,
            "documents_in_session": len(session_data.get('document_texts', [])),
            "new_documents_added": new_documents,
            "file_processing_results": file_processing_results,
            "supported_formats": "PDF, Word (docx), Excel (xlsx), Text (txt), Images (jpg, png, gif, bmp, tiff, webp)"
        }
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Cleanup temp files
        for path in temp_files:
            try:
                if os.path.exists(path):
                    os.remove(path)
            except Exception as e:
                print(f"Cleanup error: {e}")

# Test endpoint for file processing
@app.post("/test-file-upload")
async def test_file_upload(files: List[UploadFile] = File(...)):
    """Test endpoint to check file processing without AI"""
    temp_files = []
    try:
        results = []
        for file in files:
            tmp_name = f"temp_{uuid4().hex}_{file.filename}"
            tmp_path = os.path.join(tempfile.gettempdir(), tmp_name)
            with open(tmp_path, "wb") as f:
                f.write(await file.read())
            temp_files.append(tmp_path)
            
            # Get file info
            mime_type, _ = mimetypes.guess_type(tmp_path)
            file_size = os.path.getsize(tmp_path)
            results.append({
                "filename": file.filename,
                "size": file_size,
                "mime_type": mime_type,
                "is_supported": Path(tmp_path).suffix.lower() in [
                    '.pdf', '.txt', '.docx', '.doc', '.xlsx', '.xls',
                    '.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.webp'
                ]
            })
        
        # Process files
        processing_results = await asyncio.gather(*(extract_text_from_file_async(path) for path in temp_files))
        
        return {
            "files_received": len(files),
            "file_details": results,
            "processing_results": [
                {
                    "text_preview": text[:100] + "..." if len(text) > 100 else text,
                    "text_length": len(text),
                    "status": status,
                    "message": message
                } for text, status, message in processing_results
            ]
        }
    finally:
        # Cleanup
        for path in temp_files:
            try:
                if os.path.exists(path):
                    os.remove(path)
            except:
                pass

# Health check
@app.get("/health")
def health_check():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

# Optional: Get session info
@app.get("/session/{session_id}")
def get_session_info(session_id: str):
    session = load_session(session_id)
    if not session:
        return {"active": False, "message": "Session not found or expired"}
    
    return {
        "active": True,
        "session_id": session_id,
        "created_at": session.get('created_at'),
        "conversation_count": len(session.get('conversation_history', [])),
        "documents_count": len(session.get('document_texts', []))
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
