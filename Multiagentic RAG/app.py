"""
Titanic Multi-Agent RAG System - V4 Fixed
Real Imagen Image Generation Integration
Requires: pip install flask google-genai chromadb pypdf python-dotenv sentence-transformers flask-cors
"""

from flask import Flask, request, jsonify, render_template_string, send_from_directory
from flask_cors import CORS
from google import genai
from google.genai.types import GenerateImagesConfig
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import os
import PyPDF2
import pickle
import hashlib
from typing import List, Dict
from datetime import datetime
from dotenv import load_dotenv
import concurrent.futures
import logging

# --- Load Environment ---
load_dotenv()

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
PROJECT_ID = "devfest-demos-472013"
LOCATION = "us-central1"
PDF_PATH = r"C:\Users\priya\Desktop\October talks\multiagentic-RAG\Titanic.pdf"
CACHE_DIR = "embeddings_cache"
OUTPUT_DIR = "generated_images"

os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Set up Google Cloud environment
os.environ["GOOGLE_CLOUD_PROJECT"] = PROJECT_ID
os.environ["GOOGLE_CLOUD_LOCATION"] = LOCATION
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"

# --- Initialize Google GenAI Client ---
print("Initializing Google GenAI Client...")
try:
    client = genai.Client()
    print("GenAI Client Ready!")
    print(f"Project: {PROJECT_ID}")
    print(f"Location: {LOCATION}")
except Exception as e:
    print(f"Error initializing GenAI client: {e}")
    client = None

# --- Initialize Local Embedding Model ---
print("Loading open-source embedding model (one-time download)...")
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
print("Embedding model loaded!")


def load_pdf_text(pdf_path: str) -> str:
    """Load and extract text from PDF"""
    try:
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text()
            print(f"PDF loaded successfully ({len(text)} chars)")
            return text
    except Exception as e:
        print(f"Error loading PDF from {pdf_path}: {e}")
        return "Error: Could not load Titanic document."

TITANIC_DOCUMENT = load_pdf_text(PDF_PATH)


# --- AGENT 1: RAG AGENT (Historical Archivist) ---
class TitanicRAGAgent:
    """RAG Agent using open-source embeddings"""
    
    def __init__(self):
        self.embeddings_cache_file = os.path.join(CACHE_DIR, "embeddings_local.pkl")
        self.setup_vector_store()
    
    def _get_text_hash(self, text: str) -> str:
        return hashlib.md5(text.encode()).hexdigest()
    
    def _load_embeddings_cache(self) -> Dict:
        if os.path.exists(self.embeddings_cache_file):
            try:
                with open(self.embeddings_cache_file, 'rb') as f:
                    return pickle.load(f)
            except: return {}
        return {}
    
    def _save_embeddings_cache(self, cache: Dict):
        try:
            with open(self.embeddings_cache_file, 'wb') as f:
                pickle.dump(cache, f)
        except Exception as e:
            print(f"Error saving cache: {e}")
    
    def setup_vector_store(self):
        self.client = chromadb.Client(Settings(anonymized_telemetry=False, allow_reset=True))
        try:
            self.collection = self.client.get_collection("titanic_docs_local_v3")
            print("Using existing vector store")
        except:
            self.collection = self.client.create_collection("titanic_docs_local_v3")
        
        if self.collection.count() == 0:
            print("Vector store not found or empty. Populating...")
            self._populate_vector_store()
        else:
            print(f"Vector store ready: {self.collection.count()} chunks")
    
    def _chunk_text(self, text: str, chunk_size: int = 700, overlap: int = 100) -> List[str]:
        words = text.split()
        chunks = []
        for i in range(0, len(words), chunk_size - overlap):
            chunks.append(' '.join(words[i:i + chunk_size]))
        return chunks
    
    def _get_embedding(self, text: str) -> List[float]:
        return embedding_model.encode(text, convert_to_tensor=False).tolist()
    
    def _populate_vector_store(self):
        print("Chunking document...")
        chunks = self._chunk_text(TITANIC_DOCUMENT)
        print(f"Created {len(chunks)} chunks")
        
        embeddings_cache = self._load_embeddings_cache()
        print(f"Generating embeddings locally (fast, no rate limits)...")
        
        uncached_chunks = [c for c in chunks if self._get_text_hash(c) not in embeddings_cache]
        
        if uncached_chunks:
            print(f"Processing {len(uncached_chunks)} new chunks...")
            batch_embeddings = embedding_model.encode(uncached_chunks, show_progress_bar=True, convert_to_tensor=False)
            for chunk, embedding in zip(uncached_chunks, batch_embeddings):
                embeddings_cache[self._get_text_hash(chunk)] = embedding.tolist()
        
        print("Adding to vector store...")
        for idx, chunk in enumerate(chunks):
            self.collection.add(
                embeddings=[embeddings_cache[self._get_text_hash(chunk)]],
                documents=[chunk],
                ids=[f"chunk_{idx}"]
            )
        
        self._save_embeddings_cache(embeddings_cache)
        print("Vector store populated and ready!")
    
    def query(self, question: str) -> Dict:
        print(f"RAG Agent: Received query: {question}")
        question_embedding = self._get_embedding(question)
        
        results = self.collection.query(query_embeddings=[question_embedding], n_results=6)
        context = "\n\n".join(results['documents'][0])
        
        prompt = f"""You are a Historical Archivist. Your sole task is to answer the question based only on the provided context document about the Titanic.
Do not add any outside information, commentary, or pleasantries.
If the context doesn't contain the answer, state "The provided document does not contain information on this topic."

Context:
{context}

Question: {question}

Factual Answer:"""
        
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )
        print("RAG Agent: Generated answer.")
        return {
            "agent": "Historical Agent",
            "content": response.text,
            "source": "Titanic Document (Local)"
        }


# --- AGENT 2: IMAGEN AGENT (Real Image Generation using Imagen API) ---
class ImagenAgent:
    """Generates actual images using Google's Imagen models with dynamic prompt engineering"""
    
    def _analyze_query_intent(self, query: str, rag_context: str) -> Dict:
        """Analyze query to determine the best visual approach"""
        query_lower = query.lower()
        context_lower = rag_context.lower()
        
        # Detect query categories
        categories = {
            "ship_structure": any(word in query_lower for word in ["ship", "boat", "deck", "staircase", "room", "cabin", "engine", "funnel"]),
            "people": any(word in query_lower for word in ["passenger", "crew", "captain", "people", "man", "woman", "child", "family"]),
            "disaster": any(word in query_lower for word in ["sink", "sinking", "iceberg", "collision", "disaster", "tragedy", "death"]),
            "luxury": any(word in query_lower for word in ["luxury", "grand", "elegant", "fancy", "first class", "dining", "ballroom"]),
            "daily_life": any(word in query_lower for word in ["life", "activities", "routine", "food", "entertainment", "music"]),
            "atmosphere": any(word in query_lower for word in ["night", "day", "weather", "ocean", "sea", "sky", "stars", "moon"])
        }
        
        # Determine scene type
        if categories["disaster"]:
            scene_type = "dramatic"
        elif categories["luxury"]:
            scene_type = "elegant"
        elif categories["people"]:
            scene_type = "character-focused"
        elif categories["ship_structure"]:
            scene_type = "architectural"
        else:
            scene_type = "narrative"
        
        # Determine setting
        if "night" in query_lower or "stars" in query_lower or "moon" in query_lower:
            time_setting = "night"
        elif "day" in query_lower or "sun" in query_lower:
            time_setting = "day"
        else:
            time_setting = "neutral"
        
        return {
            "categories": categories,
            "scene_type": scene_type,
            "time_setting": time_setting,
            "main_subject": self._extract_main_subject(query, rag_context)
        }
    
    def _extract_main_subject(self, query: str, rag_context: str) -> str:
        """Extract the main visual subject from query and context"""
        query_lower = query.lower()
        
        # Priority subjects for visualization
        subjects = [
            "grand staircase", "captain smith", "first class dining", "third class passengers",
            "lifeboats", "iceberg collision", "engine room", "promenade deck", "ballroom",
            "cabin", "bridge", "funnels", "smokestacks", "orchestra", "crowd on deck"
        ]
        
        for subject in subjects:
            if subject in query_lower or subject in rag_context.lower():
                return subject
        
        # Fallback to key nouns
        if "titanic" in query_lower:
            return "titanic ship"
        elif "passenger" in query_lower:
            return "passengers"
        elif "crew" in query_lower:
            return "crew members"
        else:
            return "titanic scene"
    
    def _generate_dynamic_prompt(self, query: str, rag_context: str, analysis: Dict) -> str:
        """Generate context-aware image prompts"""
        
        # Base style
        base_style = "Create a warm, colorful cartoon illustration with friendly, inviting colors and simple, clear details. The art style should be child-friendly and approachable."
        
        # Scene-specific prompts
        scene_prompts = {
            "dramatic": f"""{base_style}

Scene: Show the dramatic moment of {analysis['main_subject']} during the Titanic's story.
Use deep blues for the ocean, but keep the overall tone educational rather than scary.
Focus on the action and historical significance without being frightening.
Context: {rag_context[:150]}""",
            
            "elegant": f"""{base_style}

Scene: Show the elegant luxury of {analysis['main_subject']} on the Titanic.
Use rich colors like golds, deep reds, and warm woods to convey sophistication.
Highlight the grandeur and opulence of the ship's design.
Context: {rag_context[:150]}""",
            
            "character-focused": f"""{base_style}

Scene: Show {analysis['main_subject']} in their natural setting on the Titanic.
Focus on human expressions and activities with warm, friendly colors.
Make the people relatable and the scene engaging.
Context: {rag_context[:150]}""",
            
            "architectural": f"""{base_style}

Scene: Show the impressive structure of {analysis['main_subject']} on the Titanic.
Use clean lines and clear details to highlight the ship's engineering and design.
Focus on scale and craftsmanship with educational clarity.
Context: {rag_context[:150]}""",
            
            "narrative": f"""{base_style}

Scene: Illustrate the story of {analysis['main_subject']} from the Titanic.
Create a clear visual narrative that explains the historical event or daily life.
Use storytelling elements with warm, engaging colors.
Context: {rag_context[:150]}"""
        }
        
        # Time setting adjustments
        time_adjustments = {
            "night": " The scene should take place at night with stars or moonlight visible.",
            "day": " The scene should take place during daylight with clear, bright lighting.",
            "neutral": ""
        }
        
        # Combine elements
        prompt = scene_prompts.get(analysis['scene_type'], scene_prompts['narrative'])
        prompt += time_adjustments.get(analysis['time_setting'], time_adjustments['neutral'])
        
        return prompt
    
    def generate_visual_concept(self, query: str, rag_context: str) -> Dict:
        print(f"Imagen Agent: Received query: {query}")
        
        # Analyze query for better prompt generation
        analysis = self._analyze_query_intent(query, rag_context)
        print(f"Query analysis: {analysis}")
        
        # Generate dynamic prompt
        image_prompt = self._generate_dynamic_prompt(query, rag_context, analysis)
        print(f"Generated dynamic prompt: {image_prompt[:200]}...")
        
        try:
            # Try Imagen models in order of preference
            models_to_try = [
                "imagen-4.0-fast-generate-001",
                "imagen-3.0-generate-002",
                "imagen-4.0-generate-001"
            ]
            
            for model_name in models_to_try:
                try:
                    logger.info(f"Trying Imagen model: {model_name}")
                    
                    response = client.models.generate_images(
                        model=model_name,
                        prompt=image_prompt,
                        config=GenerateImagesConfig(
                            image_size="1K",  # Faster generation
                        ),
                    )
                    
                    if not response.generated_images:
                        raise Exception("No images generated")
                    
                    generated_image = response.generated_images[0]
                    image_bytes = generated_image.image.image_bytes
                    
                    # Save image
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"titanic_{timestamp}.png"
                    filepath = os.path.join(OUTPUT_DIR, filename)
                    
                    with open(filepath, 'wb') as f:
                        f.write(image_bytes)
                    
                    file_size = f"{len(image_bytes) / 1024:.1f} KB"
                    logger.info(f"Image saved: {filepath} ({file_size})")
                    
                    return {
                        "agent": "Imagen Agent",
                        "image_url": f'/images/{filename}',
                        "filename": filename,
                        "model_used": model_name,
                        "detailed_prompt": f"Generated using {model_name}: {image_prompt[:200]}..."
                    }
                    
                except Exception as e:
                    logger.warning(f"Model {model_name} failed: {str(e)}")
                    continue
            
            # All models failed
            raise Exception("All Imagen models failed to generate image")
            
        except Exception as e:
            logger.error(f"Imagen Agent ERROR: {e}")
            return {
                "agent": "Imagen Agent",
                "image_url": None,
                "filename": None,
                "model_used": "None",
                "detailed_prompt": f"Image generation failed: {str(e)}\n\nPrompt was: {image_prompt}"
            }


# --- AGENT 3: POEM AGENT (Creative) ---
class CreativeAgent:
    """Generates a high-quality poem."""
    
    def generate_creative_content(self, query: str, rag_context: str) -> Dict:
        print(f"Creative Agent: Received query: {query}")
        
        prompt = f"""You are a talented poet who writes moving poetry.

User's question: "{query}"

Historical facts about the Titanic: "{rag_context}"

Write a beautiful 12-line poem that:
- Directly answers or explores the user's question
- Uses the historical facts provided
- Creates vivid imagery and emotion
- Is easy to understand
- Tells a story related to the query

Output ONLY the poem, nothing else."""
        
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )
        
        print("Creative Agent: Generated poem.")
        
        return {
            "agent": "Creative Agent",
            "content_type": "Poem",
            "content": response.text.strip()
        }


# --- Agent Initialization ---
rag_agent = None
imagen_agent = None
creative_agent = None
is_initializing = False

def init_agents():
    """Initializes all agents, but only if they haven't been already."""
    global rag_agent, imagen_agent, creative_agent, is_initializing
    
    if rag_agent is not None or is_initializing:
        return

    is_initializing = True
    print("--- STARTING AGENT INITIALIZATION (FIRST QUERY ONLY) ---")
    try:
        rag_agent = TitanicRAGAgent()
        imagen_agent = ImagenAgent()
        creative_agent = CreativeAgent()
        print("--- ALL AGENTS READY! ---")
    except Exception as e:
        print(f"CRITICAL ERROR during initialization: {e}")
    finally:
        is_initializing = False


# --- API Endpoint ---
@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)


@app.route('/images/<filename>')
def serve_image(filename):
    """Serve generated images"""
    return send_from_directory(OUTPUT_DIR, filename)


@app.route('/api/query', methods=['POST'])
def query():
    if rag_agent is None:
        init_agents()
        if is_initializing:
            return jsonify({"error": "System is initializing, please wait..."}), 503
    
    data = request.json
    user_query = data.get('query', '')
    if not user_query:
        return jsonify({"error": "No query provided"}), 400
    
    try:
        print(f"\n--- New Query: {user_query} ---")
        
        rag_response = rag_agent.query(user_query)
        rag_context = rag_response['content']
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            future_visual = executor.submit(imagen_agent.generate_visual_concept, user_query, rag_context)
            future_creative = executor.submit(creative_agent.generate_creative_content, user_query, rag_context)
            
            visual_response = future_visual.result()
            creative_response = future_creative.result()
        
        print("All agents completed!")
        
        return jsonify({
            "success": True,
            "query": user_query,
            "timestamp": datetime.now().isoformat(),
            "responses": {
                "rag": rag_response,
                "visual": visual_response,
                "creative": creative_response
            }
        })
    
    except Exception as e:
        print(f"Error during parallel query processing: {e}")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        "status": "healthy",
        "project": PROJECT_ID,
        "agents_ready": rag_agent is not None
    })


# --- FIXED HTML TEMPLATE (No Emojis, Better Image Display) ---
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Titanic Multi-Agent System</title>
    <link href="https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;700&display=swap" rel="stylesheet">
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Roboto', -apple-system, BlinkMacSystemFont, sans-serif;
            background-color: #F8F9FA;
            color: #3C4043;
            min-height: 100vh;
        }
        
        .container {
            max-width: 1400px;
            margin: 0 auto;
            padding: 24px;
        }
        
        .header {
            background: #fff;
            padding: 20px 24px;
            border-radius: 8px;
            box-shadow: 0 1px 2px 0 rgba(60,64,67,.3), 0 1px 3px 1px rgba(60,64,67,.15);
            margin-bottom: 24px;
        }
        
        .header-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 16px;
        }
        
        .header-top h1 {
            font-size: 24px;
            font-weight: 500;
            color: #202124;
        }
        
        .logo-container {
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 16px;
            font-weight: 500;
            color: #5F6368;
        }
        
        .g-blue { color: #4285F4; }
        .g-red { color: #DB4437; }
        .g-yellow { color: #F4B400; }
        .g-green { color: #0F9D58; }
        
        .input-container {
            display: flex;
            gap: 12px;
        }
        
        #query-input {
            flex: 1;
            padding: 14px 20px;
            font-size: 16px;
            border: 1px solid #DADCE0;
            border-radius: 8px;
            outline: none;
            transition: all 0.2s;
        }
        
        #query-input:focus {
            border-color: #4285F4;
            box-shadow: 0 0 0 1px #4285F4;
        }
        
        .btn {
            padding: 14px 28px;
            border: none;
            border-radius: 8px;
            font-size: 16px;
            font-weight: 500;
            cursor: pointer;
            transition: all 0.2s;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 8px;
        }
        
        .btn-primary {
            background-color: #4285F4;
            color: white;
        }
        
        .btn-primary:hover {
            background-color: #3367D6;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        }
        
        .btn:disabled {
            background-color: #F1F3F4;
            color: #9AA0A6;
            cursor: not-allowed;
        }
        
        .main-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(350px, 1fr));
            gap: 20px;
        }
        
        .agent-card {
            background: #fff;
            border: 1px solid #DADCE0;
            border-radius: 12px;
            overflow: hidden;
            transition: all 0.3s ease;
            height: 500px;
            display: flex;
            flex-direction: column;
            opacity: 0.3;
        }

        .agent-card.active {
            opacity: 1;
            border-color: #4285F4;
            box-shadow: 0 4px 12px rgba(66, 133, 244, 0.15);
        }
        
        .agent-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 16px 20px;
            border-bottom: 1px solid #E8EAED;
            background: #F8F9FA;
        }
        
        .agent-title {
            font-size: 16px;
            font-weight: 500;
            color: #202124;
        }
        
        .agent-source {
            font-size: 12px;
            padding: 4px 8px;
            border-radius: 4px;
            background-color: #E8F0FE;
            color: #1967D2;
        }
        
        .agent-content {
            padding: 20px;
            font-size: 15px;
            line-height: 1.6;
            color: #5F6368;
            overflow-y: auto;
            flex-grow: 1;
        }

        .agent-content::-webkit-scrollbar { width: 6px; }
        .agent-content::-webkit-scrollbar-track { background: #F1F3F4; }
        .agent-content::-webkit-scrollbar-thumb { background: #DADCE0; border-radius: 3px; }
        
        .agent-content pre, .agent-content div[style*="white-space: pre-wrap"] {
            white-space: pre-wrap;
            font-family: 'Roboto', sans-serif;
        }
        
        /* Visual Agent Specific */
        .visual-content {
            padding: 0;
            display: flex;
            flex-direction: column;
        }
        
        .visual-image-container {
            width: 100%;
            height: 250px;
            background: #F1F3F4;
            display: flex;
            align-items: center;
            justify-content: center;
            overflow: hidden;
            position: relative;
        }
        
        .visual-image-container.loading::after {
            content: 'Generating image with Imagen...';
            position: absolute;
            color: #5F6368;
            font-size: 14px;
        }
        
        .visual-image-container .placeholder-text {
            color: #9AA0A6;
            font-size: 14px;
            text-align: center;
            padding: 20px;
        }
        
        .visual-content img {
            width: 100%;
            height: 100%;
            object-fit: contain;
            display: none;
            background: #fff;
        }
        
        .visual-content img.loaded {
            display: block;
        }
        
        .detailed-prompt-container {
            padding: 16px 20px;
            background: #F8F9FA;
            border-top: 1px solid #E8EAED;
            flex-grow: 1;
            overflow-y: auto;
        }
        
        .detailed-prompt-container strong {
            font-size: 13px;
            color: #202124;
            display: block;
            margin-bottom: 8px;
        }
        
        .detailed-prompt-text {
            font-size: 14px;
            color: #5F6368;
            line-height: 1.5;
        }

        .spinner {
            width: 20px;
            height: 20px;
            border: 3px solid rgba(255, 255, 255, 0.3);
            border-top-color: #fff;
            border-radius: 50%;
            animation: spin 1s linear infinite;
        }
        
        #btn-spinner.g-spinner {
            border-color: #4285F4;
            border-top-color: #fff;
            width: 18px; 
            height: 18px; 
            border-width: 2px;
        }
        
        .loading-overlay {
            position: fixed;
            top: 0; 
            left: 0; 
            right: 0; 
            bottom: 0;
            background: rgba(255, 255, 255, 0.7);
            backdrop-filter: blur(4px);
            display: none;
            align-items: center;
            justify-content: center;
            z-index: 1000;
        }
        
        .loading-content {
            text-align: center;
            padding: 30px;
            background: #fff;
            border-radius: 12px;
            box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        }
        
        .loading-content .g-spinner {
            width: 40px;
            height: 40px;
            border: 4px solid #F1F3F4;
            border-top-color: #4285F4;
            border-radius: 50%;
            animation: spin 1s linear infinite;
            margin: 0 auto 20px;
        }
        
        #loading-text {
            font-size: 16px;
            font-weight: 500;
            color: #3C4043;
        }
        
        @keyframes spin {
            to { transform: rotate(360deg); }
        }
        
        #query-display-container {
            margin-bottom: 20px;
            display: none;
        }
        
        #query-display-container h2 {
            font-weight: 500;
            font-size: 20px;
            color: #202124;
        }
        
        #query-text {
            color: #4285F4;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div class="header-top">
                <h1>Titanic Multi-Agent System</h1>
                <div class="logo-container">
                    <span style="color: #5F6368;">Powered by Gemini</span>
                </div>
            </div>
            
            <div class="input-container">
                <input 
                    type="text" 
                    id="query-input" 
                    placeholder="Ask about the Titanic's history, passengers, or voyage..."
                    onkeypress="if(event.key==='Enter') sendQuery()"
                    autofocus
                />
                <button onclick="sendQuery()" id="send-btn" class="btn btn-primary" type="button">
                    <span id="btn-text">Ask Question</span>
                    <div id="btn-spinner" class="g-spinner" style="display: none;"></div>
                </button>
            </div>
        </div>
        
        <div id="query-display-container">
            <h2>Results for: "<span id="query-text"></span>"</h2>
        </div>

        <div class="main-grid">
            <div class="agent-card" id="rag-card">
                <div class="agent-header">
                    <div class="agent-title">Historical Agent</div>
                    <span class="agent-source" id="rag-source">Local Document</span>
                </div>
                <div class="agent-content" id="rag-content">
                    <div style="white-space: pre-wrap;">Agent provides factual answers from the local Titanic PDF.</div>
                </div>
            </div>
            
            <div class="agent-card" id="visual-card">
                <div class="agent-header">
                    <div class="agent-title">Imagen Agent</div>
                    <span class="agent-source">AI Image Generation</span>
                </div>
                <div class="agent-content visual-content" id="visual-content">
                    <div class="visual-image-container" id="visual-image-container">
                        <div class="placeholder-text">Image will appear here after generation</div>
                        <img id="visual-image" src="" alt="Titanic visualization">
                    </div>
                    <div class="detailed-prompt-container">
                        <strong>Generation Details:</strong>
                        <div class="detailed-prompt-text" id="visual-prompt">Waiting for query...</div>
                    </div>
                </div>
            </div>
            
            <div class="agent-card" id="creative-card">
                <div class="agent-header">
                    <div class="agent-title">Creative Agent</div>
                    <span class="agent-source" id="creative-type">Poem</span>
                </div>
                <div class="agent-content" id="creative-content">
                    <div style="white-space: pre-wrap;">Agent writes an evocative poem based on the query and historical context.</div>
                </div>
            </div>
        </div>
    </div>
    
    <div id="loading-overlay" class="loading-overlay">
        <div class="loading-content">
            <div class="g-spinner"></div>
            <div id="loading-text">Initializing System...</div>
        </div>
    </div>
    
    <script>
        const queryInput = document.getElementById('query-input');
        const sendBtn = document.getElementById('send-btn');
        const btnText = document.getElementById('btn-text');
        const btnSpinner = document.getElementById('btn-spinner');
        const loadingOverlay = document.getElementById('loading-overlay');
        const loadingText = document.getElementById('loading-text');
        
        const queryDisplayContainer = document.getElementById('query-display-container');
        const queryText = document.getElementById('query-text');

        const allCards = document.querySelectorAll('.agent-card');

        let isInitialized = false;
        let isProcessing = false;

        function showLoading(text) {
            loadingText.textContent = text;
            loadingOverlay.style.display = 'flex';
        }
        
        function hideLoading() {
            loadingOverlay.style.display = 'none';
        }

        function toggleButton(processing) {
            isProcessing = processing;
            sendBtn.disabled = processing;
            queryInput.disabled = processing;
            btnText.style.display = processing ? 'none' : 'block';
            btnSpinner.style.display = processing ? 'block' : 'none';
        }
        
        function resetCards() {
            allCards.forEach(card => card.classList.remove('active'));
            queryDisplayContainer.style.display = 'none';

            // Reset RAG content
            document.getElementById('rag-content').innerHTML = '<div style="white-space: pre-wrap;">Processing...</div>';
            
            // Reset Visual content - properly reset without breaking structure
            const imgContainer = document.getElementById('visual-image-container');
            imgContainer.innerHTML = '<div class="placeholder-text">Generating image with Imagen...</div>';
            document.getElementById('visual-prompt').textContent = 'Generating...';
            
            // Reset Creative content
            document.getElementById('creative-content').innerHTML = '<div style="white-space: pre-wrap;">Processing...</div>';
        }
        
        async function sendQuery() {
            if (isProcessing) return;
            
            const query = queryInput.value.trim();
            if (!query) return;
            
            toggleButton(true);
            resetCards();

            queryText.textContent = query;
            queryDisplayContainer.style.display = 'block';

            if (!isInitialized) {
                showLoading('Initializing System & Generating Embeddings... (one-time setup)');
            }
            
            try {
                const response = await fetch('/api/query', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({ query })
                });
                
                isInitialized = true;
                hideLoading();
                
                if (!response.ok) {
                    const errData = await response.json();
                    throw new Error(errData.error || `HTTP error! status: ${response.status}`);
                }
                
                const data = await response.json();
                
                if (data.success) {
                    // RAG Card
                    const ragCard = document.getElementById('rag-card');
                    document.getElementById('rag-content').innerHTML = `<div style="white-space: pre-wrap;">${data.responses.rag.content}</div>`;
                    document.getElementById('rag-source').textContent = data.responses.rag.source;
                    ragCard.classList.add('active');

                    // Visual Card - REAL IMAGE GENERATION
                    const visualCard = document.getElementById('visual-card');
                    const imgContainer = document.getElementById('visual-image-container');
                    
                    // Clear any existing content
                    imgContainer.innerHTML = '';
                    
                    if (data.responses.visual.image_url) {
                        // Create a new image element
                        const visualImg = document.createElement('img');
                        visualImg.src = data.responses.visual.image_url;
                        visualImg.alt = 'Titanic visualization';
                        visualImg.style.display = 'none';
                        
                        imgContainer.appendChild(visualImg);
                        
                        visualImg.onload = function() {
                            visualImg.style.display = 'block';
                            visualImg.className = 'loaded';
                            console.log('Image loaded successfully');
                        };
                        
                        visualImg.onerror = function() {
                            console.error('Failed to load generated image');
                            imgContainer.innerHTML = '<div class="placeholder-text">Failed to load image</div>';
                        };
                    } else {
                        imgContainer.innerHTML = '<div class="placeholder-text">No image generated</div>';
                    }
                    
                    document.getElementById('visual-prompt').textContent = data.responses.visual.detailed_prompt;
                    visualCard.classList.add('active');

                    // Creative Card
                    const creativeCard = document.getElementById('creative-card');
                    document.getElementById('creative-content').innerHTML = `<div style="white-space: pre-wrap;">${data.responses.creative.content}</div>`;
                    document.getElementById('creative-type').textContent = data.responses.creative.content_type;
                    creativeCard.classList.add('active');
                }
                
            } catch (error) {
                console.error('Error in sendQuery:', error);
                hideLoading();
                document.getElementById('rag-card').classList.add('active');
                document.getElementById('rag-content').innerHTML = `<span style="color: #DB4437;"><b>Error:</b> ${error.message}</span>`;
            } finally {
                toggleButton(false);
            }
        }
    </script>
</body>
</html>
"""


if __name__ == '__main__':
    print(f"\n🚢 Titanic Multi-Agent System (V4 - Real Imagen Integration)")
    print(f"📍 Project: {PROJECT_ID}")
    print(f"📍 Location: {LOCATION}")
    print(f"🔤 Embeddings: Local (all-MiniLM-L6-v2)")
    print(f"✨ Text Generation: Gemini 2.5 Flash")
    print(f"🎨 Image Generation: Imagen 4.0")
    print(f"\n🌐 Starting server on http://localhost:8080\n")
    app.run(debug=False, host='0.0.0.0', port=8080)
