# RAG AI Teaching Assistant

A Retrieval Augmented Generation (RAG) system designed to create intelligent teaching assistants from video content. This system processes educational videos, extracts text content, creates embeddings, and enables question-answering based on the video material.

## 🏗️ Architecture Overview

The RAG pipeline consists of 6 main steps:

1. **Videos to Text** - Converts video content to text using OpenAI Whisper
2. **Chunking** - Breaks down text into manageable chunks with timestamps
3. **Text to Vectors** - Creates embeddings using Ollama bge-m3 model
4. **Query to Vectors** - Converts user queries to vector representations
5. **RAG Setup** - Retrieves relevant chunks using cosine similarity
6. **Get Response from LLM** - Generates responses using local Llama3.2 model

## 🛠️ Technology Stack

- **Speech-to-Text**: OpenAI Whisper (large-v2 model)
- **Embeddings**: Ollama bge-m3 model via local API
- **Similarity**: Cosine similarity for vector comparison
- **LLM**: Llama3.2 (local via Ollama)
- **Storage**: Joblib for embedding persistence
- **Processing**: Pandas, NumPy, Scikit-learn

## 📁 Project Structure

```
Rag based AI/
├── Videos/           # Input video files
├── audios/           # Converted audio files
├── jsons/            # Transcribed text chunks
├── embeddings.joblib # Stored vector embeddings
├── video_to_mp3.py   # Video to audio conversion
├── speech_to_text.py # Whisper transcription
├── mp3_to_JSONS.py   # Audio to JSON conversion
├── preproccesed_JSONS.py # Embedding generation
├── process_incoming.py  # Query processing and LLM inference
└── whisper/          # Whisper model files
```

## 🚀 Setup Instructions

### Step 1: Prepare Video Content
Place all your educational video files in the `Videos/` folder.

### Step 2: Convert Videos to Audio
```bash
python video_to_mp3.py
```
This converts all video files to MP3 format and stores them in the `audios/` folder.

### Step 3: Transcribe Audio to Text
```bash
python speech_to_text.py
```
Uses OpenAI Whisper to transcribe audio files into text chunks with timestamps. Results are saved in the `jsons/` folder.

### Step 4: Generate Embeddings
```bash
python preproccesed_JSONS.py
```
- Creates embeddings for all text chunks using Ollama bge-m3
- Stores embeddings with metadata in `embeddings.joblib`
- Each chunk includes: timestamp, duration, text, video info, and embedding vector

### Step 5: Query and Response
```bash
python process_incoming.py
```
Interactive mode where you can:
- Ask questions about the video content
- System retrieves relevant chunks using cosine similarity
- Generates contextual responses using Llama3.2
- Provides video timestamps and guidance

## 🔧 Prerequisites

1. **Install Ollama** and ensure it's running on localhost:11434
2. **Pull required models**:
   ```bash
   ollama pull bge-m3
   ollama pull llama3.2
   ```
3. **Install Python dependencies**:
   ```bash
   pip install whisper pandas numpy scikit-learn requests joblib
   ```

## 📊 Data Format

Each processed chunk contains:
```python
{
    "start": 123.45,        # Start timestamp in seconds
    "end": 156.78,          # End timestamp in seconds
    "text": "Transcribed text",
    "chunk_id": 42,         # Unique identifier
    "embedding": [0.1, 0.2, ...],  # Vector embedding
    "title": "Video Title",
    "number": 3             # Video number in course
}
```

## 🎯 Usage Example

1. **Process your course videos** through steps 1-4
2. **Run the query interface**:
   ```bash
   python process_incoming.py
   ```
3. **Ask questions** like:
   - "What is RAG and how does it work?"
   - "Where can I learn about vector embeddings?"
   - "Show me the part about cosine similarity"

The system will provide detailed answers with specific video timestamps and guidance on where to find the relevant content.

## 🔍 Features

- **Multi-language support** via Whisper (configured for Hindi in current setup)
- **Efficient similarity search** using cosine similarity
- **Context-aware responses** with video references
- **Scalable architecture** for large video collections
- **Local processing** - no external API dependencies beyond Ollama

## 📝 Notes

- Ensure Ollama is running before processing queries
- The system skips empty or very short text chunks automatically
- Embeddings are cached for fast retrieval
- Responses include video timestamps for easy navigation