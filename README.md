
# 🤖 RAG Assistant — AI Document Assistant

An AI-powered **Research and Document Assistant** built using **Python, Streamlit, LangChain, FAISS, Hugging Face Embeddings, and Groq LLMs**.

RAG Assistant allows users to upload and interact with multiple documents, ask questions using text or voice, perform web research, generate AI-powered document analysis reports, manage private conversations, open websites through voice/chat commands, and generate images using natural-language prompts.

---

## ✨ Features

### 📄 1. Multi-Format Document Upload

- Upload and process multiple documents.
- Supports up to 10 files at a time.
- Supports:
  - PDF
  - DOC
  - DOCX
  - TXT
  - CSV
  - XLS
  - XLSX
  - PPTX
- Automatic text extraction.
- Excel worksheet-level extraction.
- PowerPoint slide-level extraction.

### 🧠 2. Retrieval-Augmented Generation (RAG)

- Retrieval-Augmented Generation architecture.
- Automatic document text extraction.
- Intelligent text chunking.
- Hugging Face sentence-transformer embeddings.
- FAISS vector database.
- Semantic similarity-based retrieval.
- Context-aware answers using Groq LLM.
- Answers grounded in uploaded document content.

### 🔎 3. Intelligent Query Processing

- Searches uploaded documents using FAISS.
- Retrieves relevant document chunks.
- Generates context-aware answers using Groq.
- Uses web search when required information is unavailable in uploaded documents.
- Supports document-based and web-based question answering.

### 🌐 4. Web Search & Research

- Web search using Tavily, DuckDuckGo/DDGS, and Wikipedia fallback.
- Research current and general information.
- Searches the web when required information is unavailable in uploaded documents.
- Uses retrieved web information as context for AI-generated responses.
- Provides web-based research responses alongside document-based answers.

### 📚 5. Source-Aware Answers

- Displays sources used to generate answers.
- Provides relevant document references:
  - File name
  - Page number
  - Slide number
  - Excel sheet
- Helps users verify AI-generated responses against original documents.

### 📊 6. AI-Powered Document Analysis

Automatically analyzes different types of documents:

- Research Papers
- Resumes / CVs
- Project Reports
- Technical Documentation
- Datasets
- Excel / CSV Files
- Presentations
- Legal Documents
- Business Documents
- Academic Notes
- Certificates
- User Manuals
- General Documents

Features include:

- Automatic document classification.
- AI-powered summarization.
- Key information extraction.
- Structured analysis reports.
- Document-specific analysis.
- Downloadable analysis reports.
- Chunk-based analysis for larger documents.

### 💬 7. Chat & Conversation Management

- Create new conversations.
- Persistent chat history.
- Continue previous conversations.
- User-specific conversations.
- Recent chat management.
- Delete conversations.
- Clear chat history.
- Persistent conversation storage.
- Conversation export.

### 🔐 8. User Authentication & Session Management

- User registration.
- User login/logout.
- Gmail-based email validation.
- Name validation.
- Strong password validation.
- Duplicate email prevention.
- PBKDF2-SHA256 password hashing.
- Unique random password salts.
- Secure random session tokens.
- Persistent login sessions.
- Session validation.
- Session expiration.
- Logout from all devices.
- Expired session cleanup.

### 🎙️ 9. Voice Assistant

- Voice-based interaction.
- Speech-to-text using Faster-Whisper.
- Voice-based document questions.
- Voice-based web research.
- Voice command recognition.
- Noise calibration.
- Voice Activity Detection (VAD).
- Speech recognition hallucination filtering.
- Fuzzy command matching using RapidFuzz.
- Supports website and application opening commands.

Example commands:

```text
Open YouTube
Open Google
Open Gmail
Open GitHub
Open LinkedIn
Open Naukri
Open ChatGPT
```

### 🌐 10. Website & Application Launcher

Users can open supported websites directly through voice or chat commands.

Examples:

```text
Open YouTube
Open Google
Open Gmail
Open GitHub
Open LinkedIn
Open Naukri
Open ChatGPT
```

### 🔊 11. Text-to-Speech

- Converts AI responses into speech.
- Supports pyttsx3.
- Supports Edge TTS.
- Cleans Markdown content before speech generation.
- Provides voice interaction after AI processing.

### 🖼️ 12. AI Image Generation

- Generate images from text prompts.
- OpenAI Image Generation API integration.
- Supports `gpt-image-1`.
- Converts natural-language descriptions into generated visuals.

### ⚡ 13. Performance & Reliability

- Streamlit caching for expensive resources.
- Cached LLM initialization.
- Cached embedding models.
- Persistent FAISS vector database.
- Response-time tracking.
- API rate-limit handling.
- Retry handling for temporary failures.
- Short rate-limit cooldown handling.
- Optional fallback model configuration.
- User-friendly error handling.
- Relevance filtering for retrieved content.

### 🔒 14. Privacy & Data Isolation

- User-specific authentication.
- User-specific conversations.
- Session-based access control.
- Passwords are never stored in plain text.
- PBKDF2-SHA256 password hashing.
- Sensitive API credentials stored through environment variables.
- `.env` support for API credentials.
- Separate conversation storage for users.

---

## 🏗️ Application Architecture

```text
                     User
                      |
              +-------+-------+
              |               |
             Chat            Voice
              |               |
              +-------+-------+
                      |
                Query Processing
                      |
                  RAG Engine
                      |
             +--------+--------+
             |                 |
        Document Search    Web Search
             |                 |
             +--------+--------+
                      |
                   Groq LLM
                      |
               AI Generated Answer
                      |
               Sources / References
```

---

## 🧠 RAG Pipeline

```text
Upload Documents
       |
Document Loading
       |
Text Extraction
       |
Text Chunking
       |
Hugging Face Embeddings
       |
FAISS Vector Database
       |
User Question
       |
Semantic Retrieval
       |
Relevant Context
       |
Groq LLM
       |
Grounded AI Answer
       |
Source References
```

---

## 🎙️ Voice Assistant Pipeline

```text
Microphone
    |
Noise Calibration
    |
Voice Activity Detection
    |
Faster-Whisper
    |
Speech to Text
    |
Query / Command Detection
    |
+----------------+----------------+
|                |                |
RAG Query     Web Search     Website Command
|                |                |
+----------------+----------------+
                 |
             AI Response
                 |
            Text-to-Speech
```

---

## 🧰 Technology Stack

### Programming & UI
- Python
- Streamlit

### AI & LLM
- Groq API
- LangChain
- Hugging Face Sentence Transformers
- OpenAI Image Generation API

### RAG & Search
- FAISS
- DuckDuckGo / DDGS
- Tavily Search
- Wikipedia
- LangChain Document Processing

### Voice
- Faster-Whisper
- RapidFuzz
- SoundDevice
- Voice Activity Detection

### Text-to-Speech
- Edge TTS
- pyttsx3

### Authentication & Storage
- SQLite
- PBKDF2-SHA256
- Secure Session Tokens
- JSON-based conversation storage

### Document Processing
- PyPDF
- python-docx
- Pandas
- OpenPyXL
- python-pptx
- LibreOffice (for legacy DOC conversion)

### Configuration
- python-dotenv

---

## 📁 Project Structure

```text
RAG Assistant/
│
├── app.py                      # Main Streamlit application
│
├── auth.py                     # Authentication and session logic
├── auth_ui.py                  # Login and signup UI
├── session_state.py            # Streamlit session-state helpers
│
├── chat_manager.py             # Chat history management
├── share_utils.py              # Sharing/export utilities
│
├── ingest.py                   # Document loading and preprocessing
├── rag.py                      # RAG functionality
├── rag_engine.py               # Retrieval and generation pipeline
├── qa_handler.py               # Question-answering orchestration
│
├── analysis_report.py           # Document analysis/report generation
│
├── voice_assistant.py           # Voice assistant functionality
├── tts.py                       # Text-to-speech utilities
│
├── image_generator.py           # AI image generation
│
├── conversations/               # Per-user conversation data
├── vectorstore/                 # FAISS vector database
├── users.db                     # SQLite authentication database
│
├── requirements.txt              # Python dependencies
├── .env                          # API credentials (not committed)
├── .gitignore                    # Git ignored files
└── README.md
```

---

## 🚀 Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/azamshahwaz/YOUR_REPOSITORY.git

cd YOUR_REPOSITORY
```

Replace `YOUR_REPOSITORY` with your actual GitHub repository name.

### 2. Create a Virtual Environment

**Windows**

```bash
python -m venv rag_env
rag_env\Scripts\activate
```

**Linux / macOS**

```bash
python3 -m venv rag_env
source rag_env/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

For legacy `.doc` file conversion, install LibreOffice and ensure the `soffice` command is available in PATH.

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key

GROQ_MODEL=openai/gpt-oss-120b

GROQ_FALLBACK_MODEL=

OPENAI_API_KEY=your_openai_api_key

TAVILY_API_KEY=your_tavily_api_key
```

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | Required for Groq LLM |
| `GROQ_MODEL` | Primary Groq model |
| `GROQ_FALLBACK_MODEL` | Optional fallback model |
| `OPENAI_API_KEY` | Required for AI image generation |
| `TAVILY_API_KEY` | Optional, for Tavily web search |

The fallback model must be available to your Groq account.

If Tavily is not configured, the application can use its other available search providers.

> Never commit `.env` or API keys to GitHub.

### 5. Run the Application

```bash
streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

---

## 💡 Example Usage

### 📄 Ask Questions About Documents

Upload a document and ask:

```text
Summarize this document.
```

```text
What methodology was used?
```

```text
What are the key findings?
```

```text
Explain this document in simple terms.
```

### 🌐 Perform Web Research

Ask questions such as:

```text
What are the latest developments in this technology?
```

```text
Explain the latest advancements in Generative AI.
```

If the required information is not available in uploaded documents, the assistant can use web search.

### 🎙️ Use Voice Commands

```text
Open YouTube
Open Google
Open Gmail
Open GitHub
Open LinkedIn
Open Naukri
```

You can also ask document and research questions through voice.

### 💬 Use Chat Commands

```text
Open YouTube
Open GitHub
Open Gmail
```

The assistant detects the command and opens the requested website.

---

## 📊 Document Analysis Workflow

```text
Upload Document
       |
Document Classification
       |
Content Extraction
       |
Chunking
       |
Individual Section Analysis
       |
Summary Aggregation
       |
Structured Analysis Report
       |
Download Report
```

The analysis pipeline uses Groq LLMs to classify documents, analyze content, and generate structured reports.

---

## 🔐 Authentication & Data Storage

The application uses SQLite for authentication and local storage.

### User Database

```text
users.db
```

Stores:
- User accounts
- Hashed passwords
- Authentication/session information

### Conversation Storage

```text
conversations/
```

Stores user-specific conversation history.

Example:

```text
conversations/
│
├── user1/
│   ├── conversation_1.json
│   └── conversation_2.json
│
└── user2/
    └── conversation_1.json
```

---

## 🛡️ Security

The authentication system includes:

- PBKDF2-SHA256 password hashing.
- Unique password salts.
- Secure random session tokens.
- Password validation.
- Email validation.
- Session expiration.
- User-specific conversation storage.
- Environment-based API credentials.

For production deployment, additional security measures such as HTTPS, secure cookie configuration, CSRF protection, centralized secret management, and production-grade authentication should be implemented.

---

## 📤 Conversation Export

Users can export their conversations for offline use.

Supported export formats:

- PDF
- TXT

This allows users to save important research discussions and AI-generated responses.

---

## ⚙️ Groq LLM & API Reliability

The application uses Groq-hosted LLMs through LangChain's `ChatGroq` integration.

### Model Configuration

- Primary model: `openai/gpt-oss-120b` (default).
- Optional fallback model: Configurable through environment variables.
- Separate fast and strong LLM configurations.
- Configurable output token limits.

### API Reliability

- Handles Groq API rate-limit errors.
- Retries temporary network/server errors.
- Supports short rate-limit cooldown handling.
- Avoids repeated retries when daily quota is exhausted.
- Optional fallback model support.

**Important:** Groq rate limits can depend on requests per minute, tokens per minute, requests per day, and tokens per day. Retry handling does not guarantee that an exhausted daily quota can be bypassed.

---

## 🗃️ FAISS Vector Store

FAISS is used for efficient semantic similarity search.

The process:

```text
Documents
    |
Chunks
    |
Embeddings
    |
FAISS Index
    |
Similarity Search
    |
Relevant Context
```

This enables the assistant to retrieve relevant document content before generating an answer.

---

## 🧪 Troubleshooting

### 1. Missing Groq API Key

Make sure your `.env` file contains:

```env
GROQ_API_KEY=your_groq_api_key
```

Restart Streamlit after modifying `.env`.

### 2. Groq API Rate Limit

If the application displays a rate-limit error:

1. Check your Groq account usage.
2. Verify whether RPM, TPM, RPD, or TPD has been exceeded.
3. Wait for the applicable cooldown or quota reset.
4. Check whether the configured fallback model is available.
5. Reduce unnecessary prompt context and output tokens if needed.

Useful resources:

- [Groq Console](https://console.groq.com/)
- [Groq Usage](https://console.groq.com/usage)
- [Groq Rate Limits Documentation](https://console.groq.com/docs/rate-limits)

### 3. Missing OpenAI API Key

For image generation, configure:

```env
OPENAI_API_KEY=your_openai_api_key
```

### 4. Dependency Issues

Make sure the virtual environment is activated:

```bash
rag_env\Scripts\activate
```

Then reinstall dependencies:

```bash
pip install -r requirements.txt
```

### 5. Voice Assistant Issues

Ensure the required voice dependencies are installed:

```bash
pip install faster-whisper rapidfuzz sounddevice
```

Additional system-level audio dependencies may be required depending on the operating system.

### 6. FAISS / Vector Store Issues

If document retrieval is not working:

1. Restart the application.
2. Re-upload the documents.
3. Rebuild the vector store if required.
4. Check that the embedding dependencies are installed correctly.

### 7. DOC File Conversion Issues

Legacy `.doc` files require LibreOffice.

Make sure LibreOffice is installed and the `soffice` command is available in PATH.

---

## 🔮 Future Development

A separate backend architecture is also being developed to evolve this Streamlit application into a more scalable system.

### Planned Architecture

```text
Frontend
   |
FastAPI Backend
   |
PostgreSQL
   |
pgvector
   |
RAG / AI Services
```

Potential improvements include:

- FastAPI backend.
- PostgreSQL database.
- SQLAlchemy.
- Alembic migrations.
- pgvector-based vector search.
- Dedicated frontend.
- Production-grade authentication.
- Scalable deployment.
- Improved document processing.
- Advanced retrieval and reranking.
- Better LLM fallback strategies.
- Improved API usage monitoring.

---

## 📌 Project Highlights

```text
✓ Multi-format document processing
✓ Multi-document RAG
✓ Semantic document search
✓ Document-grounded question answering
✓ Web research
✓ Intelligent document-to-web fallback
✓ Source-aware answers
✓ AI document analysis
✓ Automatic document classification
✓ Structured analysis reports
✓ Persistent private chat history
✓ PDF/TXT conversation export
✓ Secure authentication
✓ Voice-based question answering
✓ Voice command support
✓ Website launcher through voice and chat
✓ Text-to-speech
✓ AI image generation
✓ FAISS vector search
✓ Hugging Face embeddings
✓ Groq LLM integration
✓ API rate-limit handling
✓ Optional fallback model configuration
```

---

## 👨‍💻 Author

**Shahwaz Azam**

- GitHub: https://github.com/azamshahwaz
- LinkedIn: https://www.linkedin.com/in/shahwaz-azam

---

**Built with Python, Streamlit, LangChain, FAISS, Hugging Face, and Groq.**
