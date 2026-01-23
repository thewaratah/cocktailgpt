# 🧠 CocktailGPT Learning Agent

A **continuously learning AI agent** for cocktail knowledge, flavor science, and mixology. Unlike traditional chatbots, this agent learns from every interaction through feedback loops, conversation memory, and knowledge gap tracking.

## 🚀 What's New: From Chatbot to Learning Agent

### Before (Static RAG)
- ❌ No memory across sessions
- ❌ No feedback mechanism
- ❌ No learning from mistakes
- ❌ No analytics or improvement tracking
- ❌ Cloud-dependent (Supabase/Railway)

### Now (Learning Agent - Phase 1)
- ✅ **Conversation Memory**: Full session history with context retention
- ✅ **Feedback Loops**: Thumbs up/down, corrections, source ratings
- ✅ **Knowledge Gap Tracking**: Identifies what it doesn't know well
- ✅ **Analytics Dashboard**: Track learning progress and source quality
- ✅ **Local-First**: SQLite + local documents (no cloud dependencies)
- ✅ **Improvement Tracking**: Monitors response quality over time

## 📋 Architecture

```
┌─────────────────────────────────────────────────────┐
│                  Streamlit UI                       │
│  (Chat + Feedback Collection + Analytics)          │
└─────────────────┬───────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────────┐
│              FastAPI Backend                        │
│  • Conversation Management                          │
│  • RAG Pipeline (ChromaDB + OpenAI)                │
│  • Feedback Collection                              │
│  • Analytics Engine                                 │
└──────┬──────────────────────┬───────────────────────┘
       │                      │
       ▼                      ▼
┌─────────────┐      ┌──────────────────┐
│   SQLite    │      │    ChromaDB      │
│  Database   │      │  Vector Store    │
│             │      │                  │
│ • Messages  │      │ • Document       │
│ • Feedback  │      │   Embeddings     │
│ • Analytics │      │ • Semantic       │
│ • Gaps      │      │   Search         │
└─────────────┘      └──────────────────┘
```

## 🗄️ Database Schema

### Core Tables
- **conversations**: Session tracking with metadata
- **messages**: Full conversation history (user + assistant)
- **feedback**: User ratings, corrections, and flags
- **source_ratings**: Track which sources are helpful
- **analytics_events**: Usage patterns and events
- **knowledge_gaps**: Questions we couldn't answer well

## 🎯 Key Features

### 1. Conversation Memory
Every conversation is stored with full context:
- Session IDs for continuity
- Message history with sources
- Metadata (tokens, model, timestamps)
- Auto-generated conversation titles

### 2. Feedback Collection
Multiple feedback mechanisms:
- **Thumbs Up/Down**: Quick rating (1-5 scale)
- **Corrections**: Submit better answers
- **Source Ratings**: Mark sources as helpful/not helpful
- **Knowledge Gaps**: Auto-detect low-quality responses

### 3. Analytics Dashboard
Real-time learning insights:
- Total conversations and messages
- Average response ratings
- Top-performing sources
- Unresolved knowledge gaps
- Usage trends over time

### 4. Knowledge Gap Tracking
Automatically identifies learning opportunities:
- Low-rated responses flagged
- Questions without good answers tracked
- Priority scoring for important gaps
- Resolution tracking when improved

## 🛠️ Installation & Setup

### 1. Install Dependencies
```bash
pip install -r requirements_learning.txt
```

### 2. Configure Environment
Copy the learning environment template:
```bash
cp .env.learning .env
```

Edit `.env` and add your OpenAI API key:
```env
OPENAI_API_KEY=your-key-here
```

### 3. Add Documents
Place your knowledge base documents in the `documents/` folder:
```bash
mkdir -p documents
# Add PDFs, TXT, MD, or CSV files
cp /path/to/your/cocktail-books/*.pdf documents/
```

### 4. Ingest Documents
```bash
python ingest_local.py
```

To force re-ingestion:
```bash
python ingest_local.py --force
```

To see what's been ingested:
```bash
python ingest_local.py --list
python ingest_local.py --stats
```

### 5. Start the Agent
```bash
./start_learning_agent.sh
```

This starts:
- FastAPI backend on `http://localhost:8000`
- Streamlit UI on `http://localhost:8501`

## 📖 Usage

### Chat Interface
1. Open `http://localhost:8501`
2. Ask questions about cocktails
3. Review sources provided
4. **Provide feedback** to help the agent learn:
   - 👍 Thumbs up for good answers
   - 👎 Thumbs down for poor answers
   - ✏️ Submit corrections
   - ⭐ Rate individual sources

### Analytics Dashboard
Click "📊 Analytics" in the sidebar to view:
- **Learning metrics**: Response quality over time
- **Top sources**: Most helpful references
- **Knowledge gaps**: Areas needing improvement
- **Usage stats**: Conversation and message counts

### Conversation History
Access past conversations from the sidebar:
- Load previous sessions
- Continue interrupted conversations
- Review conversation context

## 🔧 API Endpoints

### Core RAG
- `POST /ask` - Ask a question (with conversation memory)
- `GET /health` - Health check

### Feedback & Learning
- `POST /feedback/rating` - Rate a response (1-5)
- `POST /feedback/correction` - Submit a correction
- `POST /feedback/source-rating` - Rate a source (-1, 0, 1)

### Conversation Management
- `GET /conversations` - List recent conversations
- `GET /conversations/{session_id}` - Get specific conversation

### Analytics
- `GET /analytics?days=7` - Get analytics summary
- `GET /learning/knowledge-gaps` - Get unresolved knowledge gaps
- `POST /learning/resolve-gap/{gap_id}` - Mark gap as resolved

### Document Management
- `POST /ingest/trigger?force=false` - Trigger manual ingestion
- `GET /ingest/sources` - List ingested sources
- `DELETE /ingest/source/{filename}` - Remove a source

## 📊 Example Analytics Queries

### Get Top Sources
```python
import requests
response = requests.get("http://localhost:8000/analytics?days=7")
data = response.json()
top_sources = data["top_sources"]
for source in top_sources:
    print(f"{source['source_name']}: {source['avg_rating']:.2f} avg rating")
```

### Get Knowledge Gaps
```python
response = requests.get("http://localhost:8000/learning/knowledge-gaps")
gaps = response.json()["knowledge_gaps"]
for gap in gaps:
    print(f"Priority {gap['priority']}: {gap['question']}")
```

## 🎓 Learning Workflow

### How the Agent Learns

1. **User asks a question**
   - Query stored in database
   - Vector search retrieves relevant chunks
   - Response generated with sources

2. **User provides feedback**
   - Ratings captured (thumbs up/down)
   - Low ratings trigger knowledge gap tracking
   - Corrections stored for future improvement

3. **Sources rated**
   - Helpful sources ranked higher
   - Unhelpful sources deprioritized
   - Stats inform future retrieval

4. **Analytics reviewed**
   - Knowledge gaps identified
   - Top sources highlighted
   - Improvement opportunities surfaced

5. **Knowledge base updated**
   - New documents added to `documents/`
   - Re-ingestion triggered
   - Gaps marked as resolved

## 🔮 Future Phases

### Phase 2: Active Learning (Planned)
- Auto-generate training data from high-quality conversations
- Scheduled document ingestion (watch folder)
- Webhook triggers for new content
- Fine-tuning on corrections
- Source re-ranking based on feedback

### Phase 3: Agent Reasoning (Planned)
- Multi-step question decomposition
- Tool use (web search, calculations, API calls)
- Self-reflection ("Do I know this well?")
- Proactive learning from patterns
- Context-aware responses with memory

## 🐛 Troubleshooting

### No results from queries
```bash
# Check collection count
curl http://localhost:8000/health

# Re-ingest documents
python ingest_local.py --force
```

### Database issues
```bash
# Reinitialize database
rm cocktailgpt.db
python -c "from database import db; print('Initialized')"
```

### API not starting
```bash
# Check logs
uvicorn api:app --reload --log-level debug
```

### Streamlit connection error
Make sure FastAPI is running first:
```bash
curl http://localhost:8000/health
```

## 📝 Development

### Database Migrations
The database auto-initializes on first run. To reset:
```bash
rm cocktailgpt.db
python -c "from database import db"
```

### Testing Feedback
```python
import requests

# Submit a rating
requests.post("http://localhost:8000/feedback/rating", json={
    "message_id": 1,
    "rating": 5
})

# Submit a correction
requests.post("http://localhost:8000/feedback/correction", json={
    "message_id": 1,
    "correction": "The correct ratio is 2:1:1, not 3:2:1",
    "reason": "Standard spec from IBA"
})
```

### Adding Custom Analytics
Extend `database.py` with custom queries:
```python
def get_custom_analytics(self):
    with self.get_connection() as conn:
        cursor = conn.cursor()
        # Your custom query
        return cursor.fetchall()
```

## 🤝 Contributing

This is a learning system that improves with use:
1. **Use it regularly** - More interactions = better learning
2. **Provide honest feedback** - Don't just thumbs up everything
3. **Submit corrections** - Help it learn the right answers
4. **Rate sources** - Improve retrieval quality
5. **Add documents** - Expand the knowledge base

## 📄 License

Same as original CocktailGPT project.

## 🙏 Acknowledgments

Built on:
- OpenAI GPT-4 for language understanding
- ChromaDB for vector storage
- FastAPI for the backend
- Streamlit for the UI
- SQLite for conversation memory

---

**Remember**: This agent learns from every interaction. The more you use it and provide feedback, the smarter it becomes! 🚀
