#!/bin/bash
# CocktailGPT Learning Agent Startup Script

echo "🧠 Starting CocktailGPT Learning Agent..."
echo ""

# Check for documents
if [ ! -d "./documents" ]; then
    echo "📁 Creating documents directory..."
    mkdir -p ./documents
fi

DOC_COUNT=$(find ./documents -type f \( -name "*.pdf" -o -name "*.txt" -o -name "*.md" -o -name "*.csv" \) | wc -l)
echo "📚 Found $DOC_COUNT documents in ./documents/"

if [ $DOC_COUNT -eq 0 ]; then
    echo ""
    echo "⚠️  No documents found!"
    echo "💡 Add PDF, TXT, MD, or CSV files to the ./documents/ directory"
    echo "   Then run: python ingest_local.py"
    echo ""
fi

# Check database
if [ ! -f "./cocktailgpt.db" ]; then
    echo "🗄️  Initializing database..."
    python -c "from database import db; print('✅ Database initialized')"
fi

# Load environment
if [ -f ".env.learning" ]; then
    export $(cat .env.learning | grep -v '^#' | xargs)
    echo "✅ Loaded .env.learning"
elif [ -f ".env" ]; then
    export $(cat .env | grep -v '^#' | xargs)
    echo "✅ Loaded .env"
fi

echo ""
echo "🚀 Starting services..."
echo ""

# Start FastAPI in background
echo "Starting FastAPI backend on http://localhost:8000"
uvicorn api:app --host 0.0.0.0 --port 8000 --reload &
API_PID=$!

# Wait a bit for API to start
sleep 3

# Start Streamlit
echo "Starting Streamlit UI on http://localhost:8501"
streamlit run streamlit_ui_learning.py --server.port 8501

# Cleanup on exit
trap "kill $API_PID" EXIT
