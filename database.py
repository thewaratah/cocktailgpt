"""
Database layer for CocktailGPT learning system.
Uses SQLite for local-first storage with conversation memory and feedback loops.
"""
import sqlite3
import json
import os
from datetime import datetime
from typing import List, Dict, Any, Optional
from contextlib import contextmanager

DB_PATH = os.getenv("DB_PATH", "./cocktailgpt.db")


class Database:
    """SQLite database manager for conversation memory and learning."""

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self.init_db()

    @contextmanager
    def get_connection(self):
        """Context manager for database connections."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row  # Return rows as dicts
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            raise e
        finally:
            conn.close()

    def init_db(self):
        """Initialize database schema."""
        with self.get_connection() as conn:
            cursor = conn.cursor()

            # Conversations table - tracks each session
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT UNIQUE NOT NULL,
                    user_id TEXT,
                    started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    ended_at TIMESTAMP,
                    message_count INTEGER DEFAULT 0,
                    title TEXT,
                    metadata TEXT  -- JSON for flexible data
                )
            """)

            # Messages table - stores all conversation messages
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id INTEGER NOT NULL,
                    role TEXT NOT NULL,  -- 'user' or 'assistant'
                    content TEXT NOT NULL,
                    sources TEXT,  -- JSON array of sources used
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    metadata TEXT,  -- JSON for model, tokens, etc.
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id)
                )
            """)

            # Feedback table - user ratings and corrections
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    message_id INTEGER NOT NULL,
                    feedback_type TEXT NOT NULL,  -- 'rating', 'correction', 'flag'
                    rating INTEGER,  -- 1 (thumbs down) to 5 (thumbs up)
                    correction_text TEXT,
                    reason TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    metadata TEXT,
                    FOREIGN KEY (message_id) REFERENCES messages(id)
                )
            """)

            # Source ratings - track which sources are useful
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS source_ratings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    message_id INTEGER NOT NULL,
                    source_name TEXT NOT NULL,
                    chunk_id INTEGER,
                    rating INTEGER NOT NULL,  -- -1 (not helpful) to 1 (helpful)
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (message_id) REFERENCES messages(id)
                )
            """)

            # Analytics events - track usage patterns and learning opportunities
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS analytics_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,  -- 'query', 'no_results', 'error', 'learning_opportunity'
                    event_data TEXT NOT NULL,  -- JSON
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Knowledge gaps - track questions we couldn't answer well
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS knowledge_gaps (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    question TEXT NOT NULL,
                    attempted_sources TEXT,  -- JSON
                    user_feedback TEXT,
                    priority INTEGER DEFAULT 1,  -- Higher = more important to learn
                    resolved BOOLEAN DEFAULT FALSE,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    resolved_at TIMESTAMP
                )
            """)

            # Create indexes for performance
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_feedback_message ON feedback(message_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_source_ratings_message ON source_ratings(message_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_analytics_type ON analytics_events(event_type)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_knowledge_gaps_resolved ON knowledge_gaps(resolved)")

    # ========== Conversation Management ==========

    def create_conversation(self, session_id: str, user_id: str = None, metadata: Dict = None) -> int:
        """Create a new conversation session."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO conversations (session_id, user_id, metadata)
                VALUES (?, ?, ?)
            """, (session_id, user_id, json.dumps(metadata or {})))
            return cursor.lastrowid

    def get_conversation(self, session_id: str) -> Optional[Dict]:
        """Get conversation by session ID."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM conversations WHERE session_id = ?", (session_id,))
            row = cursor.fetchone()
            return dict(row) if row else None

    def get_or_create_conversation(self, session_id: str, user_id: str = None) -> int:
        """Get existing conversation or create new one."""
        conv = self.get_conversation(session_id)
        if conv:
            return conv['id']
        return self.create_conversation(session_id, user_id)

    def update_conversation_title(self, session_id: str, title: str):
        """Auto-generate or update conversation title."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE conversations
                SET title = ?
                WHERE session_id = ?
            """, (title, session_id))

    def end_conversation(self, session_id: str):
        """Mark conversation as ended."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE conversations
                SET ended_at = CURRENT_TIMESTAMP
                WHERE session_id = ?
            """, (session_id,))

    def list_conversations(self, user_id: str = None, limit: int = 50) -> List[Dict]:
        """List recent conversations."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            if user_id:
                cursor.execute("""
                    SELECT * FROM conversations
                    WHERE user_id = ?
                    ORDER BY started_at DESC
                    LIMIT ?
                """, (user_id, limit))
            else:
                cursor.execute("""
                    SELECT * FROM conversations
                    ORDER BY started_at DESC
                    LIMIT ?
                """, (limit,))
            return [dict(row) for row in cursor.fetchall()]

    # ========== Message Management ==========

    def add_message(self, conversation_id: int, role: str, content: str,
                   sources: List[str] = None, metadata: Dict = None) -> int:
        """Add a message to a conversation."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO messages (conversation_id, role, content, sources, metadata)
                VALUES (?, ?, ?, ?, ?)
            """, (
                conversation_id,
                role,
                content,
                json.dumps(sources or []),
                json.dumps(metadata or {})
            ))

            # Update conversation message count
            cursor.execute("""
                UPDATE conversations
                SET message_count = message_count + 1
                WHERE id = ?
            """, (conversation_id,))

            return cursor.lastrowid

    def get_conversation_messages(self, conversation_id: int) -> List[Dict]:
        """Get all messages for a conversation."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM messages
                WHERE conversation_id = ?
                ORDER BY created_at ASC
            """, (conversation_id,))
            messages = []
            for row in cursor.fetchall():
                msg = dict(row)
                msg['sources'] = json.loads(msg['sources']) if msg['sources'] else []
                msg['metadata'] = json.loads(msg['metadata']) if msg['metadata'] else {}
                messages.append(msg)
            return messages

    def get_conversation_history(self, session_id: str) -> List[Dict[str, str]]:
        """Get conversation history in OpenAI format."""
        conv = self.get_conversation(session_id)
        if not conv:
            return []

        messages = self.get_conversation_messages(conv['id'])
        return [
            {"role": msg['role'], "content": msg['content']}
            for msg in messages
        ]

    # ========== Feedback Management ==========

    def add_feedback(self, message_id: int, feedback_type: str,
                    rating: int = None, correction_text: str = None,
                    reason: str = None, metadata: Dict = None) -> int:
        """Add user feedback on a message."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO feedback (message_id, feedback_type, rating, correction_text, reason, metadata)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (message_id, feedback_type, rating, correction_text, reason, json.dumps(metadata or {})))
            return cursor.lastrowid

    def get_message_feedback(self, message_id: int) -> List[Dict]:
        """Get all feedback for a message."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM feedback WHERE message_id = ?", (message_id,))
            return [dict(row) for row in cursor.fetchall()]

    def get_low_rated_messages(self, min_rating: int = 2, limit: int = 100) -> List[Dict]:
        """Get messages with low ratings for improvement."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT m.*, f.rating, f.correction_text, f.reason
                FROM messages m
                JOIN feedback f ON m.id = f.message_id
                WHERE f.feedback_type = 'rating' AND f.rating <= ?
                ORDER BY f.created_at DESC
                LIMIT ?
            """, (min_rating, limit))
            return [dict(row) for row in cursor.fetchall()]

    # ========== Source Rating Management ==========

    def add_source_rating(self, message_id: int, source_name: str,
                         rating: int, chunk_id: int = None) -> int:
        """Rate a source's helpfulness."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO source_ratings (message_id, source_name, chunk_id, rating)
                VALUES (?, ?, ?, ?)
            """, (message_id, source_name, chunk_id, rating))
            return cursor.lastrowid

    def get_source_stats(self, source_name: str) -> Dict:
        """Get aggregated stats for a source."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT
                    COUNT(*) as total_ratings,
                    AVG(rating) as avg_rating,
                    SUM(CASE WHEN rating = 1 THEN 1 ELSE 0 END) as helpful_count,
                    SUM(CASE WHEN rating = -1 THEN 1 ELSE 0 END) as not_helpful_count
                FROM source_ratings
                WHERE source_name = ?
            """, (source_name,))
            row = cursor.fetchone()
            return dict(row) if row else {}

    def get_top_sources(self, limit: int = 10) -> List[Dict]:
        """Get most helpful sources."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT
                    source_name,
                    COUNT(*) as usage_count,
                    AVG(rating) as avg_rating,
                    SUM(CASE WHEN rating = 1 THEN 1 ELSE 0 END) as helpful_count
                FROM source_ratings
                GROUP BY source_name
                HAVING COUNT(*) >= 3  -- Minimum 3 ratings
                ORDER BY avg_rating DESC, usage_count DESC
                LIMIT ?
            """, (limit,))
            return [dict(row) for row in cursor.fetchall()]

    # ========== Analytics ==========

    def log_event(self, event_type: str, event_data: Dict):
        """Log an analytics event."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO analytics_events (event_type, event_data)
                VALUES (?, ?)
            """, (event_type, json.dumps(event_data)))

    def get_analytics_summary(self, days: int = 7) -> Dict:
        """Get analytics summary for the last N days."""
        with self.get_connection() as conn:
            cursor = conn.cursor()

            # Total conversations
            cursor.execute("""
                SELECT COUNT(*) as total FROM conversations
                WHERE started_at >= datetime('now', '-' || ? || ' days')
            """, (days,))
            total_conversations = cursor.fetchone()['total']

            # Total messages
            cursor.execute("""
                SELECT COUNT(*) as total FROM messages
                WHERE created_at >= datetime('now', '-' || ? || ' days')
            """, (days,))
            total_messages = cursor.fetchone()['total']

            # Feedback stats
            cursor.execute("""
                SELECT
                    AVG(rating) as avg_rating,
                    COUNT(*) as total_feedback
                FROM feedback
                WHERE feedback_type = 'rating'
                AND created_at >= datetime('now', '-' || ? || ' days')
            """, (days,))
            feedback_row = cursor.fetchone()

            # Knowledge gaps
            cursor.execute("""
                SELECT COUNT(*) as total FROM knowledge_gaps
                WHERE resolved = FALSE
            """)
            unresolved_gaps = cursor.fetchone()['total']

            return {
                'period_days': days,
                'total_conversations': total_conversations,
                'total_messages': total_messages,
                'avg_rating': feedback_row['avg_rating'] if feedback_row['avg_rating'] else None,
                'total_feedback': feedback_row['total_feedback'],
                'unresolved_knowledge_gaps': unresolved_gaps
            }

    # ========== Knowledge Gap Tracking ==========

    def add_knowledge_gap(self, question: str, attempted_sources: List[str] = None,
                         user_feedback: str = None, priority: int = 1) -> int:
        """Track a question we couldn't answer well."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO knowledge_gaps (question, attempted_sources, user_feedback, priority)
                VALUES (?, ?, ?, ?)
            """, (question, json.dumps(attempted_sources or []), user_feedback, priority))
            return cursor.lastrowid

    def get_knowledge_gaps(self, resolved: bool = False, limit: int = 50) -> List[Dict]:
        """Get knowledge gaps to address."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM knowledge_gaps
                WHERE resolved = ?
                ORDER BY priority DESC, created_at DESC
                LIMIT ?
            """, (resolved, limit))
            gaps = []
            for row in cursor.fetchall():
                gap = dict(row)
                gap['attempted_sources'] = json.loads(gap['attempted_sources']) if gap['attempted_sources'] else []
                gaps.append(gap)
            return gaps

    def resolve_knowledge_gap(self, gap_id: int):
        """Mark a knowledge gap as resolved."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE knowledge_gaps
                SET resolved = TRUE, resolved_at = CURRENT_TIMESTAMP
                WHERE id = ?
            """, (gap_id,))


# Singleton instance
db = Database()
