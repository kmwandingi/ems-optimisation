"""
Database module for EMS Scheduler participant tracking and interaction logging.
Uses DuckDB for concurrent access and real-time updates.
"""

import duckdb
import json
import os
import threading
from datetime import datetime
from typing import Dict, List, Optional, Any
from contextlib import contextmanager
import logging

# Thread-safe database connection
_db_lock = threading.Lock()
_db_path = "web/ems_study_data.db"

def get_db_path() -> str:
    """Get the database file path, creating directory if needed."""
    os.makedirs(os.path.dirname(_db_path), exist_ok=True)
    return _db_path

@contextmanager
def get_db_connection():
    """Thread-safe database connection context manager."""
    with _db_lock:
        conn = duckdb.connect(get_db_path())
        try:
            yield conn
        finally:
            conn.close()

def init_database():
    """Initialize database tables if they don't exist."""
    with get_db_connection() as conn:
        # Participants table - tracks each unique participant
        conn.execute("""
            CREATE TABLE IF NOT EXISTS participants (
                participant_id VARCHAR PRIMARY KEY,
                condition VARCHAR NOT NULL,
                first_access TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_access TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                total_sessions INTEGER DEFAULT 1,
                ip_address VARCHAR,
                user_agent TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Sessions table - tracks each app session
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id VARCHAR PRIMARY KEY,
                participant_id VARCHAR NOT NULL,
                start_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                end_time TIMESTAMP,
                ip_address VARCHAR,
                user_agent TEXT,
                scenario VARCHAR,
                onboarding_completed BOOLEAN DEFAULT FALSE,
                days_completed INTEGER DEFAULT 0,
                session_data TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (participant_id) REFERENCES participants(participant_id)
            )
        """)
        
        # Add session_data column if it doesn't exist (for existing databases)
        try:
            conn.execute("ALTER TABLE sessions ADD COLUMN session_data TEXT")
        except:
            pass  # Column already exists
        
        try:
            conn.execute("ALTER TABLE sessions ADD COLUMN created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP")
        except:
            pass  # Column already exists
            
        try:
            conn.execute("ALTER TABLE sessions ADD COLUMN updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP")
        except:
            pass  # Column already exists
        
        # Interactions table - tracks all user interactions
        conn.execute("""
            CREATE TABLE IF NOT EXISTS interactions (
                id INTEGER PRIMARY KEY,
                participant_id VARCHAR NOT NULL,
                session_id VARCHAR NOT NULL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                event_type VARCHAR NOT NULL,
                event_data JSON,
                day_number INTEGER,
                device_name VARCHAR,
                FOREIGN KEY (participant_id) REFERENCES participants(participant_id),
                FOREIGN KEY (session_id) REFERENCES sessions(session_id)
            )
        """)
        
        # Daily submissions table - tracks completed days
        conn.execute("""
            CREATE TABLE IF NOT EXISTS daily_submissions (
                id INTEGER PRIMARY KEY,
                participant_id VARCHAR NOT NULL,
                session_id VARCHAR NOT NULL,
                day_number INTEGER NOT NULL,
                submission_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                scenario VARCHAR,
                schedule_data JSON,
                actual_usage_data JSON,
                adherence_score REAL,
                cost_savings REAL,
                FOREIGN KEY (participant_id) REFERENCES participants(participant_id),
                FOREIGN KEY (session_id) REFERENCES sessions(session_id),
                UNIQUE(participant_id, day_number)
            )
        """)

def register_participant(participant_id: str, condition: str, ip_address: str = None, user_agent: str = None) -> bool:
    """Register a new participant or update existing one."""
    try:
        with get_db_connection() as conn:
            # Check if participant exists
            existing = conn.execute(
                "SELECT participant_id, total_sessions FROM participants WHERE participant_id = ?",
                [participant_id]
            ).fetchone()
            
            if existing:
                # Update existing participant
                conn.execute("""
                    UPDATE participants 
                    SET last_access = CURRENT_TIMESTAMP, 
                        total_sessions = total_sessions + 1,
                        ip_address = COALESCE(?, ip_address),
                        user_agent = COALESCE(?, user_agent)
                    WHERE participant_id = ?
                """, [ip_address, user_agent, participant_id])
            else:
                # Insert new participant
                conn.execute("""
                    INSERT INTO participants (participant_id, condition, ip_address, user_agent)
                    VALUES (?, ?, ?, ?)
                """, [participant_id, condition, ip_address, user_agent])
            
            conn.commit()
            return True
    except Exception as e:
        logging.error(f"Error registering participant {participant_id}: {e}")
        return False

def start_session(participant_id: str, session_id: str, ip_address: str = None, user_agent: str = None) -> bool:
    """Start a new session for a participant."""
    try:
        with get_db_connection() as conn:
            conn.execute("""
                INSERT INTO sessions (session_id, participant_id, ip_address, user_agent)
                VALUES (?, ?, ?, ?)
            """, [session_id, participant_id, ip_address, user_agent])
            conn.commit()
            return True
    except Exception as e:
        logging.error(f"Error starting session {session_id}: {e}")
        return False

def update_session(session_id: str, **kwargs) -> bool:
    """Update session data."""
    try:
        with get_db_connection() as conn:
            updates = []
            values = []
            
            for key, value in kwargs.items():
                if key in ['scenario', 'onboarding_completed', 'days_completed', 'end_time']:
                    updates.append(f"{key} = ?")
                    values.append(value)
            
            if updates:
                values.append(session_id)
                conn.execute(f"""
                    UPDATE sessions SET {', '.join(updates)}
                    WHERE session_id = ?
                """, values)
                conn.commit()
            return True
    except Exception as e:
        logging.error(f"Error updating session {session_id}: {e}")
        return False

def log_interaction(participant_id: str, session_id: str, event_type: str, 
                   event_data: Dict[str, Any] = None, day_number: int = None, 
                   device_name: str = None) -> bool:
    """Log a user interaction."""
    try:
        with get_db_connection() as conn:
            # Get next ID manually since DuckDB doesn't support AUTOINCREMENT
            result = conn.execute("SELECT COALESCE(MAX(id), 0) + 1 FROM interactions").fetchone()
            next_id = result[0] if result else 1
            
            conn.execute("""
                INSERT INTO interactions 
                (id, participant_id, session_id, event_type, event_data, day_number, device_name)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, [
                next_id, participant_id, session_id, event_type, 
                json.dumps(event_data) if event_data else None,
                day_number, device_name
            ])
            conn.commit()
            return True
    except Exception as e:
        logging.error(f"Error logging interaction: {e}")
        return False

def submit_daily_data(participant_id: str, session_id: str, day_number: int,
                     scenario: str, schedule_data: Dict, actual_usage_data: Dict,
                     adherence_score: float, cost_savings: float) -> bool:
    """Submit daily completion data."""
    try:
        with get_db_connection() as conn:
            # Get next ID manually since DuckDB doesn't support AUTOINCREMENT
            result = conn.execute("SELECT COALESCE(MAX(id), 0) + 1 FROM daily_submissions").fetchone()
            next_id = result[0] if result else 1
            
            # Check if record exists for this participant and day
            existing = conn.execute("""
                SELECT id FROM daily_submissions 
                WHERE participant_id = ? AND day_number = ?
            """, [participant_id, day_number]).fetchone()
            
            if existing:
                # Update existing record
                conn.execute("""
                    UPDATE daily_submissions 
                    SET session_id = ?, scenario = ?, schedule_data = ?, 
                        actual_usage_data = ?, adherence_score = ?, cost_savings = ?,
                        submission_time = CURRENT_TIMESTAMP
                    WHERE participant_id = ? AND day_number = ?
                """, [
                    session_id, scenario, json.dumps(schedule_data), 
                    json.dumps(actual_usage_data), adherence_score, cost_savings,
                    participant_id, day_number
                ])
            else:
                # Insert new record
                conn.execute("""
                    INSERT INTO daily_submissions 
                    (id, participant_id, session_id, day_number, scenario, schedule_data, 
                     actual_usage_data, adherence_score, cost_savings)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, [
                    next_id, participant_id, session_id, day_number, scenario,
                    json.dumps(schedule_data), json.dumps(actual_usage_data),
                    adherence_score, cost_savings
                ])
            
            conn.commit()
            return True
    except Exception as e:
        logging.error(f"Error submitting daily data: {e}")
        return False

def get_participant_stats() -> Dict[str, Any]:
    """Get overall participant statistics."""
    try:
        with get_db_connection() as conn:
            # Total participants
            total_participants = conn.execute(
                "SELECT COUNT(*) FROM participants"
            ).fetchone()[0]
            
            # Active sessions (last 24 hours)
            active_sessions = conn.execute("""
                SELECT COUNT(*) FROM sessions 
                WHERE start_time > CURRENT_TIMESTAMP - INTERVAL '24 hours'
                AND end_time IS NULL
            """).fetchone()[0]
            
            # Condition distribution
            condition_dist = conn.execute("""
                SELECT condition, COUNT(*) as count
                FROM participants
                GROUP BY condition
                ORDER BY condition
            """).fetchall()
            
            # Daily completion stats
            completion_stats = conn.execute("""
                SELECT day_number, COUNT(*) as completions
                FROM daily_submissions
                GROUP BY day_number
                ORDER BY day_number
            """).fetchall()
            
            return {
                "total_participants": total_participants,
                "active_sessions": active_sessions,
                "condition_distribution": dict(condition_dist),
                "daily_completions": dict(completion_stats)
            }
    except Exception as e:
        logging.error(f"Error getting participant stats: {e}")
        return {}

def get_participant_data(participant_id: str) -> Dict[str, Any]:
    """Get all data for a specific participant."""
    try:
        with get_db_connection() as conn:
            # Participant info
            participant = conn.execute(
                "SELECT * FROM participants WHERE participant_id = ?",
                [participant_id]
            ).fetchone()
            
            if not participant:
                return {}
            
            # Sessions
            sessions = conn.execute(
                "SELECT * FROM sessions WHERE participant_id = ? ORDER BY start_time",
                [participant_id]
            ).fetchall()
            
            # Interactions
            interactions = conn.execute(
                "SELECT * FROM interactions WHERE participant_id = ? ORDER BY timestamp",
                [participant_id]
            ).fetchall()
            
            # Daily submissions
            submissions = conn.execute(
                "SELECT * FROM daily_submissions WHERE participant_id = ? ORDER BY day_number",
                [participant_id]
            ).fetchall()
            
            return {
                "participant": dict(participant) if participant else None,
                "sessions": [dict(s) for s in sessions],
                "interactions": [dict(i) for i in interactions],
                "daily_submissions": [dict(d) for d in submissions]
            }
    except Exception as e:
        logging.error(f"Error getting participant data: {e}")
        return {}

def export_all_data() -> List[Dict[str, Any]]:
    """Export all data for analysis."""
    try:
        with get_db_connection() as conn:
            # Get all participants with their data
            participants = conn.execute("SELECT participant_id FROM participants").fetchall()
            
            all_data = []
            for (pid,) in participants:
                participant_data = get_participant_data(pid)
                if participant_data:
                    all_data.append(participant_data)
            
            return all_data
    except Exception as e:
        logging.error(f"Error exporting data: {e}")
        return []

# Initialize database on module import
init_database()
