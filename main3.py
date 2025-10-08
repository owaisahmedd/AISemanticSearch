import whisper
import sqlite3
from sentence_transformers import SentenceTransformer
import numpy as np
import json
import spacy
from collections import Counter
import os
from pathlib import Path


class ScalableVideoSearchSystem:
    def __init__(self, db_path="transcriptions.db"):
        """
        Initialize system - database is created automatically on first run
        """
        self.db_path = db_path

        # Create database and tables automatically
        self.setup_database()

        # Load models
        print("Loading AI models...")
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("Downloading spacy model (first time only)...")
            os.system("python -m spacy download en_core_web_sm")
            self.nlp = spacy.load("en_core_web_sm")

        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        print("✓ System ready!\n")

    def setup_database(self):
        """
        Creates database and all tables automatically
        Runs every time but only creates if not exists
        """
        # Create db file if doesn't exist
        db_exists = os.path.exists(self.db_path)

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Videos table
        cursor.execute('''
                       CREATE TABLE IF NOT EXISTS videos (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        video_filename TEXT NOT NULL UNIQUE,
                        transcription TEXT NOT NULL,
                        duration_seconds REAL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')

        # Keywords table
        cursor.execute('''
                       CREATE TABLE IF NOT EXISTS keywords (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        video_id INTEGER NOT NULL,
                        keyword TEXT NOT NULL,
                        relevance_score REAL DEFAULT 1.0,
                        FOREIGN KEY (video_id) REFERENCES videos(id) ON DELETE CASCADE)''')

        # Create indexes
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_keyword ON keywords(keyword)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_video_keyword ON keywords(video_id, keyword)')

        # Embeddings table
        cursor.execute('''CREATE TABLE IF NOT EXISTS video_embeddings (video_id INTEGER PRIMARY KEY,
                        embedding_vector TEXT NOT NULL,
                        FOREIGN KEY (video_id) REFERENCES videos(id) ON DELETE CASCADE)''')

        # Search cache table
        cursor.execute('''
                       CREATE TABLE IF NOT EXISTS search_cache (
                        query TEXT PRIMARY KEY,
                        results TEXT NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')

        conn.commit()
        conn.close()

        if not db_exists:
            print(f"✓ Created new database: {self.db_path}")
        else:
            print(f"✓ Connected to existing database: {self.db_path}")

    def transcribe_and_store(self, video_path, model_size="base"):
        """Process and store video"""
        if not os.path.exists(video_path):
            print(f"❌ Error: Video file '{video_path}' not found!")
            return None

        filename = os.path.basename(video_path)

        # Check if already processed
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT id FROM videos WHERE video_filename = ?", (filename,))
        existing = cursor.fetchone()
        conn.close()

        if existing:
            print(f"✓ {filename} already processed (ID: {existing[0]})")
            return existing[0]

        print(f"\nProcessing: {filename}")

        # Transcribe
        print("  Loading Whisper model...")
        model = whisper.load_model(model_size)
        print("  Transcribing...")
        result = model.transcribe(video_path, verbose=False, fp16=False)
        transcription = result["text"]

        # Extract keywords
        print("  Extracting keywords...")
        keywords = self.extract_keywords(transcription)

        # Generate embedding
        print("  Generating semantic embedding...")
        embedding = self.embedder.encode(transcription)

        # Store everything
        video_id = self._store_to_db(filename, transcription, keywords, embedding)

        print(f"✓ Successfully stored with ID: {video_id}\n")
        return video_id

    def extract_keywords(self, text):
        """Extract keywords using NLP"""
        doc = self.nlp(text.lower())
        keywords = []

        for token in doc:
            if token.pos_ in ['NOUN', 'PROPN', 'ADJ'] and len(token.text) > 2:
                if not token.is_stop and token.is_alpha:
                    keywords.append(token.lemma_)

        for chunk in doc.noun_chunks:
            if len(chunk.text.split()) > 1:
                keywords.append(chunk.text)

        keyword_freq = Counter(keywords)
        return [(kw, freq) for kw, freq in keyword_freq.most_common(30)]

    def _store_to_db(self, filename, transcription, keywords, embedding):
        """Store to database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            cursor.execute('''
                           INSERT INTO videos (video_filename, transcription)
                           VALUES (?, ?)
                           ''', (filename, transcription))
            video_id = cursor.lastrowid

            keyword_data = [(video_id, kw, score) for kw, score in keywords]
            cursor.executemany('''
                               INSERT INTO keywords (video_id, keyword, relevance_score)
                               VALUES (?, ?, ?)
                               ''', keyword_data)

            embedding_json = json.dumps(embedding.tolist())
            cursor.execute('''
                           INSERT INTO video_embeddings (video_id, embedding_vector)
                           VALUES (?, ?)
                           ''', (video_id, embedding_json))

            conn.commit()
            return video_id

        except Exception as e:
            conn.rollback()
            raise e
        finally:
            conn.close()

    def search(self, query, top_k=5):
        """Search for videos"""
        print(f"\n{'=' * 70}")
        print(f"Searching for: '{query}'")
        print(f"{'=' * 70}\n")

        query_embedding = self.embedder.encode(query)

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
                       SELECT v.id, v.video_filename, v.transcription, ve.embedding_vector
                       FROM videos v
                                JOIN video_embeddings ve ON v.id = ve.video_id
                       ''')

        results = []
        for video_id, filename, transcription, embedding_json in cursor.fetchall():
            video_embedding = np.array(json.loads(embedding_json))
            similarity = np.dot(query_embedding, video_embedding) / (
                    np.linalg.norm(query_embedding) * np.linalg.norm(video_embedding)
            )

            results.append({
                'video_id': video_id,
                'filename': filename,
                'transcription': transcription,
                'score': float(similarity)
            })

        conn.close()

        results = sorted(results, key=lambda x: x['score'], reverse=True)[:top_k]

        if not results:
            print("No videos found in database. Please add some videos first.")
            return []

        for i, result in enumerate(results, 1):
            print(f"Result #{i}")
            print(f"  File: {result['filename']}")
            print(f"  Relevance: {result['score']:.3f}")
            print(f"  Preview: {result['transcription'][:200]}...")
            print()

        return results

    def list_videos(self):
        """List all videos in database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT id, video_filename, created_at FROM videos")
        videos = cursor.fetchall()
        conn.close()

        if not videos:
            print("No videos in database yet.")
            return []

        print(f"\nTotal videos: {len(videos)}")
        print("-" * 70)
        for video_id, filename, created_at in videos:
            print(f"ID: {video_id} | {filename} | Added: {created_at}")
        print("-" * 70)

        return videos


# Main entry point
if __name__ == "__main__":
    print("=" * 70)
    print("VIDEO TRANSCRIPTION & SEARCH SYSTEM")
    print("=" * 70)
    print()

    # Initialize system (creates DB automatically)
    system = ScalableVideoSearchSystem()

    # Check if videos exist
    system.list_videos()

    # Process videos if they exist
    video_files = ["video1.mp4", "video2.mp4", "video3.mp4", "video4.mp4"]

    print("\nProcessing videos...")
    print("-" * 70)
    for video_file in video_files:
        if os.path.exists(video_file):
            system.transcribe_and_store(video_file)
        else:
            print(f"⚠ Skipping {video_file} (file not found)")

    # Show all videos
    print("\n" + "=" * 70)
    print("VIDEOS IN DATABASE")
    print("=" * 70)
    system.list_videos()

    # Search examples
    print("\n" + "=" * 70)
    print("SEARCH EXAMPLES")
    print("=" * 70)

    queries = [
        "i am above 25 years please suggueset clothing",
        "what should i wear at my 30s",
        "travel essentials for flights",
        "home renovation tips"
    ]

    for query in queries:
        system.search(query, top_k=2)
        print()