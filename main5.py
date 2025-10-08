import sqlite3
from sentence_transformers import SentenceTransformer
import numpy as np
import json
import spacy
from collections import Counter
import os
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")


class ProductSearchSystem:
    def __init__(self, db_path="products.db"):
        """
        Initialize product search system - database is created automatically on first run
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
        """Creates database and all tables automatically"""
        db_exists = os.path.exists(self.db_path)

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Products table
        cursor.execute('''
                       CREATE TABLE IF NOT EXISTS products
                       (
                           id
                           INTEGER
                           PRIMARY
                           KEY
                           AUTOINCREMENT,
                           title
                           TEXT
                           NOT
                           NULL,
                           brand
                           TEXT,
                           color
                           TEXT,
                           flavor
                           TEXT,
                           features
                           TEXT,
                           average_rating
                           REAL,
                           total_reviews
                           INTEGER,
                           created_at
                           TIMESTAMP
                           DEFAULT
                           CURRENT_TIMESTAMP
                       )
                       ''')

        # Reviews table
        cursor.execute('''
                       CREATE TABLE IF NOT EXISTS reviews
                       (
                           id
                           INTEGER
                           PRIMARY
                           KEY
                           AUTOINCREMENT,
                           product_id
                           INTEGER
                           NOT
                           NULL,
                           rating
                           INTEGER,
                           body
                           TEXT
                           NOT
                           NULL,
                           FOREIGN
                           KEY
                       (
                           product_id
                       ) REFERENCES products
                       (
                           id
                       ) ON DELETE CASCADE
                           )
                       ''')

        # Keywords table
        cursor.execute('''
                       CREATE TABLE IF NOT EXISTS keywords
                       (
                           id
                           INTEGER
                           PRIMARY
                           KEY
                           AUTOINCREMENT,
                           product_id
                           INTEGER
                           NOT
                           NULL,
                           keyword
                           TEXT
                           NOT
                           NULL,
                           relevance_score
                           REAL
                           DEFAULT
                           1.0,
                           FOREIGN
                           KEY
                       (
                           product_id
                       ) REFERENCES products
                       (
                           id
                       ) ON DELETE CASCADE
                           )
                       ''')

        # Create indexes
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_keyword ON keywords(keyword)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_product_keyword ON keywords(product_id, keyword)')

        # Embeddings table
        cursor.execute('''
                       CREATE TABLE IF NOT EXISTS product_embeddings
                       (
                           product_id
                           INTEGER
                           PRIMARY
                           KEY,
                           embedding_vector
                           TEXT
                           NOT
                           NULL,
                           FOREIGN
                           KEY
                       (
                           product_id
                       ) REFERENCES products
                       (
                           id
                       ) ON DELETE CASCADE
                           )
                       ''')

        conn.commit()
        conn.close()

        if not db_exists:
            print(f"✓ Created new database: {self.db_path}")
        else:
            print(f"✓ Connected to existing database: {self.db_path}")

    def add_product_from_json(self, json_file_path):
        """
        Load product data from JSON file and store in database
        """
        if not os.path.exists(json_file_path):
            print(f"❌ Error: JSON file '{json_file_path}' not found!")
            return None

        print(f"\nProcessing: {json_file_path}")

        # Load JSON data
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        product_info = data['product']
        reviews = data['customer_reviews']

        # Check if product already exists
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT id FROM products WHERE title = ?", (product_info['title'],))
        existing = cursor.fetchone()
        conn.close()

        if existing:
            print(f"✓ Product already exists (ID: {existing[0]})")
            return existing[0]

        # Combine all reviews into one text for embedding
        print("  Combining product info and reviews...")
        combined_text = self._create_combined_text(product_info, reviews)

        # Extract keywords
        print("  Extracting keywords...")
        keywords = self.extract_keywords(combined_text)

        # Generate embedding
        print("  Generating semantic embedding...")
        embedding = self.embedder.encode(combined_text)

        # Store everything
        product_id = self._store_to_db(product_info, reviews, keywords, embedding)

        print(f"✓ Successfully stored product with ID: {product_id}")
        return product_id

    def _create_combined_text(self, product_info, reviews):
        """
        Combine product information and reviews into searchable text
        """
        # Start with product details
        text_parts = [
            product_info['title'],
            f"Brand: {product_info['brand']}"
        ]

        # Add color if exists
        if 'color' in product_info:
            text_parts.append(f"Color: {product_info['color']}")

        # Add flavor if exists (for food/drink products)
        if 'flavor' in product_info:
            text_parts.append(f"Flavor: {product_info['flavor']}")

        # Add features
        if 'features' in product_info:
            text_parts.append("Features: " + ", ".join(product_info['features']))

        # Add all review texts (this is the most important part for search)
        review_texts = [review['body'] for review in reviews]
        text_parts.extend(review_texts)

        # Combine everything
        combined = " ".join(text_parts)
        return combined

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
        return [(kw, freq) for kw, freq in keyword_freq.most_common(50)]

    def _store_to_db(self, product_info, reviews, keywords, embedding):
        """Store product, reviews, keywords, and embedding to database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            # Insert product
            cursor.execute('''
                           INSERT INTO products (title, brand, color, flavor, features, average_rating, total_reviews)
                           VALUES (?, ?, ?, ?, ?, ?, ?)
                           ''', (
                               product_info['title'],
                               product_info.get('brand', ''),
                               product_info.get('color', ''),
                               product_info.get('flavor', ''),
                               json.dumps(product_info.get('features', [])),
                               product_info.get('average_rating', 0),
                               product_info.get('total_reviews_sampled', 0)
                           ))
            product_id = cursor.lastrowid

            # Insert reviews
            review_data = [(product_id, review['rating'], review['body']) for review in reviews]
            cursor.executemany('''
                               INSERT INTO reviews (product_id, rating, body)
                               VALUES (?, ?, ?)
                               ''', review_data)

            # Insert keywords
            keyword_data = [(product_id, kw, score) for kw, score in keywords]
            cursor.executemany('''
                               INSERT INTO keywords (product_id, keyword, relevance_score)
                               VALUES (?, ?, ?)
                               ''', keyword_data)

            # Insert embedding
            embedding_json = json.dumps(embedding.tolist())
            cursor.execute('''
                           INSERT INTO product_embeddings (product_id, embedding_vector)
                           VALUES (?, ?)
                           ''', (product_id, embedding_json))

            conn.commit()
            return product_id

        except Exception as e:
            conn.rollback()
            raise e
        finally:
            conn.close()

    def search(self, query, top_k=5, keyword_boost=0.3):
        """
        Enhanced search with keyword boosting

        Args:
            query: Search query string
            top_k: Number of results to return
            keyword_boost: Weight for keyword matching (0-1)
                          0 = pure semantic search
                          1 = pure keyword search
                          0.3 = balanced (recommended)
        """
        print(f"\n{'=' * 70}")
        print(f"Searching for: '{query}'")
        print(f"{'=' * 70}\n")

        query_embedding = self.embedder.encode(query)
        query_words = set(query.lower().split())

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
                       SELECT p.id,
                              p.title,
                              p.brand,
                              p.color,
                              p.flavor,
                              p.features,
                              p.average_rating,
                              p.total_reviews,
                              pe.embedding_vector
                       FROM products p
                                JOIN product_embeddings pe ON p.id = pe.product_id
                       ''')

        results = []
        for row in cursor.fetchall():
            product_id, title, brand, color, flavor, features, avg_rating, total_reviews, embedding_json = row

            # Calculate semantic similarity
            product_embedding = np.array(json.loads(embedding_json))
            semantic_score = np.dot(query_embedding, product_embedding) / (
                    np.linalg.norm(query_embedding) * np.linalg.norm(product_embedding)
            )

            # Get all reviews for keyword matching
            cursor.execute('SELECT body FROM reviews WHERE product_id = ?', (product_id,))
            review_bodies = [r[0].lower() for r in cursor.fetchall()]

            # Combine title, features, and reviews for keyword matching
            searchable_text = f"{title.lower()} {' '.join(json.loads(features))} {' '.join(review_bodies)}"

            # Calculate keyword match score
            matches = sum(1 for word in query_words if word in searchable_text)
            keyword_score = matches / len(query_words) if query_words else 0

            # Combined score with keyword boosting
            final_score = (1 - keyword_boost) * semantic_score + keyword_boost * keyword_score

            # Get sample reviews
            cursor.execute('''
                           SELECT rating, body
                           FROM reviews
                           WHERE product_id = ?
                           ORDER BY rating DESC LIMIT 3
                           ''', (product_id,))
            sample_reviews = cursor.fetchall()

            results.append({
                'product_id': product_id,
                'title': title,
                'brand': brand,
                'color': color,
                'flavor': flavor,
                'features': json.loads(features) if features else [],
                'average_rating': avg_rating,
                'total_reviews': total_reviews,
                'sample_reviews': [{'rating': r[0], 'body': r[1]} for r in sample_reviews],
                'score': float(final_score),
                'semantic_score': float(semantic_score),
                'keyword_score': float(keyword_score)
            })

        conn.close()

        results = sorted(results, key=lambda x: x['score'], reverse=True)[:top_k]

        if not results:
            print("No products found in database. Please add some products first.")
            return []

        self._display_results(query, results)
        return results

    def _display_results(self, query, results):
        """Pretty print search results with score breakdown"""
        for i, result in enumerate(results, 1):
            print(f"Result #{i}")
            print(f"  Product: {result['title']}")
            print(f"  Brand: {result['brand']}")
            if result['color']:
                print(f"  Color: {result['color']}")
            if result['flavor']:
                print(f"  Flavor: {result['flavor']}")
            print(f"  Rating: {result['average_rating']}⭐ ({result['total_reviews']} reviews)")
            print(f"  Overall Score: {result['score']:.3f}")
            print(f"    ├─ Semantic Similarity: {result['semantic_score']:.3f}")
            print(f"    └─ Keyword Match: {result['keyword_score']:.3f}")

            if result['features']:
                print(f"  Features: {', '.join(result['features'][:3])}")

            print(f"\n  Sample Reviews:")
            for j, review in enumerate(result['sample_reviews'][:2], 1):
                print(f"    {j}. ({review['rating']}⭐) {review['body'][:100]}...")

            print()

    def search_with_highlights(self, query, top_k=5):
        """
        Search and highlight which reviews contain query words
        """
        results = self.search(query, top_k, keyword_boost=0.3)

        print("\n" + "=" * 70)
        print("MATCHING REVIEW DETAILS")
        print("=" * 70)

        query_words = set(query.lower().split())

        for result in results:
            print(f"\nProduct: {result['title']}")
            print(f"Score: {result['score']:.3f}")
            print("-" * 70)

            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('''
                           SELECT body
                           FROM reviews
                           WHERE product_id = ?
                           ''', (result['product_id'],))

            matching_reviews = []
            for (review_body,) in cursor.fetchall():
                review_lower = review_body.lower()
                if any(word in review_lower for word in query_words):
                    # Highlight matching words
                    highlighted = review_body
                    for word in query_words:
                        if word in review_lower:
                            highlighted = highlighted.replace(word, f"**{word}**")
                            highlighted = highlighted.replace(word.capitalize(), f"**{word.capitalize()}**")
                    matching_reviews.append(highlighted)

            conn.close()

            print(f"Reviews containing query words: {len(matching_reviews)}")
            for i, review in enumerate(matching_reviews[:3], 1):
                print(f"  {i}. {review}")
            print()

    def list_products(self):
        """List all products in database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
                       SELECT p.id, p.title, p.brand, p.average_rating, COUNT(r.id) as review_count
                       FROM products p
                                LEFT JOIN reviews r ON p.id = r.product_id
                       GROUP BY p.id
                       ''')
        products = cursor.fetchall()
        conn.close()

        if not products:
            print("No products in database yet.")
            return []

        print(f"\nTotal products: {len(products)}")
        print("-" * 70)
        for product_id, title, brand, rating, review_count in products:
            print(f"ID: {product_id} | {brand} - {title[:50]}... | {rating}⭐ ({review_count} reviews)")
        print("-" * 70)

        return products

    def get_product_details(self, product_id):
        """Get detailed information about a specific product"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Get product info
        cursor.execute('''
                       SELECT title, brand, color, flavor, features, average_rating, total_reviews
                       FROM products
                       WHERE id = ?
                       ''', (product_id,))
        product = cursor.fetchone()

        if not product:
            print(f"Product ID {product_id} not found.")
            conn.close()
            return None

        # Get all reviews
        cursor.execute('''
                       SELECT rating, body
                       FROM reviews
                       WHERE product_id = ?
                       ''', (product_id,))
        reviews = cursor.fetchall()

        conn.close()

        # Display product details
        print(f"\n{'=' * 70}")
        print(f"Product Details")
        print(f"{'=' * 70}")
        print(f"Title: {product[0]}")
        print(f"Brand: {product[1]}")
        if product[2]:
            print(f"Color: {product[2]}")
        if product[3]:
            print(f"Flavor: {product[3]}")
        print(f"Features: {', '.join(json.loads(product[4]))}")
        print(f"Rating: {product[5]}⭐")
        print(f"Total Reviews: {product[6]}")
        print(f"\nAll Reviews ({len(reviews)}):")
        print("-" * 70)

        for i, (rating, body) in enumerate(reviews, 1):
            print(f"{i}. ({rating}⭐) {body}")
            print()

        return {
            'title': product[0],
            'brand': product[1],
            'reviews': [{'rating': r[0], 'body': r[1]} for r in reviews]
        }


# Main entry point
if __name__ == "__main__":
    print("=" * 70)
    print("PRODUCT REVIEW SEARCH SYSTEM")
    print("=" * 70)
    print()

    # Initialize system (creates DB automatically)
    system = ProductSearchSystem()

    # Check existing products
    system.list_products()

    # Add products from JSON files
    json_files = [
        "product1.json",  # Microfiber cleaning cloth
        "product2.json",  # Premier Protein Shake
        "product3.json"  # Hanes Hoodie
    ]

    print("\nAdding products from JSON files...")
    print("-" * 70)
    for json_file in json_files:
        if os.path.exists(json_file):
            system.add_product_from_json(json_file)
        else:
            print(f"⚠ Skipping {json_file} (file not found)")

    # Show all products
    print("\n" + "=" * 70)
    print("PRODUCTS IN DATABASE")
    print("=" * 70)
    system.list_products()

    # Search examples
    print("\n" + "=" * 70)
    print("SEARCH EXAMPLES")
    print("=" * 70)

    queries = [
        # Queries for cleaning cloth
        "absorbent cleaning cloth for kitchen",
        "microfiber towel for car detailing",
        "streak free glass cleaner cloth",

        # Queries for protein shake
        "high protein low sugar drink",
        "meal replacement shake for weight loss",
        "chocolate protein drink for gym",

        # Queries for hoodie
        "comfortable hoodie for everyday wear",
        "soft fleece sweatshirt for fall",
        "affordable casual hoodie men",

        # Testing family queries (the issue you found)
        "good for family members",
        "bought for each family member",

        # Mixed queries (tests semantic understanding)
        "something to clean my car windows",
        "I need energy after workout",
        "warm clothing for cold mornings"
    ]

    for query in queries:
        # Try with different keyword_boost values
        # 0.3 = balanced (default)
        # 0.5 = more weight on exact keyword matches
        system.search(query, top_k=2, keyword_boost=0.3)
        print()

    # Test the highlight feature
    print("\n" + "=" * 70)
    print("DETAILED MATCH ANALYSIS")
    print("=" * 70)
    system.search_with_highlights("bought for each family member", top_k=3)

    # Get detailed product info
    print("\n" + "=" * 70)
    print("DETAILED PRODUCT VIEW")
    print("=" * 70)
    system.get_product_details(1)