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
    def __init__(self, db_path="colourpop.db"):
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

    @staticmethod
    def cosine_similarity(vec1, vec2):
        """
        Calculate cosine similarity between two vectors

        Formula: cos(θ) = (A · B) / (||A|| × ||B||)

        Returns: Float between -1 and 1
                 1 = identical direction (very similar)
                 0 = orthogonal (unrelated)
                -1 = opposite direction (very different)
        """
        dot_product = np.dot(vec1, vec2)
        magnitude1 = np.linalg.norm(vec1)
        magnitude2 = np.linalg.norm(vec2)

        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0

        return dot_product / (magnitude1 * magnitude2)

    def setup_database(self):
        """Creates database and all tables automatically"""
        db_exists = os.path.exists(self.db_path)

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Products table - color is now stored as JSON array
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS products (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                brand TEXT,
                color TEXT,
                flavor TEXT,
                features TEXT,
                average_rating REAL,
                total_reviews INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        # Reviews table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS reviews (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                product_id INTEGER NOT NULL,
                rating INTEGER,
                body TEXT NOT NULL,
                FOREIGN KEY (product_id) REFERENCES products(id) ON DELETE CASCADE
            )
        ''')

        # Keywords table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS keywords (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                product_id INTEGER NOT NULL,
                keyword TEXT NOT NULL,
                relevance_score REAL DEFAULT 1.0,
                FOREIGN KEY (product_id) REFERENCES products(id) ON DELETE CASCADE
            )
        ''')

        # Create indexes
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_keyword ON keywords(keyword)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_product_keyword ON keywords(product_id, keyword)')

        # Embeddings table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS product_embeddings (
                product_id INTEGER PRIMARY KEY,
                embedding_vector TEXT NOT NULL,
                FOREIGN KEY (product_id) REFERENCES products(id) ON DELETE CASCADE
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
        Supports both single color (string) and multiple colors (array)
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
        Handles both single color (string) and multiple colors (array)
        """
        # Start with product details
        text_parts = [
            product_info['title'],
            f"Brand: {product_info['brand']}"
        ]

        # Handle color - can be string or array
        if 'color' in product_info:
            color_value = product_info['color']
            if isinstance(color_value, list):
                # Multiple colors
                text_parts.append(f"Colors: {', '.join(color_value)}")
            else:
                # Single color
                text_parts.append(f"Color: {color_value}")

        # Add flavor if exists (for food/drink products)
        if 'flavor' in product_info:
            flavor_value = product_info['flavor']
            if isinstance(flavor_value, list):
                text_parts.append(f"Flavors: {', '.join(flavor_value)}")
            else:
                text_parts.append(f"Flavor: {flavor_value}")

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
        """
        Store product, reviews, keywords, and embedding to database
        Handles both single and multiple colors/flavors
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            # Normalize color - store as JSON array always
            color_value = product_info.get('color', '')
            if isinstance(color_value, list):
                color_json = json.dumps(color_value)
            elif color_value:
                color_json = json.dumps([color_value])
            else:
                color_json = json.dumps([])

            # Normalize flavor - store as JSON array always
            flavor_value = product_info.get('flavor', '')
            if isinstance(flavor_value, list):
                flavor_json = json.dumps(flavor_value)
            elif flavor_value:
                flavor_json = json.dumps([flavor_value])
            else:
                flavor_json = json.dumps([])

            # Insert product
            cursor.execute('''
                INSERT INTO products (title, brand, color, flavor, features, average_rating, total_reviews)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (
                product_info['title'],
                product_info.get('brand', ''),
                color_json,
                flavor_json,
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

    # def search(self, query, top_k=5, keyword_boost=0.3):
    #     """
    #     Enhanced search with cosine similarity and keyword boosting
    #
    #     Args:
    #         query: Search query string
    #         top_k: Number of results to return
    #         keyword_boost: Weight for keyword matching (0-1)
    #                       0 = pure cosine similarity (semantic)
    #                       1 = pure keyword search
    #                       0.3 = balanced (recommended)
    #     """
    #     print(f"\n{'='*70}")
    #     print(f"Searching for: '{query}'")
    #     print(f"{'='*70}\n")
    #
    #     query_embedding = self.embedder.encode(query)
    #     query_words = set(query.lower().split())
    #
    #     conn = sqlite3.connect(self.db_path)
    #     cursor = conn.cursor()
    #
    #     cursor.execute('''
    #         SELECT p.id, p.title, p.brand, p.color, p.flavor, p.features,
    #                p.average_rating, p.total_reviews, pe.embedding_vector
    #         FROM products p
    #         JOIN product_embeddings pe ON p.id = pe.product_id
    #     ''')
    #
    #     results = []
    #     for row in cursor.fetchall():
    #         product_id, title, brand, color_json, flavor_json, features, avg_rating, total_reviews, embedding_json = row
    #
    #         # Calculate cosine similarity (semantic similarity)
    #         product_embedding = np.array(json.loads(embedding_json))
    #         cosine_score = self.cosine_similarity(query_embedding, product_embedding)
    #
    #         # Get all reviews for keyword matching
    #         cursor.execute('SELECT body FROM reviews WHERE product_id = ?', (product_id,))
    #         review_bodies = [r[0].lower() for r in cursor.fetchall()]
    #
    #         # Parse colors and flavors
    #         colors = json.loads(color_json) if color_json else []
    #         flavors = json.loads(flavor_json) if flavor_json else []
    #
    #         # Combine title, features, colors, flavors, and reviews for keyword matching
    #         searchable_text = f"{title.lower()} {' '.join(colors).lower()} {' '.join(flavors).lower()} {' '.join(json.loads(features))} {' '.join(review_bodies)}"
    #
    #         # Calculate keyword match score
    #         matches = sum(1 for word in query_words if word in searchable_text)
    #         keyword_score = matches / len(query_words) if query_words else 0
    #
    #         # Combined score with keyword boosting
    #         # Normalize cosine similarity from [-1, 1] to [0, 1]
    #         normalized_cosine = (cosine_score + 1) / 2
    #         final_score = (1 - keyword_boost) * normalized_cosine + keyword_boost * keyword_score
    #
    #         # Get sample reviews
    #         cursor.execute('''
    #             SELECT rating, body FROM reviews
    #             WHERE product_id = ?
    #             ORDER BY rating DESC
    #             LIMIT 3
    #         ''', (product_id,))
    #         sample_reviews = cursor.fetchall()
    #
    #         results.append({
    #             'product_id': product_id,
    #             'title': title,
    #             'brand': brand,
    #             'colors': colors,
    #             'flavors': flavors,
    #             'features': json.loads(features) if features else [],
    #             'average_rating': avg_rating,
    #             'total_reviews': total_reviews,
    #             'sample_reviews': [{'rating': r[0], 'body': r[1]} for r in sample_reviews],
    #             'score': float(final_score),
    #             'cosine_similarity': float(cosine_score),
    #             'keyword_score': float(keyword_score)
    #         })
    #
    #     conn.close()
    #
    #     results = sorted(results, key=lambda x: x['score'], reverse=True)[:top_k]
    #
    #     if not results:
    #         print("No products found in database. Please add some products first.")
    #         return []
    #
    #     self._display_results(query, results)
    #     return results

    def search(self, query, top_k=5, keyword_boost=0.2, min_similarity=0.5):
        """
        Enhanced search with filtering

        Args:
            query: Search query string
            top_k: Number of results to return
            keyword_boost: Weight for keyword matching (default 0.2 - reduced from 0.3)
            min_similarity: Minimum cosine similarity (default 0.5)
        """
        print(f"\n{'=' * 70}")
        print(f"Searching for: '{query}'")
        print(f"{'=' * 70}\n")

        query_embedding = self.embedder.encode(query)

        # ✅ Remove common filler words
        stop_words = {'that', 'this', 'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'it'}
        query_words = set(query.lower().split())
        meaningful_words = query_words - stop_words

        if not meaningful_words:
            meaningful_words = query_words

        print(f"Key search terms: {', '.join(meaningful_words)}\n")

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
            product_id, title, brand, color_json, flavor_json, features, avg_rating, total_reviews, embedding_json = row

            # Calculate cosine similarity
            product_embedding = np.array(json.loads(embedding_json))
            cosine_score = self.cosine_similarity(query_embedding, product_embedding)

            # ✅ Skip if below minimum similarity
            if cosine_score < min_similarity:
                continue

            # Get reviews
            cursor.execute('SELECT body FROM reviews WHERE product_id = ?', (product_id,))
            review_bodies = [r[0].lower() for r in cursor.fetchall()]

            # Parse colors and flavors
            colors = json.loads(color_json) if color_json else []
            flavors = json.loads(flavor_json) if flavor_json else []

            # Searchable text
            searchable_text = f"{title.lower()} {' '.join(colors).lower()} {' '.join(flavors).lower()} {' '.join(json.loads(features))} {' '.join(review_bodies)}"

            # ✅ Calculate keyword match with meaningful words only
            matches = sum(1 for word in meaningful_words if word in searchable_text)
            keyword_score = matches / len(meaningful_words) if meaningful_words else 0

            # Combined score
            normalized_cosine = (cosine_score + 1) / 2
            final_score = (1 - keyword_boost) * normalized_cosine + keyword_boost * keyword_score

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
                'colors': colors,
                'flavors': flavors,
                'features': json.loads(features) if features else [],
                'average_rating': avg_rating,
                'total_reviews': total_reviews,
                'sample_reviews': [{'rating': r[0], 'body': r[1]} for r in sample_reviews],
                'score': float(final_score),
                'cosine_similarity': float(cosine_score),
                'keyword_score': float(keyword_score),
                'meaningful_matches': f"{matches}/{len(meaningful_words)}"
            })

        conn.close()

        results = sorted(results, key=lambda x: x['score'], reverse=True)[:top_k]

        if not results:
            print("No products found matching your criteria.")
            return []

        self._display_results(query, results)
        return results

    def _display_results(self, query, results):
        """Pretty print search results with score breakdown"""
        for i, result in enumerate(results, 1):
            print(f"Result #{i}")
            print(f"  Product: {result['title']}")
            print(f"  Brand: {result['brand']}")

            if result['colors']:
                print(f"  Colors: {', '.join(result['colors'])}")

            if result['flavors']:
                print(f"  Flavors: {', '.join(result['flavors'])}")

            print(f"  Rating: {result['average_rating']}⭐ ({result['total_reviews']} reviews)")
            print(f"  Overall Score: {result['score']:.3f}")
            print(f"    ├─ Cosine Similarity: {result['cosine_similarity']:.3f}")
            print(f"    ├─ Keyword Match: {result['keyword_score']:.3f}")
            print(f"    └─ Meaningful Matches: {result.get('meaningful_matches', 'N/A')}")

            if result['features']:
                print(f"  Features: {', '.join(result['features'][:3])}")

            # print(f"\n  Sample Reviews:")
            # for j, review in enumerate(result['sample_reviews'][:2], 1):
            #     print(f"    {j}. ({review['rating']}⭐) {review['body'][:100]}...")

            print()

    def compare_similarity_methods(self, query):
        """
        Compare different similarity calculation methods
        """
        print(f"\n{'='*70}")
        print(f"COMPARING SIMILARITY METHODS for: '{query}'")
        print(f"{'='*70}\n")

        query_embedding = self.embedder.encode(query)

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            SELECT p.id, p.title, pe.embedding_vector
            FROM products p
            JOIN product_embeddings pe ON p.id = pe.product_id
        ''')

        print(f"{'Product':<50} {'Cosine':<12} {'Euclidean':<12} {'Dot Product':<12}")
        print("-" * 86)

        for product_id, title, embedding_json in cursor.fetchall():
            product_embedding = np.array(json.loads(embedding_json))

            # Cosine Similarity
            cosine = self.cosine_similarity(query_embedding, product_embedding)

            # Euclidean Distance (lower is better)
            euclidean = np.linalg.norm(query_embedding - product_embedding)

            # Dot Product (higher is better)
            dot_product = np.dot(query_embedding, product_embedding)

            print(f"{title[:48]:<50} {cosine:<12.3f} {euclidean:<12.3f} {dot_product:<12.3f}")

        conn.close()
        print()

    def search_with_highlights(self, query, top_k=5):
        """
        Search and highlight which reviews contain query words
        """
        results = self.search(query, top_k, keyword_boost=0.3)

        print("\n" + "="*70)
        print("MATCHING REVIEW DETAILS")
        print("="*70)

        query_words = set(query.lower().split())

        for result in results:
            print(f"\nProduct: {result['title']}")
            print(f"Cosine Similarity: {result['cosine_similarity']:.3f}")
            print("-" * 70)

            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('''
                SELECT body FROM reviews WHERE product_id = ?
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

    def search_by_color(self, color, top_k=5):
        """
        Search products by specific color
        """
        print(f"\n{'='*70}")
        print(f"Searching for products in color: '{color}'")
        print(f"{'='*70}\n")

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            SELECT p.id, p.title, p.brand, p.color, p.average_rating
            FROM products p
        ''')

        results = []
        color_lower = color.lower()

        for product_id, title, brand, color_json, avg_rating in cursor.fetchall():
            colors = json.loads(color_json) if color_json else []
            colors_lower = [c.lower() for c in colors]

            if color_lower in colors_lower:
                results.append({
                    'product_id': product_id,
                    'title': title,
                    'brand': brand,
                    'colors': colors,
                    'average_rating': avg_rating
                })

        conn.close()

        if not results:
            print(f"No products found in '{color}' color.")
            return []

        print(f"Found {len(results)} product(s) in '{color}' color:")
        print("-" * 70)
        for result in results:
            print(f"• {result['brand']} - {result['title']}")
            print(f"  Colors: {', '.join(result['colors'])} | Rating: {result['average_rating']}⭐")
            print()

        return results

    def list_products(self):
        """List all products in database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            SELECT p.id, p.title, p.brand, p.color, p.average_rating, COUNT(r.id) as review_count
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
        for product_id, title, brand, color_json, rating, review_count in products:
            colors = json.loads(color_json) if color_json else []
            color_display = ', '.join(colors) if colors else 'N/A'
            print(f"ID: {product_id} | {brand} - {title[:40]}... | Colors: {color_display} | {rating}⭐ ({review_count} reviews)")
        print("-" * 70)

        return products

    def get_product_details(self, product_id):
        """Get detailed information about a specific product"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Get product info
        cursor.execute('''
            SELECT title, brand, color, flavor, features, average_rating, total_reviews
            FROM products WHERE id = ?
        ''', (product_id,))
        product = cursor.fetchone()

        if not product:
            print(f"Product ID {product_id} not found.")
            conn.close()
            return None

        # Get all reviews
        cursor.execute('''
            SELECT rating, body FROM reviews WHERE product_id = ?
        ''', (product_id,))
        reviews = cursor.fetchall()

        conn.close()

        # Parse colors and flavors
        colors = json.loads(product[2]) if product[2] else []
        flavors = json.loads(product[3]) if product[3] else []

        # Display product details
        print(f"\n{'='*70}")
        print(f"Product Details")
        print(f"{'='*70}")
        print(f"Title: {product[0]}")
        print(f"Brand: {product[1]}")
        if colors:
            print(f"Colors: {', '.join(colors)}")
        if flavors:
            print(f"Flavors: {', '.join(flavors)}")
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
            'colors': colors,
            'flavors': flavors,
            # 'reviews': [{'rating': r[0], 'body': r[1]} for r in reviews]
        }


# Main entry point
if __name__ == "__main__":
    print("="*70)
    print("PRODUCT REVIEW SEARCH SYSTEM (Using Cosine Similarity)")
    print("="*70)
    print()

    # Initialize system
    system = ProductSearchSystem()

    # Check existing products
    system.list_products()

    # Add products from JSON files
    # json_files = [
    #     "colourpop1.json",
    #     "colourpop2.json",
    #     "colourpop3.json"
    # ]
    #
    # print("\nAdding products from JSON files...")
    # print("-" * 70)
    # for json_file in json_files:
    #     if os.path.exists(json_file):
    #         system.add_product_from_json(json_file)
    #     else:
    #         print(f"⚠ Skipping {json_file} (file not found)")

    # Show all products
    print("\n" + "="*70)
    print("PRODUCTS IN DATABASE")
    print("="*70)
    system.list_products()

    # Search by color
    print("\n" + "="*70)
    print("SEARCH BY COLOR")
    print("="*70)
    system.search_by_color("Grey")
    system.search_by_color("Black")

    # Search examples
    print("\n" + "="*70)
    print("SEARCH EXAMPLES")
    print("="*70)

    queries = [
        "mascara that work great",
    ]

    for query in queries:
        system.search(query, top_k=2, keyword_boost=0.3)
        print()