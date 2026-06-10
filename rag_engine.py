# rag_engine.py
import os
import pickle
import numpy as np
import faiss
from google import genai
from google.genai import types

# Path default untuk file cache FAISS di disk
FAISS_INDEX_PATH = "my_index.faiss"
FAISS_DOCS_PATH  = "my_index_docs.pkl"


class RAGEngine:
    def __init__(self, api_keys: list):
        """
        Inisialisasi RAG Engine dengan dukungan:
          - Multi API Key (rotasi otomatis saat rate limit 429)
          - FAISS Persistent Cache (hemat token, 0 API call untuk data lama)

        Args:
            api_keys: List API key Gemini. Minimal 1, bisa lebih untuk rotasi.
        """
        if not api_keys:
            raise ValueError("Minimal satu GEMINI_API_KEY harus disediakan.")

        self.api_keys = api_keys
        self._current_key_index = 0

        # Inisialisasi client dengan key pertama
        self.client = genai.Client(api_key=self.api_keys[0])

        # gemini-embedding-001: output default 3072 dim, kita pakai 768 (hemat ~75%)
        # Dimensi < 3072 wajib L2-normalize sebelum masuk FAISS IndexFlatIP
        self.embedding_model = "gemini-embedding-001"
        self.embedding_dim    = 768

        # IndexFlatIP = cosine similarity (karena vektor sudah di-normalize)
        self.index     = faiss.IndexFlatIP(self.embedding_dim)
        self.documents = []

    # ------------------------------------------------------------------ #
    #  INTERNAL: API KEY ROTATION                                          #
    # ------------------------------------------------------------------ #

    def _rotate_key(self):
        """
        Beralih ke API key berikutnya dalam daftar (round-robin).
        Dipanggil otomatis saat mendeteksi error 429 Resource Exhausted.
        """
        next_index = (self._current_key_index + 1) % len(self.api_keys)

        if next_index == self._current_key_index:
            # Hanya ada 1 key, tidak bisa rotasi
            raise RuntimeError(
                "Rate limit tercapai dan tidak ada API Key cadangan tersedia. "
                "Tambahkan GEMINI_API_KEY_2, GEMINI_API_KEY_3, ... ke file .env"
            )

        self._current_key_index = next_index
        self.client = genai.Client(api_key=self.api_keys[self._current_key_index])
        print(
            f"--> [KEY ROTATION] Beralih ke API Key #{self._current_key_index + 1} "
            f"(dari {len(self.api_keys)} key tersedia)."
        )

    def _is_rate_limit_error(self, error: Exception) -> bool:
        """Deteksi error 429 / Resource Exhausted dari berbagai format exception."""
        msg = str(error).lower()
        return "429" in msg or "resource_exhausted" in msg or "rate limit" in msg

    # ------------------------------------------------------------------ #
    #  FAISS PERSISTENT CACHE                                              #
    # ------------------------------------------------------------------ #

    def save_index_to_disk(self,
                           index_path: str = FAISS_INDEX_PATH,
                           docs_path:  str = FAISS_DOCS_PATH):
        """
        Simpan FAISS index + list dokumen ke disk.
        Dipanggil setelah selesai melakukan embedding batch baru.
        """
        try:
            faiss.write_index(self.index, index_path)
            with open(docs_path, "wb") as f:
                pickle.dump(self.documents, f)
            print(
                f"--> [FAISS CACHE] Index disimpan ke disk: "
                f"'{index_path}' ({self.index.ntotal} vectors) + '{docs_path}'."
            )
        except Exception as e:
            print(f"--> [FAISS CACHE WARNING] Gagal menyimpan index ke disk: {e}")

    def load_index_from_disk(self,
                              index_path: str = FAISS_INDEX_PATH,
                              docs_path:  str = FAISS_DOCS_PATH) -> bool:
        """
        Load FAISS index dari disk jika tersedia.

        Returns:
            True  → berhasil load (tidak perlu embed ulang)
            False → file tidak ada / rusak (perlu rebuild)
        """
        if not os.path.exists(index_path) or not os.path.exists(docs_path):
            return False

        try:
            self.index = faiss.read_index(index_path)
            with open(docs_path, "rb") as f:
                self.documents = pickle.load(f)
            print(
                f"--> [FAISS CACHE] Index di-load dari disk: "
                f"{self.index.ntotal} vectors, {len(self.documents)} dokumen. "
                f"(0 token API digunakan)"
            )
            return True
        except Exception as e:
            print(f"--> [FAISS CACHE WARNING] File cache rusak, akan rebuild: {e}")
            return False

    def is_index_synced(self, db_chunk_count: int) -> bool:
        """
        Periksa apakah index di memori sudah sinkron dengan database.
        Strategi sederhana: bandingkan jumlah vektor vs jumlah chunk di DB.

        Args:
            db_chunk_count: jumlah total baris di tabel knowledge_base MySQL.

        Returns:
            True  → sinkron, tidak perlu rebuild.
            False → ada perbedaan, perlu rebuild.
        """
        return self.index.ntotal == db_chunk_count

    # ------------------------------------------------------------------ #
    #  CORE: TEXT SPLITTING & EMBEDDING                                    #
    # ------------------------------------------------------------------ #

    def split_text(self, text: str, chunk_size: int = 600, overlap: int = 120) -> list:
        """Memotong teks panjang menjadi chunk-chunk kecil dengan overlap."""
        chunks = []
        start  = 0
        while start < len(text):
            end = start + chunk_size
            chunks.append(text[start:end])
            start += (chunk_size - overlap)
        return chunks

    def get_embedding(self, text: str, max_retries: int = None) -> list:
        """
        Ubah teks → vektor 768-dim via Gemini embedding API.
        Otomatis rotasi API key jika kena rate limit 429.

        Args:
            text:        Teks yang akan di-embed.
            max_retries: Batas percobaan rotasi key (default = jumlah key).
        """
        if max_retries is None:
            max_retries = len(self.api_keys)

        last_error = None
        for attempt in range(max_retries):
            try:
                response = self.client.models.embed_content(
                    model=self.embedding_model,
                    contents=text,
                    config=types.EmbedContentConfig(
                        output_dimensionality=self.embedding_dim
                    )
                )
                embedding = np.array(response.embeddings[0].values, dtype="float32")

                # Normalisasi L2 wajib untuk dimensi < 3072
                norm = np.linalg.norm(embedding)
                if norm > 0:
                    embedding = embedding / norm

                return embedding.tolist()

            except Exception as e:
                last_error = e
                if self._is_rate_limit_error(e) and len(self.api_keys) > 1:
                    print(f"--> [EMBEDDING] Rate limit pada key #{self._current_key_index + 1}: {e}")
                    try:
                        self._rotate_key()
                    except RuntimeError as rotate_err:
                        raise RuntimeError(str(rotate_err)) from e
                else:
                    # Error bukan rate limit, langsung lempar
                    raise

        raise RuntimeError(
            f"Embedding gagal setelah {max_retries} percobaan. Error terakhir: {last_error}"
        )

    def add_documents(self, doc_list: list, save_cache: bool = False):
        """
        Vektorisasi batch teks → tambahkan ke FAISS index.

        Args:
            doc_list:   List string teks chunk.
            save_cache: Jika True, simpan index ke disk setelah selesai.
        """
        if not doc_list:
            return

        embeddings = []
        for i, doc in enumerate(doc_list):
            emb = self.get_embedding(doc)
            embeddings.append(emb)
            self.documents.append(doc)

            # Progress log setiap 50 chunk
            if (i + 1) % 50 == 0:
                print(f"--> [EMBEDDING] Progress: {i + 1}/{len(doc_list)} chunks selesai.")

        embeddings_np = np.array(embeddings, dtype="float32")
        self.index.add(embeddings_np)

        if save_cache:
            self.save_index_to_disk()

    def reset_index(self):
        """Kosongkan FAISS index dan list dokumen di memori."""
        self.index     = faiss.IndexFlatIP(self.embedding_dim)
        self.documents = []

    # ------------------------------------------------------------------ #
    #  CORE: RETRIEVAL & GENERATION                                        #
    # ------------------------------------------------------------------ #

    def retrieve(self, query: str, k: int = 4) -> list:
        """[RETRIEVAL] Cari k-chunks paling relevan untuk query user."""
        if self.index.ntotal == 0:
            return []

        query_emb  = self.get_embedding(query)
        query_np   = np.array([query_emb], dtype="float32")
        actual_k   = min(k, self.index.ntotal)

        distances, indices = self.index.search(query_np, actual_k)

        retrieved = []
        for idx in indices[0]:
            if idx != -1 and idx < len(self.documents):
                retrieved.append(self.documents[idx])
        return retrieved

    def generate_answer(self, query: str, max_retries: int = None) -> str:
        """
        [GENERATION] Ambil konteks → susun prompt → generate jawaban Gemini.
        Otomatis fallback model jika model utama gagal.
        Otomatis rotasi API key jika kena rate limit 429.
        """
        if max_retries is None:
            max_retries = len(self.api_keys)

        context_docs = self.retrieve(query, k=4)
        context_text = ""
        for i, doc in enumerate(context_docs):
            context_text += f"\n[Referensi Dokumen {i+1}]:\n{doc}\n"

        system_instruction = (
            "Anda adalah Asisten Virtual Akademik Peminatan Ilmu Komputer FMIPA Universitas Halu Oleo (UHO). "
            "Tugas Anda memberikan jawaban yang sangat lengkap, jelas, ramah, dan akurat berdasarkan beberapa "
            "referensi dokumen yang diberikan di bawah ini. Sintesiskan semua informasi dari referensi tersebut "
            "untuk menjawab pertanyaan mahasiswa. Jika informasi tidak ditemukan di dokumen referensi, katakan "
            "dengan sopan bahwa Anda belum memiliki data tersebut secara pasti dan sarankan untuk menghubungi pihak jurusan."
        )

        prompt = f"""
        Kumpulan Referensi Akademik Aktual:
        {context_text}
        
        Pertanyaan Mahasiswa: {query}
        
        Jawaban Komprehensif:
        """

        models_to_try = ["gemini-2.5-flash", "gemini-1.5-flash"]

        for model_name in models_to_try:
            last_error = None
            for attempt in range(max_retries):
                try:
                    print(f"--> [AI INFO] Mencoba model '{model_name}' (key #{self._current_key_index + 1})...")
                    response = self.client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            temperature=0.2,
                        )
                    )
                    return response.text

                except Exception as e:
                    last_error = e
                    if self._is_rate_limit_error(e) and len(self.api_keys) > 1:
                        print(f"--> [GENERATION] Rate limit model '{model_name}' key #{self._current_key_index + 1}: {e}")
                        try:
                            self._rotate_key()
                        except RuntimeError:
                            break  # Tidak ada key cadangan, coba model berikutnya
                    else:
                        print(f"--> [GENERATION WARNING] Model '{model_name}' gagal: {e}. Beralih model...")
                        break  # Error non-rate-limit, coba model berikutnya

            if last_error:
                print(f"--> [GENERATION] Model '{model_name}' habis percobaan, beralih ke model cadangan.")

        return (
            "Mohon maaf, server kecerdasan buatan Gemini saat ini sedang mengalami lonjakan permintaan. "
            "Silakan kirim ulang pertanyaan Anda beberapa saat lagi."
        )
