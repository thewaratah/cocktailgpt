"""
Local document ingestion system for CocktailGPT.
Processes PDFs and text files from a local directory.
"""
import os
import hashlib
import json
from pathlib import Path
from typing import List, Optional
from tqdm import tqdm

from chromadb import PersistentClient
from utils import extract_text_from_pdf, clean_text, chunk_text


DOCS_DIR = os.getenv("DOCS_DIR", "./documents")
CHROMA_PATH = os.getenv("CHROMA_PATH", "/tmp/chroma_store")
INGESTED_TRACKER = "./ingested_local.json"


class LocalIngestion:
    """Handles ingestion of documents from local filesystem."""

    def __init__(self, docs_dir: str = DOCS_DIR, chroma_path: str = CHROMA_PATH):
        self.docs_dir = Path(docs_dir)
        self.docs_dir.mkdir(exist_ok=True, parents=True)

        self.client = PersistentClient(path=chroma_path)
        self.collection = self.client.get_or_create_collection("cocktailgpt")

        # Load ingestion tracker
        self.ingested = self._load_tracker()

    def _load_tracker(self) -> dict:
        """Load the tracker of ingested files."""
        if os.path.exists(INGESTED_TRACKER):
            with open(INGESTED_TRACKER) as f:
                return json.load(f)
        return {}

    def _save_tracker(self):
        """Save the ingestion tracker."""
        with open(INGESTED_TRACKER, 'w') as f:
            json.dump(self.ingested, f, indent=2)

    def _get_file_hash(self, filepath: Path) -> str:
        """Get hash of file for change detection."""
        hasher = hashlib.sha256()
        with open(filepath, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                hasher.update(chunk)
        return hasher.hexdigest()

    def _should_ingest(self, filepath: Path) -> bool:
        """Check if file should be ingested (new or modified)."""
        filename = str(filepath)
        if filename not in self.ingested:
            return True

        current_hash = self._get_file_hash(filepath)
        return current_hash != self.ingested[filename].get('hash')

    def ingest_file(self, filepath: Path, force: bool = False) -> bool:
        """
        Ingest a single file into the vector store.

        Args:
            filepath: Path to the document
            force: Force re-ingestion even if already processed

        Returns:
            True if ingested successfully
        """
        try:
            if not force and not self._should_ingest(filepath):
                print(f"⏩ Skipping {filepath.name} (already ingested)")
                return False

            print(f"📄 Processing {filepath.name}...")

            # Extract text based on file type
            if filepath.suffix.lower() == '.pdf':
                with open(filepath, 'rb') as f:
                    text = extract_text_from_pdf(f)
            elif filepath.suffix.lower() in ['.txt', '.md', '.csv']:
                with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                    text = f.read()
            else:
                print(f"⚠️  Unsupported file type: {filepath.suffix}")
                return False

            # Clean and chunk
            clean = clean_text(text)
            chunks = chunk_text(clean)

            if not chunks:
                print(f"⚠️  No content extracted from {filepath.name}")
                return False

            # Prepare for ChromaDB
            valid_docs = []
            valid_metadatas = []
            valid_ids = []

            for i, chunk in enumerate(chunks):
                chunk_id = hashlib.sha256((str(filepath.name) + str(i)).encode()).hexdigest()
                valid_docs.append(chunk)
                valid_metadatas.append({
                    "source": filepath.name,
                    "path": str(filepath),
                    "chunk": i,
                    "total_chunks": len(chunks)
                })
                valid_ids.append(chunk_id)

            # Delete existing chunks for this file
            try:
                self.collection.delete(ids=valid_ids)
            except:
                pass

            # Add in batches
            batch_size = 20
            for i in range(0, len(valid_docs), batch_size):
                self.collection.add(
                    documents=valid_docs[i:i+batch_size],
                    metadatas=valid_metadatas[i:i+batch_size],
                    ids=valid_ids[i:i+batch_size]
                )

            # Update tracker
            self.ingested[str(filepath)] = {
                'hash': self._get_file_hash(filepath),
                'chunks': len(chunks),
                'ingested_at': str(Path(filepath).stat().st_mtime)
            }
            self._save_tracker()

            print(f"✅ Ingested {filepath.name} ({len(chunks)} chunks)")
            return True

        except Exception as e:
            print(f"❌ Error processing {filepath.name}: {e}")
            return False

    def ingest_directory(self, force: bool = False, extensions: Optional[List[str]] = None):
        """
        Ingest all supported documents from the documents directory.

        Args:
            force: Force re-ingestion of all files
            extensions: List of file extensions to process (default: ['.pdf', '.txt', '.md', '.csv'])
        """
        if extensions is None:
            extensions = ['.pdf', '.txt', '.md', '.csv']

        # Find all matching files
        files = []
        for ext in extensions:
            files.extend(self.docs_dir.rglob(f"*{ext}"))

        if not files:
            print(f"⚠️  No documents found in {self.docs_dir}")
            print(f"💡 Add PDF, TXT, MD, or CSV files to {self.docs_dir} and run again.")
            return

        print(f"📚 Found {len(files)} documents to process")

        success_count = 0
        skip_count = 0

        for filepath in tqdm(files, desc="Ingesting documents"):
            if self.ingest_file(filepath, force=force):
                success_count += 1
            else:
                skip_count += 1

        print(f"\n✅ Ingestion complete!")
        print(f"   • {success_count} files ingested")
        print(f"   • {skip_count} files skipped")
        print(f"   • Total chunks in collection: {self.collection.count()}")

    def list_sources(self) -> List[dict]:
        """List all ingested sources with metadata."""
        sources = []
        for filepath, meta in self.ingested.items():
            sources.append({
                'file': Path(filepath).name,
                'path': filepath,
                'chunks': meta.get('chunks', 0),
                'ingested_at': meta.get('ingested_at', 'unknown')
            })
        return sorted(sources, key=lambda x: x['file'])

    def remove_source(self, filename: str):
        """Remove a source from the vector store."""
        # Find all chunk IDs for this source
        results = self.collection.get(
            where={"source": filename}
        )

        if results and results.get('ids'):
            self.collection.delete(ids=results['ids'])
            print(f"🗑️  Removed {len(results['ids'])} chunks from {filename}")

            # Update tracker
            for key in list(self.ingested.keys()):
                if Path(key).name == filename:
                    del self.ingested[key]
            self._save_tracker()
        else:
            print(f"⚠️  No chunks found for {filename}")

    def get_stats(self) -> dict:
        """Get ingestion statistics."""
        total_chunks = sum(meta.get('chunks', 0) for meta in self.ingested.values())
        return {
            'total_files': len(self.ingested),
            'total_chunks': total_chunks,
            'collection_count': self.collection.count(),
            'sources': self.list_sources()
        }


def main():
    """CLI for local ingestion."""
    import argparse

    parser = argparse.ArgumentParser(description="CocktailGPT Local Document Ingestion")
    parser.add_argument('--force', action='store_true', help='Force re-ingestion of all files')
    parser.add_argument('--list', action='store_true', help='List ingested sources')
    parser.add_argument('--stats', action='store_true', help='Show ingestion statistics')
    parser.add_argument('--remove', type=str, help='Remove a source by filename')
    parser.add_argument('--docs-dir', type=str, default=DOCS_DIR, help='Documents directory')

    args = parser.parse_args()

    ingestion = LocalIngestion(docs_dir=args.docs_dir)

    if args.list:
        sources = ingestion.list_sources()
        print("\n📚 Ingested Sources:")
        for src in sources:
            print(f"  • {src['file']} ({src['chunks']} chunks)")

    elif args.stats:
        stats = ingestion.get_stats()
        print("\n📊 Ingestion Statistics:")
        print(f"  • Total files: {stats['total_files']}")
        print(f"  • Total chunks: {stats['total_chunks']}")
        print(f"  • Collection count: {stats['collection_count']}")

    elif args.remove:
        ingestion.remove_source(args.remove)

    else:
        print(f"\n🚀 Starting document ingestion from {args.docs_dir}")
        ingestion.ingest_directory(force=args.force)


if __name__ == "__main__":
    main()
