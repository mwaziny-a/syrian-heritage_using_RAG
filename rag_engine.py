import os
import shutil
from pathlib import Path
from typing import List, Dict, Any, Tuple

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv(override=True)


class RAGEngine:
    def __init__(
        self,
        persist_directory: str = ".chroma",
        chunk_size: int = 1200,
        chunk_overlap: int = 150,
        collection_name: str = "pdf_knowledge_base",
    ):
        self.persist_directory = persist_directory
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.collection_name = collection_name

        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise ValueError("OPENAI_API_KEY غير موجود في ملف .env")

        self.embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            api_key=api_key,
        )

        self.llm = ChatOpenAI(
            model="gpt-5.4-mini",
            temperature=0.2,
            api_key=api_key,
        )

        self.vectorstore = None

    def reset_vectorstore(self) -> None:
        if os.path.exists(self.persist_directory):
            shutil.rmtree(self.persist_directory, ignore_errors=True)
        self.vectorstore = None

    def load_pdfs_from_directory(self, pdf_dir: str) -> List[Any]:
        pdf_path = Path(pdf_dir)
        all_docs = []

        if not pdf_path.exists():
            return all_docs

        for file in pdf_path.glob("*.pdf"):
            loader = PyPDFLoader(str(file))
            docs = loader.load()
            all_docs.extend(docs)

        return all_docs

    def build_index(self, pdf_dir: str) -> Tuple[int, int]:
        documents = self.load_pdfs_from_directory(pdf_dir)

        if not documents:
            raise ValueError("لم يتم العثور على ملفات PDF داخل مجلد data.")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        chunks = text_splitter.split_documents(documents)

        self.reset_vectorstore()

        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=self.persist_directory,
            collection_name=self.collection_name,
        )

        return len(documents), len(chunks)

    def load_existing_vectorstore(self) -> bool:
        if not os.path.exists(self.persist_directory):
            return False

        try:
            self.vectorstore = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings,
                collection_name=self.collection_name,
            )
            return True
        except Exception:
            self.vectorstore = None
            return False

    def _retrieve_pdf_context(
        self,
        query: str,
        k: int = 4,
        relevance_threshold: float = 0.35,
    ) -> Tuple[List[Any], bool]:
        if self.vectorstore is None:
            loaded = self.load_existing_vectorstore()
            if not loaded:
                return [], False

        try:
            results = self.vectorstore.similarity_search_with_relevance_scores(query, k=k)
            filtered_docs = []

            for doc, score in results:
                if score is not None and score >= relevance_threshold:
                    filtered_docs.append(doc)

            if filtered_docs:
                return filtered_docs, True
        except Exception:
            pass

        try:
            docs = self.vectorstore.similarity_search(query, k=k)
            if docs:
                return docs, True
        except Exception:
            pass

        return [], False

    @staticmethod
    def _format_pdf_context(docs: List[Any]) -> str:
        if not docs:
            return "لا يوجد محتوى مسترجع من ملفات PDF."

        blocks = []
        for i, doc in enumerate(docs, start=1):
            source = os.path.basename(doc.metadata.get("source", "unknown"))
            page = doc.metadata.get("page", "N/A")
            content = doc.page_content.strip()

            blocks.append(
                f"[PDF-{i}] المصدر: {source} | الصفحة: {page}\n{content}"
            )

        return "\n\n".join(blocks)

    @staticmethod
    def _unique_pdf_sources(docs: List[Any]) -> List[Dict[str, Any]]:
        seen = set()
        sources = []

        for doc in docs:
            source = os.path.basename(doc.metadata.get("source", "unknown"))
            page = doc.metadata.get("page", "N/A")
            key = (source, page)

            if key not in seen:
                seen.add(key)
                sources.append({"source": source, "page": page})

        return sources

    def answer(self, query: str) -> Dict[str, Any]:
        if not query or not query.strip():
            raise ValueError("السؤال فارغ.")

        pdf_docs, used_pdf = self._retrieve_pdf_context(
            query=query,
            k=4,
            relevance_threshold=0.35,
        )

        if not used_pdf or not pdf_docs:
            return {
                "answer": (
                    "لم أجد جوابًا كافيًا داخل ملفات PDF الموجودة في مجلد data.\n\n"
                    "جرّب إعادة صياغة السؤال، أو أضف ملفات PDF تحتوي على المعلومة المطلوبة."
                ),
                "mode": "no_answer",
                "pdf_sources": [],
            }

        pdf_context = self._format_pdf_context(pdf_docs)

        prompt = f"""
أنت مساعد عربي ذكي.
مهمتك أن تجيب اعتمادًا فقط على محتوى ملفات PDF المرفوعة من المستخدم.

القواعد:
- اعتمد فقط على المحتوى المسترجع من PDF.
- لا تخترع معلومات غير موجودة.
- إذا كانت المعلومة جزئية أو غير مؤكدة، قل ذلك بوضوح.
- أجب بشكل واضح ومباشر.
- لا تستخدم أي معرفة خارج النص المعروض لك.
- في نهاية الإجابة أضف سطرًا قصيرًا: مصدر الإجابة: PDF

سؤال المستخدم:
{query}

المحتوى المسترجع من ملفات PDF:
{pdf_context}
"""

        response = self.llm.invoke(prompt)

        return {
            "answer": response.content,
            "mode": "pdf",
            "pdf_sources": self._unique_pdf_sources(pdf_docs),
        }