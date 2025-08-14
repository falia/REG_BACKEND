# app.py — synchronous RAG endpoint (no Dynamo/async) with improved prompts
import json
import os
import re
import logging
from typing import Dict, Any, Optional, List
from datetime import datetime

from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from embedding_provider.embedding_provider import EmbeddingService

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Retrieval controls (env-tunable)
RETRIEVAL_LIMIT = int(os.environ.get("RETRIEVAL_LIMIT", "60"))          # hard cap on chunks
RETRIEVAL_MIN_SIMILARITY = float(os.environ.get("RETRIEVAL_MIN_SIMILARITY", "0.82"))
RERANK_CANDIDATES = int(os.environ.get("RERANK_CANDIDATES", "40"))
FINAL_CONTEXT_DOCS = int(os.environ.get("FINAL_CONTEXT_DOCS", "12"))

OPENAI_MAX_OUTPUT_TOKENS = int(os.environ.get("OPENAI_MAX_OUTPUT_TOKENS", "4000"))

# Globals
llm: Optional[ChatOpenAI] = None
embedding_service: Optional[EmbeddingService] = None


# ---------- utils ----------
def create_response(status_code: int, body: Dict[str, Any]) -> Dict[str, Any]:
    return {
        'statusCode': status_code,
        'headers': {
            'Content-Type': 'application/json',
            'Access-Control-Allow-Origin': '*',
            'Access-Control-Allow-Headers': 'Content-Type,X-Amz-Date,Authorization,X-Api-Key,X-Amz-Security-Token',
            'Access-Control-Allow-Methods': 'GET,POST,OPTIONS'
        },
        'body': json.dumps(body)
    }


def format_chat_history(chat_history: List[Dict[str, str]]) -> str:
    if not chat_history:
        return ""
    formatted_history = []
    for message in chat_history[-5:]:
        if 'role' in message and 'content' in message:
            role = message.get('role', 'user')
            content = message.get('content', '')
            if role == 'user':
                formatted_history.append(f"User: {content}")
            elif role == 'assistant':
                formatted_history.append(f"Assistant: {content}")
        elif 'user' in message or 'assistant' in message:
            user_content = message.get('user', '')
            assistant_content = message.get('assistant', '')
            if user_content:
                formatted_history.append(f"User: {user_content}")
            if assistant_content:
                formatted_history.append(f"Assistant: {assistant_content}")
    return "\n".join(formatted_history)


def extract_content_from_response(response: Any) -> str:
    if hasattr(response, 'content'):
        return response.content
    elif hasattr(response, 'text'):
        return response.text
    elif isinstance(response, str):
        return response
    return str(response)


def convert_to_langchain_documents(similar_docs: List[Any]) -> List[Document]:
    documents = []
    for doc_data in similar_docs:
        if isinstance(doc_data, tuple):
            doc_content, score = doc_data
            metadata = doc_content.get('metadata', {})
            metadata['score'] = score
            page_content = doc_content.get('content', doc_content.get('page_content', ''))
        else:
            page_content = doc_data.get('content', doc_data.get('page_content', ''))
            metadata = doc_data.get('metadata', {})
        documents.append(Document(page_content=page_content, metadata=metadata))
    return documents


def filter_and_limit_similar_docs(similar_docs, limit: int, min_similarity: float):
    # keep items with score >= threshold; unknown-score items kept with sentinel
    scored = []
    for item in similar_docs:
        if isinstance(item, tuple) and len(item) == 2:
            doc, score = item
            try:
                s = float(score) if score is not None else -1.0
            except Exception:
                s = -1.0
            scored.append((doc, s))
        else:
            scored.append((item if isinstance(item, dict) else {"content": str(item), "metadata": {}}, -1.0))
    scored.sort(key=lambda x: x[1], reverse=True)
    filtered = [(d, s) for (d, s) in scored if s >= min_similarity or s < 0]
    return filtered[:limit]


# ---------- prompts ----------
def prompt_rerank(query: str, snippets: List[str], history_context: str) -> str:
    numbered = "\n".join([f"{i+1}. {snip}" for i, snip in enumerate(snippets)])
    return f"""You are a domain expert in Luxembourg/European financial regulation (CSSF, ESMA, EBA, etc.).

{history_context}
Task: Rank the following snippets by relevance to the user query. Prefer:
- Direct mentions of the exact regulation, circular number, or requirement
- Newer/updated guidance over superseded text
- Precise definitions and binding obligations over generic text
- Avoid near-duplicates; keep the most comprehensive one higher

Return ONLY a JSON array of 1-based indices in descending relevance, e.g.:
[3, 1, 7, 2]

User query:
{query}

Snippets:
{numbered}
"""


def prompt_analyze_circular(title: str, content: str, history_context: str) -> str:
    return f"""You are a specialized assistant for Luxembourg and European financial regulations.

{history_context}
Analyze the CSSF circular "{title}" below and produce ONLY a valid JSON object with the following fields:
- "purpose_and_scope": short paragraph
- "key_obligations": 5-10 bullets (short, action-oriented)
- "definitions": 3-8 bullets of important terms/actors
- "key_dates": ISO dates if present; otherwise textual dates; 3-8 bullets
- "regulatory_status": one of ["in_force","amended","repealed","proposed","unknown"] with a brief note

Text:
\"\"\" 
{content}
\"\"\"
"""


def prompt_summarize_context(query: str, context: str, history_context: str) -> str:
    return f"""You are a specialized assistant for Luxembourg and European financial regulations.
Base your answer strictly on the provided context. If the answer is not in the context, say you cannot find it.

{history_context}
Context:
\"\"\"
{context}
\"\"\"

User question:
{query}

Return a concise, factual answer with:
- A 1-2 sentence summary
- 4-8 bullet points with concrete obligations, definitions or thresholds
- If relevant, a short "Notes" block mentioning applicability, exceptions, or transitional provisions.
"""


def prompt_compare_analyses(title1: str, analysis1: str, title2: str, analysis2: str, history_context: str) -> str:
    return f"""You are a specialized assistant for Luxembourg and European financial regulations.

{history_context}
Compare the two CSSF circular analyses and return ONLY a valid JSON object with these fields:
- "purpose_and_scope"
- "key_differences"
- "timeline_and_amendments"
- "institutional_impact"
- "recommendations"

\"\"\"{title1} Analysis (JSON)\"\"\"
{analysis1}

\"\"\"{title2} Analysis (JSON)\"\"\"
{analysis2}
"""


# ---------- comparator ----------
class CircularComparator:
    def __init__(self, embedding_service, llm):
        self.embedding_service = embedding_service
        self.llm = llm

    def find_circular_by_number(self, circular_number: str) -> List[Dict]:
        try:
            normalized_number = self._normalize_circular_number(circular_number)
            results = self.find_circular_by_number_adaptive(normalized_number)
            if results:
                return results

            semantic_results = self.embedding_service.search_similar_texts(
                query_text=f"CSSF circular {normalized_number}",
                top_k=200,
                with_scores=True
            )

            filtered_results = []
            for doc_data in semantic_results:
                if isinstance(doc_data, tuple):
                    doc_content, _ = doc_data
                else:
                    doc_content = doc_data

                metadata = doc_content.get('metadata', {})
                doc_type = metadata.get('document_type', '')
                doc_number = metadata.get('document_number', '')
                doc_id = metadata.get('doc_id', '')
                title = metadata.get('title', '')

                type_match = (doc_type == "CSSF circular" or 'CSSF' in title or 'circular' in title.lower())
                number_match = (
                    doc_number == normalized_number
                    or doc_id == normalized_number
                    or normalized_number in title
                    or normalized_number.replace('-', '/') in title
                )
                if type_match and number_match:
                    filtered_results.append(doc_content)

            return filtered_results
        except Exception:
            return []

    def process_comparison_query(self, query: str, chat_history: List[Dict[str, str]] = None) -> Dict[str, Any]:
        try:
            circular_numbers = self.extract_circular_numbers_from_query(query)
            if len(circular_numbers) < 2:
                return {
                    'answer': "I need at least two circular numbers to compare. Please specify both circulars (e.g., 'compare CSSF 16-635 and CSSF 12-539').",
                    'sources': [],
                    'pdfs': [],
                    'workflow': 'comparison_insufficient_numbers',
                    'found_numbers': circular_numbers,
                    'success': False
                }

            circular1_number, circular2_number = circular_numbers[0], circular_numbers[1]
            chunks1 = self.find_circular_by_number(circular1_number)
            chunks2 = self.find_circular_by_number(circular2_number)

            if not chunks1:
                return {'answer': f"Could not find circular {circular1_number} in the database.", 'pdfs': [], 'success': False}
            if not chunks2:
                return {'answer': f"Could not find circular {circular2_number} in the database.", 'pdfs': [], 'success': False}

            content1 = self._extract_content_from_chunks(chunks1)
            content2 = self._extract_content_from_chunks(chunks2)
            title1 = self._get_title_from_chunks(chunks1) or circular1_number
            title2 = self._get_title_from_chunks(chunks2) or circular2_number

            all_chunks = chunks1 + chunks2
            pdf_urls = self._extract_pdf_urls_from_chunks(all_chunks)
            source_urls = self._extract_source_urls_from_chunks(all_chunks)

            history_context = f"\n\nPrevious conversation context:\n{format_chat_history(chat_history)}\n" if chat_history else ""

            analysis1 = extract_content_from_response(self.llm.invoke(
                prompt_analyze_circular(title1, content1, history_context)
            ))
            analysis2 = extract_content_from_response(self.llm.invoke(
                prompt_analyze_circular(title2, content2, history_context)
            ))

            comparison_result = extract_content_from_response(self.llm.invoke(
                prompt_compare_analyses(title1, analysis1, title2, analysis2, history_context)
            ))

            return {
                'comparison': comparison_result,
                'pdfs': pdf_urls,
                'sources': source_urls,
                'circular1': circular1_number,
                'circular2': circular2_number,
                'circular1_title': title1,
                'circular2_title': title2,
                'workflow': 'comparison_completed',
                'success': True
            }
        except Exception as e:
            return {
                'answer': f"Error processing comparison: {str(e)}",
                'sources': [],
                'pdfs': [],
                'workflow': 'comparison_error',
                'success': False
            }

    # helpers
    def _extract_content_from_chunks(self, chunks: List[Dict]) -> str:
        parts = []
        for chunk in chunks:
            if isinstance(chunk, dict):
                content = chunk.get('content') or chunk.get('text') or chunk.get('page_content') or ''
                if content:
                    parts.append(content)
        return '\n\n'.join(parts)

    def _extract_source_urls_from_chunks(self, chunks: List[Dict]) -> List[str]:
        urls, seen = [], set()
        for chunk in chunks:
            metadata = chunk.get('metadata', {})
            top_related = metadata.get('top_related', [])
            if isinstance(top_related, list):
                for related_item in top_related:
                    if isinstance(related_item, dict) and 'url' in related_item:
                        url = related_item['url']
                        if url and url not in seen:
                            urls.append(url)
                            seen.add(url)
            if len(urls) >= 20:
                break
        return urls

    def _extract_pdf_urls_from_chunks(self, chunks: List[Dict]) -> List[Dict[str, str]]:
        pdfs, seen = [], set()
        for chunk in chunks:
            metadata = chunk.get('metadata', {})
            top_related = metadata.get('top_related', [])
            if isinstance(top_related, list):
                for related_item in top_related:
                    if isinstance(related_item, dict) and 'url' in related_item:
                        url = related_item['url']
                        content_type = related_item.get('content_type', '')
                        if url and url not in seen:
                            if (url.lower().endswith('.pdf') or 'pdf' in url.lower() or content_type == 'application/pdf'):
                                title = url.split('/')[-1].replace('.pdf', '').replace('_', ' ').title()
                                pdf_info = {
                                    'url': url,
                                    'title': title,
                                    'content_type': content_type,
                                    's3_uri': related_item.get('s3_uri', ''),
                                    'circular_number': metadata.get('document_number', ''),
                                    'document_type': metadata.get('document_type', ''),
                                    'publication_date': metadata.get('publication_date', ''),
                                    'crawl_session': metadata.get('crawl_session', '')
                                }
                                pdfs.append(pdf_info)
                                seen.add(url)
                                if len(pdfs) >= 10:
                                    break
            if len(pdfs) >= 10:
                break
        return pdfs

    def _get_title_from_chunks(self, chunks: List[Dict]) -> str:
        for chunk in chunks:
            metadata = chunk.get('metadata', {})
            if 'title' in metadata:
                return metadata['title']
        return None

    def extract_circular_numbers_from_query(self, query: str) -> List[str]:
        patterns = [
            r'CSSF\s+(\d{1,2}[-/]\d{3})',
            r'\b(\d{1,2}[-/]\d{3})\b',
            r'circular\s+(\d{1,2}[-/]\d{3})',
        ]
        found = set()
        q = query.lower()
        for pattern in patterns:
            matches = re.findall(pattern, q)
            for match in matches:
                norm = f"CSSF {match}".replace('/', '-') if not match.startswith('CSSF') else match.replace('/', '-')
                found.add(norm)
        return list(found)

    def _normalize_circular_number(self, circular_number: str) -> str:
        number = circular_number.strip().replace('/', '-')
        return number if number.startswith("CSSF") else f"CSSF {number}"

    def find_circular_by_number_adaptive(self, circular_number: str) -> List[Dict]:
        try:
            from pymilvus import Collection
            normalized = self._normalize_circular_number(circular_number)
            collection = Collection(self.embedding_service.milvus.collection_name)
            schema_fields = [f.name for f in collection.schema.fields]

            strategies = []
            if 'document_type' in schema_fields and 'document_number' in schema_fields:
                strategies.append(f'document_type == "CSSF circular" and document_number == "{normalized}"')
            if 'document_number' in schema_fields:
                strategies.append(f'document_number == "{normalized}"')
            if 'doc_id' in schema_fields:
                strategies.append(f'doc_id == "{normalized}"')
            if 'title' in schema_fields:
                for p in [normalized, normalized.replace('-', '/'), normalized.replace('CSSF ', '')]:
                    strategies.append(f'title like "%{p}%"')

            for expr in strategies:
                try:
                    results = collection.query(expr=expr, output_fields=["*"], limit=1000)
                    filtered = []
                    for res in results:
                        title = res.get('title', '')
                        doc_type = res.get('document_type', '')
                        doc_number = res.get('document_number', '')
                        doc_id = res.get('doc_id', '')
                        if ('CSSF' in title or 'circular' in title.lower() or doc_type == 'CSSF circular') and \
                           (doc_number == normalized or doc_id == normalized or normalized in title or normalized.replace('-', '/') in title):
                            filtered.append({
                                'content': res.get('text', ''),
                                'text': res.get('text', ''),
                                'metadata': {
                                    'doc_id': doc_id,
                                    'title': title,
                                    'document_type': doc_type,
                                    'document_number': doc_number,
                                    'lang': res.get('lang', ''),
                                    'url': res.get('url', ''),
                                    'publication_date': res.get('publication_date', '')
                                }
                            })
                    if filtered:
                        return filtered
                except Exception:
                    continue
            return []
        except Exception:
            return []


# ---------- init services ----------
def initialize_services():
    global llm, embedding_service

    if embedding_service is None:
        milvus_config = {
            'host': os.environ['MILVUS_HOST'],
            'port': int(os.environ['MILVUS_PORT']),
            'collection_name': os.environ.get('MILVUS_COLLECTION', 'rag_collection'),
            'connection_args': {
                "host": os.environ['MILVUS_HOST'],
                "port": int(os.environ['MILVUS_PORT'])
            }
        }

        embedding_service = EmbeddingService(
            use_remote=True,
            milvus_config=None,
            use_tei=True,
            endpoint_name=os.environ['SAGEMAKER_ENDPOINT_NAME'],
            region_name=os.environ['IRELAND_REGION'],
            max_batch_size=8
        )

        from milvus_provider.mivlus_provider import MilvusManager
        from pymilvus import utility

        host = milvus_config.get('host', 'localhost')
        port = milvus_config.get('port', '19530')
        collection_name = milvus_config.get('collection_name', 'cssf_documents_final_final')
        connection_args = milvus_config.get('connection_args', {"host": host, "port": int(port)})

        embedding_service.milvus = MilvusManager(
            connection_args=connection_args,
            collection_name=collection_name,
            host=host,
            port=port
        )

        try:
            if utility.has_collection(collection_name):
                embedding_service.milvus.create_collection(embedding_service.provider)
            else:
                embedding_service.milvus.create_collection_with_schema(
                    embedding_provider=embedding_service.provider,
                    vector_dim=1024
                )
        except Exception:
            embedding_service.milvus.create_collection(embedding_service.provider)

    if llm is None:
        llm_model = os.environ.get("OPENAI_MODEL", "gpt-5")
        global OPENAI_MAX_OUTPUT_TOKENS
        llm = ChatOpenAI(
            model=llm_model,


            max_tokens=int(os.environ.get("OPENAI_MAX_OUTPUT_TOKENS", str(OPENAI_MAX_OUTPUT_TOKENS))),

        )


# ---------- rerank & answer ----------
def rerank_documents_llm(query: str, documents: List[Document], chat_history: List[Dict[str, str]] = None) -> List[int]:
    if not documents:
        return []
    candidates = documents[:min(RERANK_CANDIDATES, len(documents))]
    snippets = [doc.page_content[:600].replace("\n", " ") for doc in candidates]
    history_context = f"\n\nPrevious conversation context:\n{format_chat_history(chat_history)}\n" if chat_history else ""
    prompt = prompt_rerank(query, snippets, history_context)
    try:
        resp = llm.invoke(prompt)
        content = extract_content_from_response(resp)
        match = re.search(r'\[\s*(?:\d+\s*(?:,\s*\d+\s*)*)\]', content)
        if not match:
            return list(range(len(candidates)))
        arr = json.loads(match.group())
        zero_based = []
        for x in arr:
            try:
                i = int(x) - 1
                if 0 <= i < len(candidates):
                    zero_based.append(i)
            except Exception:
                continue
        return zero_based if zero_based else list(range(len(candidates)))
    except Exception:
        return list(range(len(candidates)))


def build_answer_from_context(query: str, documents: List[Document], chat_history: List[Dict[str, str]] = None) -> Dict[str, Any]:
    order = rerank_documents_llm(query, documents, chat_history)
    ordered_docs = [documents[i] for i in order] if order else documents
    selected = ordered_docs[:min(FINAL_CONTEXT_DOCS, len(ordered_docs))]
    context = "\n\n".join([doc.page_content for doc in selected])
    history_context = f"\n\nPrevious conversation context:\n{format_chat_history(chat_history)}\n" if chat_history else ""
    answer_prompt = prompt_summarize_context(query, context, history_context)
    response = llm.invoke(answer_prompt)
    answer_text = extract_content_from_response(response)

    # sources from top_related
    source_urls, seen = [], set()
    for doc in selected:
        md = doc.metadata
        top_related = md.get('top_related', [])
        if isinstance(top_related, list):
            for related_item in top_related:
                if isinstance(related_item, dict) and 'url' in related_item:
                    url = related_item['url']
                    if url and url not in seen:
                        source_urls.append(url)
                        seen.add(url)
    return {
        'answer': answer_text,
        'sources': source_urls[:20],
        'success': True,
        'num_documents_used': len(selected),
        'retrieval_threshold_used': RETRIEVAL_MIN_SIMILARITY,
        'retrieval_limit_used': RETRIEVAL_LIMIT,
        'rerank_candidates': min(RERANK_CANDIDATES, len(documents))
    }


def process_query_sync(request_body: Dict[str, Any]) -> Dict[str, Any]:
    initialize_services()

    query = request_body.get('query', '').strip()
    if not query:
        return {'error': 'Query is required', 'success': False}

    max_results = request_body.get('max_results', 100)
    threshold = float(request_body.get('threshold', RETRIEVAL_MIN_SIMILARITY))
    chat_history = request_body.get('history', [])

    # comparison?
    ql = query.lower()
    comparison_keywords = ['compare', 'comparison', 'versus', 'vs', 'difference between', 'contrast']
    if any(k in ql for k in comparison_keywords):
        comparator = CircularComparator(embedding_service, llm)
        return comparator.process_comparison_query(query, chat_history)

    # retrieve
    top_k = max(max_results, RETRIEVAL_LIMIT)
    similar_docs = embedding_service.search_similar_texts(
        query_text=query,
        top_k=top_k,
        with_scores=True
    )

    filtered = filter_and_limit_similar_docs(similar_docs, RETRIEVAL_LIMIT, threshold)
    if not filtered:
        return {
            'answer': "No relevant documents passed the similarity threshold.",
            'sources': [],
            'success': True
        }

    documents = convert_to_langchain_documents([pair[0] for pair in filtered])
    return build_answer_from_context(query, documents, chat_history)


# ---------- endpoints ----------
def lambda_handler(event: Dict[str, Any], context: Any) -> Dict[str, Any]:
    try:
        http_method = event.get('httpMethod', '')
        path = event.get('path', '')

        if path == '/health' and http_method == 'GET':
            return handle_health_check()
        elif path == '/query' and http_method == 'POST':
            body = json.loads(event.get('body', '{}'))
            result = process_query_sync(body)
            return create_response(200 if result.get('success', False) else 400, result)
        elif path == '/debug' and http_method == 'GET':
            return handle_debug_request(event)
        elif path == '/env' and http_method == 'GET':
            return handle_env_debug()
        elif path == '/metadata' and http_method == 'GET':
            return handle_metadata_debug()
        elif http_method == 'OPTIONS':
            return create_response(200, {'ok': True})
        else:
            return create_response(404, {'error': 'Not Found'})
    except Exception as e:
        logger.exception("Unhandled error")
        return create_response(500, {'error': 'Internal Server Error', 'detail': str(e)})


def handle_health_check() -> Dict[str, Any]:
    return create_response(200, {
        'status': 'healthy',
        'timestamp': datetime.utcnow().isoformat(),
        'version': os.environ.get('VERSION_TIMESTAMP', 'unknown')
    })


def handle_env_debug() -> Dict[str, Any]:
    try:
        env_info = {
            'SAGEMAKER_ENDPOINT_NAME': os.environ.get('SAGEMAKER_ENDPOINT_NAME'),
            'MILVUS_HOST': os.environ.get('MILVUS_HOST'),
            'MILVUS_PORT': os.environ.get('MILVUS_PORT'),
            'MILVUS_COLLECTION': os.environ.get('MILVUS_COLLECTION'),
            'OPENAI_MODEL': os.environ.get('OPENAI_MODEL'),
            'OPENAI_BASE_URL': os.environ.get('OPENAI_BASE_URL'),
            'AZURE_OPENAI_ENDPOINT': os.environ.get('AZURE_OPENAI_ENDPOINT'),
            'OPENAI_API_VERSION': os.environ.get('OPENAI_API_VERSION'),
            'IRELAND_REGION': os.environ.get('IRELAND_REGION'),
        }
        return create_response(200, env_info)
    except Exception as e:
        return create_response(500, {'error': f'Environment debug failed: {str(e)}'})


def handle_metadata_debug() -> Dict[str, Any]:
    try:
        initialize_services()
        sample_docs = embedding_service.search_similar_texts(
            query_text="CSSF",
            top_k=5,
            with_scores=True
        )

        metadata_info = {
            'total_docs_sampled': len(sample_docs),
            'sample_metadata_fields': [],
            'field_examples': {}
        }

        for i, doc_data in enumerate(sample_docs[:3]):
            if isinstance(doc_data, tuple):
                doc_content, score = doc_data
            else:
                doc_content = doc_data

            metadata = doc_content.get('metadata', {})
            metadata_info['sample_metadata_fields'].append({f'doc_{i}': list(metadata.keys())})

            for field, value in metadata.items():
                if field not in metadata_info['field_examples']:
                    metadata_info['field_examples'][field] = []
                if len(metadata_info['field_examples'][field]) < 3:
                    metadata_info['field_examples'][field].append(str(value)[:100])

        return create_response(200, metadata_info)

    except Exception as e:
        return create_response(500, {'error': f'Metadata debug failed: {str(e)}'})


def handle_debug_request(event: Dict[str, Any]) -> Dict[str, Any]:
    try:
        initialize_services()
        info = debug_collection_info(embedding_service)
        return create_response(200, info)
    except Exception as e:
        return create_response(500, {'error': f'Debug failed: {str(e)}'})


def debug_collection_info(embedding_service) -> Dict[str, Any]:
    try:
        from pymilvus import Collection, utility
        collection_name = embedding_service.milvus.collection_name
        debug_info = {
            'collection_name': collection_name,
            'collection_exists': utility.has_collection(collection_name),
            'available_collections': utility.list_collections(),
        }
        if debug_info['collection_exists']:
            collection = Collection(collection_name)
            schema = collection.schema
            debug_info.update({
                'is_loaded': collection.is_loaded,
                'num_entities': collection.num_entities,
                'fields': [
                    {
                        'name': field.name,
                        'type': str(field.dtype),
                        'is_primary': field.is_primary,
                        'max_length': getattr(field, 'max_length', None)
                    }
                    for field in schema.fields
                ],
                'field_names': [field.name for field in schema.fields]
            })
            try:
                test_results = collection.query(expr="pk >= 0", output_fields=["pk"], limit=1)
                debug_info['can_query'] = True
                debug_info['sample_result_keys'] = list(test_results[0].keys()) if test_results else []
            except Exception as e:
                debug_info['can_query'] = False
                debug_info['query_error'] = str(e)
        return debug_info
    except Exception as e:
        return {'error': str(e)}


# ---------- local test ----------
if __name__ == "__main__":
    os.environ.setdefault('SAGEMAKER_ENDPOINT_NAME', 'embedding-endpoint')
    os.environ.setdefault('MILVUS_HOST', '54.217.166.223')
    os.environ.setdefault('MILVUS_PORT', '19530')
    os.environ.setdefault('MILVUS_COLLECTION', 'CG_DEMO')
    os.environ.setdefault('IRELAND_REGION', 'eu-west-1')
    os.environ.setdefault('OPENAI_MODEL', 'gpt-5')
    os.environ.setdefault('RETRIEVAL_LIMIT', '60')
    os.environ.setdefault('RETRIEVAL_MIN_SIMILARITY', '0.82')
    os.environ.setdefault('OPENAI_MAX_OUTPUT_TOKENS', '4000')

    event = {
        "httpMethod": "POST",
        "path": "/query",
        "body": json.dumps({
            "query": "What is the latest circular on outsourcing?",
            "max_results": 100,
            "threshold": 0.82,
            "history": [
                {"user": "What are CSSF circulars?", "assistant": "They are regulatory guidelines..."}
            ]
        })
    }
    print(json.dumps(lambda_handler(event, None), indent=2))
