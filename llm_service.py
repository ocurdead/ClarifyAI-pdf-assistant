from groq import Groq
from typing import List, Dict
from config import settings


class LLMService:
    def __init__(self):
        self.client = Groq(api_key=settings.groq_api_key)
        self.model = settings.llm_model

    def generate_answer(self, question: str, context_chunks: List[Dict[str, any]]) -> Dict[str, any]:
        if not context_chunks:
            return {
                "answer": "I cannot answer this question as I don't have relevant information in the provided documents.",
                "citations": [],
                "confidence": "none"
            }
        
        context_text = self._format_context(context_chunks)
        
        prompt = f"""You are a precise question-answering system. You MUST follow these rules strictly:

1. Answer ONLY using information from the context provided below
2. If the context doesn't contain the answer, respond with: "I cannot answer this question based on the provided documents."
3. Include specific citations in your answer using [Document: filename, Page: X] format
4. Do NOT use any external knowledge or make assumptions
5. Be concise and accurate

Context:
{context_text}

Question: {question}

Answer with citations:"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful assistant that answers questions strictly based on provided context. You never make up information or use knowledge outside the given context. You always provide citations."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=settings.temperature,
                max_tokens=settings.max_tokens
            )
            
            answer_text = response.choices[0].message.content
            
            citations = self._extract_citations(context_chunks)
            
            confidence = self._calculate_confidence(answer_text)
            
            return {
                "answer": answer_text,
                "citations": citations,
                "confidence": confidence
            }
        
        except Exception as e:
            raise Exception(f"LLM API call failed: {str(e)}")

    def _format_context(self, chunks: List[Dict[str, any]]) -> str:
        formatted = []
        for i, chunk in enumerate(chunks, 1):
            formatted.append(
                f"[{i}] Document: {chunk['document']}, Page: {chunk['page_number']}\n{chunk['text']}\n"
            )
        return "\n".join(formatted)

    def _extract_citations(self, chunks: List[Dict[str, any]]) -> List[Dict[str, any]]:
        citations = []
        seen = set()
        
        for chunk in chunks:
            key = (chunk['document'], chunk['page_number'])
            if key not in seen:
                citations.append({
                    "document": chunk['document'],
                    "page": chunk['page_number']
                })
                seen.add(key)
        
        return citations

    def _calculate_confidence(self, answer: str) -> str:
        answer_lower = answer.lower()
        
        no_answer_phrases = [
            "cannot answer",
            "don't have",
            "not found",
            "no information",
            "unable to answer"
        ]
        
        if any(phrase in answer_lower for phrase in no_answer_phrases):
            return "none"
        
        if len(answer.split()) < 20:
            return "low"
        elif len(answer.split()) < 50:
            return "medium"
        else:
            return "high"
