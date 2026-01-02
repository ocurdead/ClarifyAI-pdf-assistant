import PyPDF2
from pdf2image import convert_from_path
import pytesseract
from typing import List, Dict
import os


class PDFProcessor:
    def __init__(self):
        pass

    def extract_text_from_pdf(self, pdf_path: str) -> List[Dict[str, any]]:
        pages_data = []
        
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                for page_num in range(len(pdf_reader.pages)):
                    page = pdf_reader.pages[page_num]
                    text = page.extract_text()
                    
                    if text.strip():
                        pages_data.append({
                            'page_number': page_num + 1,
                            'text': text,
                            'document': os.path.basename(pdf_path)
                        })
                    else:
                        ocr_text = self._ocr_page(pdf_path, page_num)
                        if ocr_text.strip():
                            pages_data.append({
                                'page_number': page_num + 1,
                                'text': ocr_text,
                                'document': os.path.basename(pdf_path)
                            })
        except Exception as e:
            raise Exception(f"Error processing PDF: {str(e)}")
        
        return pages_data

    def _ocr_page(self, pdf_path: str, page_num: int) -> str:
        try:
            images = convert_from_path(
                pdf_path,
                first_page=page_num + 1,
                last_page=page_num + 1,
                dpi=300
            )
            
            if images:
                text = pytesseract.image_to_string(images[0])
                return text
            return ""
        except Exception as e:
            print(f"OCR failed for page {page_num}: {str(e)}")
            return ""

    def chunk_text(self, pages_data: List[Dict[str, any]], chunk_size: int, overlap: int) -> List[Dict[str, any]]:
        chunks = []
        
        for page_data in pages_data:
            text = page_data['text']
            page_num = page_data['page_number']
            document = page_data['document']
            
            words = text.split()
            
            for i in range(0, len(words), chunk_size - overlap):
                chunk_words = words[i:i + chunk_size]
                chunk_text = ' '.join(chunk_words)
                
                if chunk_text.strip():
                    chunks.append({
                        'text': chunk_text,
                        'page_number': page_num,
                        'document': document,
                        'chunk_id': len(chunks)
                    })
        
        return chunks
