import spacy


class SentenceChunker:

    def __init__(self, chunk_size: int = 500, overlap: int = 80):
        self.chunk_size = chunk_size
        self.overlap_words = overlap
        # Load spaCy with only sentencizer for speed
        self.nlp = spacy.blank("en")
        self.nlp.add_pipe("sentencizer")

    def chunk(self, doc_data: dict) -> list[dict]:
        doc_id = doc_data["doc_id"]
        raw_text = doc_data["raw_text"]
        filename = doc_data.get("filename", "")

        doc = self.nlp(raw_text)
        sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]

        chunks = []
        chunk_index = 0
        i = 0
        char_offset = 0

        while i < len(sentences):
            current_sentences = []
            current_words = 0
            start_char = raw_text.find(sentences[i], char_offset)
            if start_char == -1:
                start_char = char_offset

            j = i
            while j < len(sentences):
                sent = sentences[j]
                word_count = int(len(sent.split()) * 1.3)  # approx token count
                if current_words + word_count > self.chunk_size and current_sentences:
                    break
                current_sentences.append(sent)
                current_words += word_count
                j += 1

            if not current_sentences:
                # Single sentence exceeds chunk_size — include it anyway
                current_sentences = [sentences[i]]
                j = i + 1

            chunk_text = " ".join(current_sentences)
            end_char = start_char + len(chunk_text)

            chunks.append({
                "chunk_id": f"{doc_id}_chunk_{chunk_index:04d}",
                "doc_id": doc_id,
                "chunk_index": chunk_index,
                "text": chunk_text,
                "word_count": len(chunk_text.split()),
                "sentences": len(current_sentences),
                "start_char": start_char,
                "end_char": end_char,
                "source": "REPORT_NLP",
            })

            chunk_index += 1
            char_offset = end_char

            # Calculate overlap: step back some sentences
            overlap_words_count = 0
            overlap_start = j - 1
            while overlap_start > i and overlap_words_count < self.overlap_words:
                overlap_words_count += len(sentences[overlap_start].split())
                overlap_start -= 1
            i = max(i + 1, overlap_start + 1)

        avg_words = sum(c["word_count"] for c in chunks) // max(len(chunks), 1)
        print(f"Chunked {filename} into {len(chunks)} chunks (avg {avg_words} words each)")
        return chunks
