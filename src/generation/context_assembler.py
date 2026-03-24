class ContextAssembler:

    MAX_TOKENS = 6000  # approximate character limit (~4 chars/token)
    MAX_CHARS = MAX_TOKENS * 4

    def assemble(self, reranked: list[dict], query: str) -> str:
        mitre_candidates = [r for r in reranked if r.get("metadata", {}).get("source") == "MITRE_STIX"]
        report_candidates = [r for r in reranked if r.get("metadata", {}).get("source") == "REPORT_NLP"]
        graph_candidates = [r for r in reranked if r.get("channel") == "graph"]

        blocks = []

        # BLOCK 1: MITRE ATT&CK Intelligence
        if mitre_candidates:
            block = ["=== BLOCK 1: MITRE ATT&CK Intelligence (Source: MITRE ATT&CK v16, Confidence: HIGH) ==="]
            for c in mitre_candidates:
                meta = c.get("metadata", {})
                score = c.get("colbert_score", c.get("rrf_score", 0))
                mitre_id = meta.get("mitre_id", "")
                name = meta.get("name", "")
                node_type = meta.get("node_type", "Unknown")
                text = meta.get("text_preview", "")
                block.append(f"[{mitre_id}] {name} | Type: {node_type} | ColBERT Score: {score:.2f}")
                if text:
                    block.append(text)
                block.append("---")
            blocks.append("\n".join(block))

        # BLOCK 2: Threat Report Intelligence
        if report_candidates:
            doc_ids = set(r.get("metadata", {}).get("doc_id", "unknown") for r in report_candidates)
            doc_label = ", ".join(doc_ids)
            block = [f"=== BLOCK 2: Threat Report Intelligence (Source: {doc_label}, Confidence: MEDIUM-HIGH) ==="]
            for c in report_candidates:
                meta = c.get("metadata", {})
                chunk_id = meta.get("chunk_id", c.get("id", ""))
                score = c.get("colbert_score", c.get("rrf_score", 0))
                text = meta.get("text_preview", "")
                block.append(f"[Chunk {chunk_id} | ColBERT: {score:.2f}]")
                if text:
                    block.append(text)
                block.append("---")
            blocks.append("\n".join(block))

        # BLOCK 3: Graph Relationship Context
        if graph_candidates:
            block = ["=== BLOCK 3: Graph Relationship Context (Source: Neo4j KG) ==="]
            for c in graph_candidates:
                meta = c.get("metadata", {})
                text = meta.get("text", meta.get("text_preview", ""))
                if text:
                    block.append(text)
            blocks.append("\n".join(block))

        full_context = "\n\n".join(blocks)

        # Trim if over character limit
        if len(full_context) > self.MAX_CHARS:
            full_context = full_context[:self.MAX_CHARS] + "\n\n[Context trimmed for length]"

        return full_context
