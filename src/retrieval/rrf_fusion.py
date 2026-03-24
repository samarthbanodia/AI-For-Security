class RRFusion:

    K: int = 60  # standard RRF constant

    def fuse(
        self,
        sparse_results: list[dict],
        dense_results: list[dict],
        graph_results: list[dict],
        weights: dict,
    ) -> list[dict]:
        w_sparse = weights.get("sparse", 0.33)
        w_dense = weights.get("dense", 0.33)
        w_graph = weights.get("graph", 0.34)

        # Build rank lookup dicts — fall back to list position if "rank" key absent
        sparse_rank = {r["id"]: r.get("rank", i + 1) for i, r in enumerate(sparse_results)}
        dense_rank  = {r["id"]: r.get("rank", i + 1) for i, r in enumerate(dense_results)}
        graph_rank  = {r["id"]: r.get("rank", i + 1) for i, r in enumerate(graph_results)}

        # Collect all unique IDs and their metadata
        all_ids = set(sparse_rank) | set(dense_rank) | set(graph_rank)

        # Build metadata lookup (first channel that has it wins)
        meta_lookup: dict[str, dict] = {}
        for r in sparse_results + dense_results + graph_results:
            if r["id"] not in meta_lookup:
                meta_lookup[r["id"]] = r.get("metadata", {})

        fused = []
        for doc_id in all_ids:
            sr = sparse_rank.get(doc_id, 10000)
            dr = dense_rank.get(doc_id, 10000)
            gr = graph_rank.get(doc_id, 10000)

            rrf_score = (
                w_sparse * (1.0 / (self.K + sr))
                + w_dense * (1.0 / (self.K + dr))
                + w_graph * (1.0 / (self.K + gr))
            )

            channels_found = []
            if sr < 10000:
                channels_found.append("sparse")
            if dr < 10000:
                channels_found.append("dense")
            if gr < 10000:
                channels_found.append("graph")

            fused.append({
                "id": doc_id,
                "rrf_score": rrf_score,
                "channels_found": channels_found,
                "metadata": meta_lookup.get(doc_id, {}),
                "sparse_rank": sr if sr < 10000 else None,
                "dense_rank": dr if dr < 10000 else None,
                "graph_rank": gr if gr < 10000 else None,
            })

        fused.sort(key=lambda x: x["rrf_score"], reverse=True)

        channel_overlap = sum(1 for r in fused if len(r["channels_found"]) == 3)

        print(
            f"RRF fusion: {len(sparse_results)} + {len(dense_results)} + {len(graph_results)} "
            f"-> {len(fused)} unique candidates"
        )
        print(f"Multi-channel overlap: {channel_overlap} documents found by all 3 channels")

        return fused
