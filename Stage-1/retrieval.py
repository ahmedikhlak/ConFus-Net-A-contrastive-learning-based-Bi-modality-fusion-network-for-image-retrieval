import faiss
import torch
import numpy as np


class RetrievalModule:

    def __init__(
        self,
        faiss_index_path,
        database
    ):

        self.index = faiss.read_index(
            faiss_index_path
        )

        self.database = database

    def _prepare_query(
        self,
        query_embedding
    ):
        """
        Convert query embedding to NumPy float32
        and L2-normalize it.
        """

        if isinstance(
            query_embedding,
            torch.Tensor
        ):

            query_embedding = (
                query_embedding
                .detach()
                .cpu()
                .numpy()
            )

        query_embedding = (
            query_embedding
            .astype(np.float32)
        )

        # Ensure shape = [1, embedding_dim]
        if query_embedding.ndim == 1:

            query_embedding = (
                query_embedding.reshape(
                    1,
                    -1
                )
            )

        # L2 normalization
        norms = np.linalg.norm(
            query_embedding,
            axis=1,
            keepdims=True
        )

        query_embedding = (
            query_embedding
            / np.maximum(
                norms,
                1e-12
            )
        )

        return query_embedding

    def retrieve(
        self,
        query_embedding,
        top_k=15,
        return_embeddings=True
    ):
        """
        Retrieve Top-K CC3M image-concept pairs.

        Returns a list of dictionaries containing:

            image_name
            caption
            score
            index
            embedding
        """

        
        # Prepare query
        

        query_embedding = (
            self._prepare_query(
                query_embedding
            )
        )

        
        # Prevent requesting more results
        # than available in the index
        

        actual_top_k = min(
            top_k,
            self.index.ntotal
        )

        
        # FAISS search
        

        scores, indices = (
            self.index.search(
                query_embedding,
                actual_top_k
            )
        )

        
        # Build retrieval results
        

        results = []

        for score, idx in zip(
            scores[0],
            indices[0]
        ):

            # Safety check
            if idx < 0:
                continue

            
            # Database record
            

            item = self.database[
                int(idx)
            ]

            
            # Result object
            

            result = {

                "caption":
                    item["caption"],

                "image_name":
                    item["image_name"],

                "score":
                    float(score),

                "index":
                    int(idx)
            }

            
            # Retrieve actual indexed embedding
            
            if return_embeddings:

                embedding = (
                    self.index.reconstruct(
                        int(idx)
                    )
                )

                result[
                    "embedding"
                ] = embedding.astype(
                    np.float32
                )

            results.append(
                result
            )

        return results
