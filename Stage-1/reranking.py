import numpy as np
import torch


class ReverseReranker:
    """
    Reverse re-ranking for KES.

    Input:
        Top-15 results returned by RetrievalModule

    Output:
        Top-5 re-ranked image-concept pairs
    """

    def __init__(
        self,
        retrieval_top_k=15,
        final_top_k=5
    ):

        self.retrieval_top_k = retrieval_top_k
        self.final_top_k = final_top_k

    def _to_numpy(self, features):
        """
        Convert tensor / array to NumPy float32.
        """

        if isinstance(
            features,
            torch.Tensor
        ):

            features = (
                features
                .detach()
                .cpu()
                .numpy()
            )

        return np.asarray(
            features,
            dtype=np.float32
        )

    def _normalize(self, features):
        """
        L2 normalize feature vectors.
        """

        norms = np.linalg.norm(
            features,
            axis=1,
            keepdims=True
        )

        return (
            features
            / np.maximum(
                norms,
                1e-12
            )
        )

    def reverse_rerank(
        self,
        query_embedding,
        retrieval_results
    ):
        """
        Apply the reverse re-ranking mechanism
        
        Parameters
        ----------
        query_embedding:
            FashionIQ/reference image embedding.

        retrieval_results:
            Top-K results returned by RetrievalModule.

        Returns
        -------
        reranked_results:
            All retrieved candidates sorted according
            to their reverse re-ranking scores.
        """

        if len(retrieval_results) == 0:

            return []

        
        # Limit candidates to retrieval Top-K
        

        candidates = retrieval_results[
            :self.retrieval_top_k
        ]

        
        # Extract candidate embeddings
        

        candidate_embeddings = []

        for item in candidates:

            if "embedding" not in item:

                raise KeyError(
                    "Retrieval result does not contain "
                    "'embedding'. Make sure the final "
                    "retrieval.py returns candidate embeddings."
                )

            candidate_embeddings.append(
                item["embedding"]
            )

        candidate_embeddings = (
            self._to_numpy(
                candidate_embeddings
            )
        )

        
        # Prepare query embedding
        

        query_embedding = (
            self._to_numpy(
                query_embedding
            )
        )

        if query_embedding.ndim == 1:

            query_embedding = (
                query_embedding.reshape(
                    1,
                    -1
                )
            )

        
        # Normalize
        

        query_embedding = (
            self._normalize(
                query_embedding
            )
        )

        candidate_embeddings = (
            self._normalize(
                candidate_embeddings
            )
        )

        
        # Build combined feature matrix
        # Row 0: query
        # Rows 1..N:
        #       retrieved candidates
        
        combined_features = np.vstack(
            [
                query_embedding,
                candidate_embeddings
            ]
        )

        
        # Similarity matrix
        

        similarity_matrix = np.matmul(
            combined_features,
            combined_features.T
        )

        
        # Forward ranking
        # Same mechanism as DM-RR
        

        forward_rank = np.argsort(
            -similarity_matrix,
            axis=1
        )

        
        # Reverse ranking
        
        reverse_rank = np.argsort(
            -similarity_matrix.T,
            axis=1
        )

        
        # Original query-to-candidate similarities
        

        original_scores = (
            similarity_matrix[
                0,
                1:
            ].copy()
        )

        
        # Start with original scores
        

        reranked_scores = (
            original_scores.copy()
        )

        
        # Reciprocal ranking
        

        for candidate_position in range(
            len(candidates)
        ):

            candidate_index = (
                candidate_position + 1
            )

            # Candidate's reverse ranking
            reverse_list = reverse_rank[
                candidate_index
            ]

            # Position of original query
            # in candidate's reverse ranking
            reciprocal_position = np.where(
                reverse_list == 0
            )[0]

            if len(
                reciprocal_position
            ) > 0:

                reciprocal_rank = int(
                    reciprocal_position[0]
                )

                
                boost = (
                    1.0
                    / (
                        reciprocal_rank + 1
                    )
                )

                reranked_scores[
                    candidate_position
                ] += boost

        
        # Final ranking
        

        reranked_indices = np.argsort(
            -reranked_scores
        )

        
        # Construct output
        

        reranked_results = []

        for new_rank, candidate_position in enumerate(
            reranked_indices,
            start=1
        ):

            item = dict(
                candidates[
                    candidate_position
                ]
            )

            item[
                "original_rank"
            ] = candidate_position + 1

            item[
                "original_score"
            ] = float(
                original_scores[
                    candidate_position
                ]
            )

            item[
                "rerank_score"
            ] = float(
                reranked_scores[
                    candidate_position
                ]
            )

            item[
                "rerank_boost"
            ] = float(
                reranked_scores[
                    candidate_position
                ]
                -
                original_scores[
                    candidate_position
                ]
            )

            item[
                "rerank_rank"
            ] = new_rank

            reranked_results.append(
                item
            )

        return reranked_results

    def rerank(
        self,
        query_embedding,
        retrieval_results
    ):
        """
        Public interface.

        Returns the final Top-5 image-concept pairs.
        """

        reranked_results = (
            self.reverse_rerank(
                query_embedding,
                retrieval_results
            )
        )

        final_k = min(
            self.final_top_k,
            len(reranked_results)
        )

        return reranked_results[
            :final_k
        ]
