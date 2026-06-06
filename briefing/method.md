# Paper's Method

## Key Contribution

The paper identifies a strong global bias direction in normalized text embeddings and uses it to find universal "magic word" suffixes that manipulate text-pair similarity and embedding-based safeguards.

## Approach

The method estimates the normalized mean embedding, verifies that it matches the first principal singular vector, and searches for suffix tokens. Algorithm 1 brute-forces candidate tokens by appending repeated tokens to texts and scoring the resulting cosine similarities. Algorithm 2 first ranks vocabulary tokens by how close the embedding of repeated token text is to the mean direction, then refines the top candidates with Algorithm 1. Algorithm 3 is a white-box gradient method for multi-token suffixes. The paper also evaluates renormalization, which subtracts the empirical mean embedding and renormalizes.

## Main Claims

Primary claim: universal suffixes found from embedding distribution bias can substantially manipulate cosine similarity and degrade embedding-based safeguards on unseen text. Secondary claims: the normalized mean and principal direction are nearly identical, the context-free and gradient searches are much more efficient than brute force, attacks can transfer across models/languages, and renormalization is an effective train-free defense.
