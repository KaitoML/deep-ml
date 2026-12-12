def byte_pair_encoding(corpus: dict, num_merges: int) -> list:
    """
    Train a BPE tokenizer on the given corpus.

    Args:
        corpus: Dictionary mapping space-separated token sequences to their frequencies.
                Example: {"l o w </w>": 5, "n e w </w>": 6}
        num_merges: Number of merge operations to perform.

    Returns:
        List of tuples, where each tuple contains the two tokens that were merged.
        Example: [('l', 'o'), ('lo', 'w')]
    """
    merges = []

    count_merges = 0
    while count_merges < num_merges:
        pair_frequencies = {}

        for chunk, count in corpus.items():
            seq = chunk.split()
            for tok1, tok2 in zip(seq, seq[1:]):
                pair_frequencies[(tok1, tok2)] = pair_frequencies.get((tok1, tok2), 0) + count

        most_frequent = max(pair_frequencies, key=pair_frequencies.get)
        merges.append(most_frequent)

        new_corpus = {}
        for chunk, count in corpus.items():
            new_chunk = []
            seq = chunk.split()
            i = 0
            while i < len(seq):
                if i+1 >= len(seq):
                    new_chunk.append(seq[i])
                    break

                if (seq[i], seq[i+1]) == most_frequent:
                    new_chunk.append(f'{seq[i]}{seq[i+1]}')
                    i += 2
                else:
                    new_chunk.append(seq[i])
                    i += 1

            new_key = " ".join(new_chunk)
            new_corpus[new_key] = count

        corpus = new_corpus
        count_merges += 1

    return merges
