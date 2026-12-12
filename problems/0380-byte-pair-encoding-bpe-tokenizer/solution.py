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

    flattened = []
    for tok, freq in corpus.items():
        for i in range(freq):
            flattened.append(tok)
    flattened = [tok for sequence in flattened for tok in sequence.split()]


    count_merges = 0
    while count_merges < num_merges:
        pair_frequencies = {}
        for tok1, tok2 in zip(flattened, flattened[1:]):
            pair_frequencies[(tok1, tok2)] = pair_frequencies.get((tok1, tok2), 0) + 1

        for pair, freq in pair_frequencies.items():
            if '</w>' in pair[0]:
                pair_frequencies[pair] = 0
        most_frequent = max(pair_frequencies, key=pair_frequencies.get)
        merges.append(most_frequent)

        new_tok = f'{merges[-1][0]}{merges[-1][1]}'
        for i, (tok1, tok2) in enumerate(zip(flattened, flattened[1:])):
            if (tok1, tok2) == merges[-1]:
                flattened[i + 1] = new_tok
                flattened[i] = None

        for tok in flattened:
            if tok is None:
                flattened.remove(tok)

        count_merges += 1

    return merges
