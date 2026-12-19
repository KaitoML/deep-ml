class CharTokenizer:
    def __init__(self, text: str):
        """
        Build a character-level tokenizer from the input text.

        Args:
            text: A string used to build the vocabulary.
        """
        # Your code here
        specials = ['<BOS>', '<EOS>']
        corpus = sorted((set(list(text))))
        chars = specials + corpus

        self.stoi = {char: i for i, char in enumerate(chars)}
        self.itos = {i: char for char, i in self.stoi.items()}
        self.vocab_size = len(chars)

    def encode(self, text: str) -> list:
        """
        Encode a string into a list of token indices.

        Args:
            text: The string to encode.
        Returns:
            List of integer indices.
        """
        # Your code here
        tokens = [self.stoi[char] for char in list(text)]
        tokens.insert(0, self.stoi['<BOS>'])
        tokens.append(self.stoi['<EOS>'])
        return tokens

    def decode(self, indices: list) -> str:
        """
        Decode a list of token indices back into a string.

        Args:
            indices: List of integer indices.
        Returns:
            Decoded string.
        """
        # Your code here
        chars = [self.itos[idx] for idx in indices]
        return "".join(chars)

