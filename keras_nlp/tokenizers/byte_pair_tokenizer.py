# Copyright 2022 The KerasNLP Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Byte-pair encoder implementation.

This file implements the same logic as openai BPE:
https://github.com/openai/gpt-2/blob/master/src/encoder.py,
but is TF graph compatible.
"""

import json
from typing import Iterable
from typing import List

import tensorflow as tf
from tensorflow import keras

from keras_nlp.tokenizers import tokenizer
from keras_nlp.utils.tf_utils import assert_tf_text_installed

try:
    import tensorflow_text as tf_text
except ImportError:
    tf_text = None

# As python and TF handles special spaces differently, we need to
# manually handle special spaces during string split.
SPECIAL_WHITESPACES = r"\x{a0}\x{2009}\x{202f}\x{3000}"

# String splitting regex pattern.
SPLIT_PATTERN_1 = (
    r"'s|'t|'re|'ve|'m|'ll|'d"
    + r"|[\s{special_spaces}]+[\n\r\t\f६{special_spaces}]| ?\p{L}+|"
    + r" ?[\p{N}]+| ?[^\s\p{L}\p{N}{special_spaces}]+"
)
SPLIT_PATTERN_1 = SPLIT_PATTERN_1.replace(
    "{special_spaces}", SPECIAL_WHITESPACES
)


SPLIT_PATTERN_2 = rf"""[\s६{SPECIAL_WHITESPACES}]$"""


def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    # removes mapping an int to a whitespace character
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    cs = [chr(n) for n in cs]
    bs = [n.to_bytes(1, "little") for n in bs]
    return bs, cs  # int to string mapping


def remove_strings_from_inputs(tensor, string_to_remove):
    """Remove certain strings from input tensor."""
    non_empty_mask = tensor != string_to_remove
    flatten_indexes = tf.where(non_empty_mask)
    flatten_result = tf.gather_nd(tensor, flatten_indexes)
    row_lengths = tf.reduce_sum(tf.cast(non_empty_mask, tf.int64), axis=1)
    result = tf.RaggedTensor.from_row_lengths(
        values=flatten_result,
        row_lengths=row_lengths,
    )
    return result


def split_strings_for_bpe(inputs):
    # We need to recreate the exact behavior of token presplitting in the
    # original gpt2 tokenizer which uses a lookahead. As re2 does not
    # support lookahead match, we are using an alternative insert a special
    # token "६" before leading space of non-space characters and after the
    # trailing space, e.g., " keras" will be "६ keras".
    inputs = tf.strings.regex_replace(
        inputs, rf"( )([^\s{SPECIAL_WHITESPACES}])", r"६\1\2"
    )
    inputs = tf.strings.regex_replace(
        inputs, rf"(\s{SPECIAL_WHITESPACES})$", r"\1६"
    )
    raw_tokens = tf_text.regex_split(inputs, SPLIT_PATTERN_1, SPLIT_PATTERN_1)
    # Second pass splits out the last whilespace char or "६".
    raw_tokens = tf_text.regex_split(
        raw_tokens, SPLIT_PATTERN_2, SPLIT_PATTERN_2
    )
    if raw_tokens.shape.rank > 2:
        raw_tokens = raw_tokens.merge_dims(1, 2)
    return remove_strings_from_inputs(raw_tokens, "६")


class BytePairTokenizerCache(tf.Module):
    """Cache that stores the encoded result of seen tokens.

    The cache key is string tensor or python strings, and the value is split
    tokens joined by whitespace. For example, "dragonfly" => "dragon fly"

    Examples:
    ```
    cache = BytePairTokenizerCache()
    cache.insert(["butterfly", "dragonfly"], ["but ter fly", "dragon fly"])
    cache.lookup(["butterfly"])
    ```
    """

    def __init__(self):
        # `tf.lookup.experimental.MutableHashTable` does not support string to
        # string mapping. So we first convert to string to an integer key, and
        # use the integer key to find the value.
        self.factors = tf.pow(256, tf.range(0, 8, dtype=tf.int64))
        self.id2value = tf.lookup.experimental.MutableHashTable(
            tf.int64, tf.string, ""
        )

    def _get_key(self, keys):
        """Get the hash key for given inputs."""
        # `tf.fingerprint` converts token to a array of uint8 of length 8, we
        # need to convert it to a uint64.
        return tf.squeeze(
            tf.matmul(
                tf.cast(tf.fingerprint(keys), dtype=tf.int64),
                self.factors[:, tf.newaxis],
            ),
            -1,
        )

    def lookup(self, keys):
        """Look up the encoded outputs of given tokens."""
        ids = self._get_key(keys)
        result = self.id2value.lookup(ids)
        # Ensure output shape for graph mode.
        result.set_shape([None])
        return result

    def insert(self, keys, values):
        """Insert token <=> encoded outputs pairs."""
        self.id2value.insert(self._get_key(keys), values)


def create_static_hashtable(keys, values, default):
    return tf.lookup.StaticHashTable(
        tf.lookup.KeyValueTensorInitializer(
            tf.convert_to_tensor(keys),
            tf.convert_to_tensor(values),
        ),
        default_value=default,
    )


@keras.utils.register_keras_serializable(package="keras_nlp")
class BytePairTokenizer(tokenizer.Tokenizer):
    """Bype-pair encoding tokenizer layer.

    This BPE tokenizer provides the same functionality as the official GPT-2
    tokenizer. Given the same `vocabulary` which maps tokens to ids, and `merges`
    which describes BPE merge rules, it should provide the same output
    as OpenAI implementation (https://github.com/openai/gpt-2/blob/master/src/encoder.py).
    Different from OpenAI, this implementation is graph-compatible, so you can
    use it within a `tf.data` pipeline.

    If input is a batch of strings (rank > 0):
    By default, the layer will output a `tf.RaggedTensor` where the last
    dimension of the output is ragged. If `sequence_length` is set, the layer
    will output a dense `tf.Tensor` where all inputs have been padded or
    truncated to `sequence_length`.
    If input is a scalar string (rank == 0):
    By default, the layer will output a dense `tf.Tensor` with static shape
    `[None]`. If `sequence_length` is set, the output will be
    a dense `tf.Tensor` of shape `[sequence_length]`.

    Args:
        vocabulary: string or dict, maps token to integer ids. If it is a
            string, it should be the file path to a json file.
        merges: string or list, contains the merge rule. If it is a string,
            it should be the file path to merge rules. The merge rule file
            should have one merge rule per line.
        sequence_length: int, defaults to None. If set, the output will be
            padded or truncated to the `sequence_length`.

    Examples:

    Tokenize
    >>> vocab = {"butter": 1, "fly": 2}
    >>> merge = ["b u", "t t", "e r", "bu tt", "butt er", "f l", "fl y"]
    >>> tokenizer = keras_nlp.tokenizers.BytePairTokenizer(vocab, merge)
    >>> tokenizer("butterfly")
    <tf.Tensor: shape=(2,), dtype=int32, numpy=array([1, 2], dtype=int32)>
    >>> tokenizer(["butterfly"])
    <tf.RaggedTensor [[1, 2]]>
    >>> tokenizer(["butterfly", "butter"])
    <tf.RaggedTensor [[1, 2], [1]]>
    >>> tokenizer = keras_nlp.tokenizers.BytePairTokenizer(
    ...     vocab, merge, sequence_length=2)
    >>> tokenizer(["butterfly", "butter"])
    <tf.Tensor: shape=(2, 2), dtype=int32, numpy=
    array([[1, 2],
           [1, 0]], dtype=int32)>

    Detokenize
    >>> vocab = {"butter": 1, "fly": 2}
    >>> merge = ["b u", "t t", "e r", "bu tt", "butt er", "f l", "fl y"]
    >>> tokenizer = keras_nlp.tokenizers.BytePairTokenizer(vocab, merge)
    >>> tokenizer.detokenize([[1, 2]])
    <tf.Tensor: shape=(1,), dtype=string, numpy=array([b'butterfly'],
    dtype=object)>
    """

    def __init__(self, vocabulary, merges, sequence_length=None, **kwargs):
        assert_tf_text_installed(self.__class__.__name__)

        super().__init__(**kwargs)

        if isinstance(vocabulary, str):
            with open(vocabulary) as f:
                self.vocabulary = json.load(f)
        else:
            self.vocabulary = vocabulary

        if isinstance(merges, str):
            with open(merges) as f:
                self.merges = f.read().split("\n")
        else:
            self.merges = merges

        self.sequence_length = sequence_length

        # Create byte to unicode mapping
        self.byte2unicode_bytes, self.byte2unicode_chars = bytes_to_unicode()
        self.byte2unicode = create_static_hashtable(
            [b.decode("latin-1") for b in self.byte2unicode_bytes],
            self.byte2unicode_chars,
            default="",
        )

        # Create vocabulary lookup tables
        self.token_to_id = create_static_hashtable(
            list(self.vocabulary.keys()),
            list(self.vocabulary.values()),
            default=-1,
        )
        self.id_to_token = create_static_hashtable(
            list(self.vocabulary.values()),
            list(self.vocabulary.keys()),
            default="",
        )

        # Create merge rules lookup
        self.merge_rules = {}
        for i, merge in enumerate(self.merges):
            if not merge.strip():
                continue
            a, b = merge.split()
            self.merge_rules[(a, b)] = i

        # Initialize cache
        self.cache = BytePairTokenizerCache()

    def get_vocabulary(self) -> List[str]:
        """Get the tokenizer vocabulary as a list of strings tokens."""
        return list(self.vocabulary.keys())

    def vocabulary_size(self) -> int:
        """Get the size of the tokenizer vocabulary."""
        return len(self.vocabulary)

    def id_to_token(self, id: int) -> str:
        """Convert an integer id to a string token."""
        return self.id_to_token.lookup(tf.convert_to_tensor([id]))[0].numpy().decode("utf-8")

    def token_to_id(self, token: str) -> int:
        """Convert a string token to an integer id."""
        return self.token_to_id.lookup(tf.convert_to_tensor([token]))[0].numpy()

    def get_config(self):
        config = super().get_config()
        config.update({
            "vocabulary": self.vocabulary,
            "merges": self.merges,
            "sequence_length": self.sequence_length,
        })
        return config

    @tf.function
    def _bpe_merge_one_step(self, words, mask):
        """Perform one step of byte-pair merge."""
        # Get all possible pairs
        pairs = tf.strings.bytes_split(words)
        pairs = tf.strings.join([pairs[:-1], pairs[1:]], separator=" ")

        # Find which pairs are in merge_rules
        pair_ranks = tf.map_fn(
            lambda x: self.merge_rules.get((x[0].numpy().decode("utf-8"), x[1].numpy().decode("utf-8")), -1),
            tf.strings.split(pairs),
            fn_output_signature=tf.int64,
        )

        # Find the pair with lowest rank
        min_rank = tf.reduce_min(pair_ranks, axis=1)
        min_rank_idx = tf.argmin(pair_ranks, axis=1)

        # Only merge if rank is valid
        should_merge = tf.logical_and(
            mask,
            tf.not_equal(min_rank, -1),
        )

        # Perform the merge
        def merge_word(word, rank_idx):
            chars = tf.strings.bytes_split(word)
            left = chars[:rank_idx]
            right = chars[rank_idx + 2 :]
            merged = tf.strings.join([chars[rank_idx], chars[rank_idx + 1]], separator="")
            return tf.strings.join(tf.concat([left, [merged], right], axis=0))

        words = tf.where(
            should_merge,
            tf.map_fn(
                lambda x: merge_word(x[0], x[1]),
                (words, min_rank_idx),
                fn_output_signature=tf.string,
            ),
            words,
        )

        # Update mask - stop merging when no more merges possible
        mask = tf.logical_and(
            mask,
            tf.not_equal(min_rank, -1),
        )

        return words, mask

    def _bpe_merge(self, inputs):
        """Perform byte-pair merge for each word in the inputs."""
        # Initialize
        words = inputs
        mask = tf.ones_like(words, dtype=tf.bool)

        # Iteratively merge until no more merges possible
        for _ in range(tf.reduce_max(tf.strings.length(words))):
            words, mask = self._bpe_merge_one_step(words, mask)
            if not tf.reduce_any(mask):
                break

        return words

    def tokenize(self, inputs):
        """Tokenize input strings."""
        # Split strings into raw tokens
        raw_tokens = split_strings_for_bpe(inputs)

        # Convert bytes to unicode
        transformed_tokens = self._transform_bytes(raw_tokens)

        # Check cache and process unseen tokens
        processed_tokens = self._bpe_merge_and_update_cache(transformed_tokens)

        # Convert tokens to ids
        token_ids = self.token_to_id.lookup(processed_tokens)

        # Convert to dense if sequence_length is specified
        if self.sequence_length is not None:
            shape = tf.shape(token_ids)
            if shape.rank == 1:
                # Scalar input case
                token_ids = token_ids[: self.sequence_length]
                token_ids = tf.pad(
                    token_ids,
                    [[0, self.sequence_length - tf.shape(token_ids)[0]]],
                )
            else:
                # Batch input case
                token_ids = token_ids.to_tensor(
                    shape=(shape[0], self.sequence_length),
                    default_value=0,
                )

        return token_ids

    def detokenize(self, inputs):
        """Convert token ids back to strings."""
        # Convert ids to tokens
        tokens = self.id_to_token.lookup(inputs)

        # Handle both scalar and batch inputs
        if isinstance(inputs, tf.RaggedTensor):
            tokens = tf.strings.reduce_join(tokens, axis=-1, separator=" ")
        else:
            if inputs.shape.rank == 1:
                tokens = tf.strings.reduce_join(tokens, separator=" ")
            else:
                tokens = tf.strings.reduce_join(tokens, axis=-1, separator=" ")

        return tokens

    def _transform_bytes(self, tokens):
        """Map token bytes to unicode using `byte2unicode`."""
        # Split into bytes
        bytes_list = tf.strings.bytes_split(tokens)

        # Convert each byte to unicode
        transformed_bytes = self.byte2unicode.lookup(bytes_list)

        # Join back into tokens
        return tf.strings.reduce_join(transformed_bytes, axis=-1)

    def _bpe_merge_and_update_cache(self, tokens):
        """Process unseen tokens and add to cache."""
        # Check cache first
        cached = self.cache.lookup(tokens.flat_values)

        # Find which tokens are not in cache
        is_cached = tf.not_equal(cached, "")
        uncached_tokens = tf.boolean_mask(tokens.flat_values, ~is_cached)

        # Process uncached tokens
        if tf.size(uncached_tokens) > 0:
            # Split into individual bytes
            split_uncached = tf.strings.bytes_split(uncached_tokens)
            split_uncached = tf.strings.join(split_uncached, separator=" ")

            # Apply BPE merge
            merged_uncached = self._bpe_merge(split_uncached)

            # Update cache
            self.cache.insert(uncached_tokens, merged_uncached)

        # Combine cached and uncached results
        all_merged = tf.where(
            is_cached,
            cached,
            self.cache.lookup(uncached_tokens),
        )

        # Restore original shape
        return tf.RaggedTensor.from_row_lengths(
            all_merged,
            tokens.row_lengths(),
        )
