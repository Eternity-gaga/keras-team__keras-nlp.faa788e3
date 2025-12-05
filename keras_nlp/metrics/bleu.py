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

"""BLEU metric implementation."""

import collections
import math

import tensorflow as tf
from tensorflow import keras

from keras_nlp.utils.tf_utils import tensor_to_list

REPLACE_SUBSTRINGS = [
    ("<skipped>", ""),
    ("-\n", ""),
    ("\n", " "),
    ("&quot;", '"'),
    ("&amp;", "&"),
    ("&lt;", "<"),
    ("&gt;", ">"),
]


REGEX_PATTERNS = [
    # language-dependent part (assuming Western languages)
    (r"([\{-\~\[-\` -\&\(-\+\:-\@\/])", r" \1 "),
    # tokenize period and comma unless preceded by a digit
    (r"([^0-9])([\.,])", r"\1 \2 "),
    # tokenize period and comma unless followed by a digit
    (r"([\.,])([^0-9])", r" \1 \2"),
    # tokenize dash when preceded by a digit
    (r"([0-9])(-)", r"\1 \2 "),
    # If last character is "." or ",", add space.
    (r"[\.,]$", r" \0 \1"),
    # one space only between words
    (r"\s+", r" "),
]


@keras.utils.register_keras_serializable(package="keras_nlp")
class Bleu(keras.metrics.Metric):
    def __init__(self, tokenizer=None, max_order=4, smooth=False, dtype=None, name='bleu', **kwargs):
        super().__init__(name=name, dtype=dtype, **kwargs)
        self.tokenizer = tokenizer
        self.max_order = max_order
        self.smooth = smooth
        
        # Initialize state variables
        self.matches_by_order = self.add_weight(
            name='matches_by_order',
            shape=(self.max_order,),
            initializer='zeros',
            dtype=tf.float32
        )
        self.possible_matches_by_order = self.add_weight(
            name='possible_matches_by_order',
            shape=(self.max_order,),
            initializer='zeros',
            dtype=tf.float32
        )
        self.translation_length = self.add_weight(
            name='translation_length',
            shape=(),
            initializer='zeros',
            dtype=tf.float32
        )
        self.reference_length = self.add_weight(
            name='reference_length',
            shape=(),
            initializer='zeros',
            dtype=tf.float32
        )

    def _tokenizer(self, inputs):
        # Apply string replacements
        for pattern, replacement in REPLACE_SUBSTRINGS:
            inputs = tf.strings.regex_replace(inputs, pattern, replacement)
        
        # Apply regex patterns
        for pattern, replacement in REGEX_PATTERNS:
            inputs = tf.strings.regex_replace(inputs, pattern, replacement)
        
        # Tokenize by splitting on whitespace and lowercase
        inputs = tf.strings.lower(inputs)
        return tf.strings.split(inputs)

    def _get_ngrams(self, segment, max_order):
        ngram_counts = collections.Counter()
        max_order = min(max_order, len(segment))
        for order in range(1, max_order + 1):
            for i in range(0, len(segment) - order + 1):
                ngram = tuple(segment[i:i + order])
                ngram_counts[ngram] += 1
        return ngram_counts

    def _corpus_bleu(self, reference_corpus, translation_corpus,
                    matches_by_order, possible_matches_by_order, 
                    translation_length, reference_length, max_order=4, smooth=False):
        # Calculate precision for each order
        precisions = [0] * max_order
        for i in range(0, max_order):
            if smooth:
                precisions[i] = ((matches_by_order[i] + 1.) /
                                (possible_matches_by_order[i] + 1.))
            else:
                if possible_matches_by_order[i] > 0:
                    precisions[i] = (matches_by_order[i] /
                                    possible_matches_by_order[i])
                else:
                    precisions[i] = 0.0

        # If there are no matches, return 0
        if min(precisions) == 0:
            return 0.0

        # Calculate geometric mean of precisions
        geometric_mean = math.exp(
            sum((1. / max_order) * math.log(p) for p in precisions)
        )

        # Calculate brevity penalty
        ratio = translation_length / reference_length
        if ratio > 1.0:
            bp = 1.0
        else:
            bp = math.exp(1 - 1.0 / ratio)

        bleu = bp * geometric_mean
        return bleu

    def _calculate_bleu_score(self, references, translation):
        # Tokenize inputs
        if self.tokenizer is None:
            references = [self._tokenizer(ref) for ref in references]
            translation = self._tokenizer(translation)
        else:
            references = [self.tokenizer(ref) for ref in references]
            translation = self.tokenizer(translation)

        # Convert to lists
        references = [tensor_to_list(ref) for ref in references]
        translation = tensor_to_list(translation)

        # Initialize counts
        matches_by_order = [0] * self.max_order
        possible_matches_by_order = [0] * self.max_order
        reference_length = 0
        translation_length = len(translation)

        # Get reference length (closest to translation length)
        ref_lens = [len(ref) for ref in references]
        reference_length = min(ref_lens, key=lambda x: abs(x - translation_length))

        # Get ngrams for translation
        translation_ngram_counts = self._get_ngrams(translation, self.max_order)

        # Get maximum possible ngram counts for each reference
        max_ref_ngram_counts = collections.Counter()
        for ref in references:
            ref_ngram_counts = self._get_ngrams(ref, self.max_order)
            for ngram in ref_ngram_counts:
                max_ref_ngram_counts[ngram] = max(
                    max_ref_ngram_counts[ngram],
                    ref_ngram_counts[ngram]
                )

        # Calculate clipped counts
        overlap_ngram_counts = collections.Counter()
        for ngram in translation_ngram_counts:
            overlap_ngram_counts[ngram] = min(
                translation_ngram_counts[ngram],
                max_ref_ngram_counts[ngram]
            )

        # Update matches and possible matches
        for ngram in overlap_ngram_counts:
            order = len(ngram)
            matches_by_order[order - 1] += overlap_ngram_counts[ngram]
        for order in range(1, self.max_order + 1):
            possible_matches = len(translation) - order + 1
            if possible_matches > 0:
                possible_matches_by_order[order - 1] += possible_matches

        return matches_by_order, possible_matches_by_order, translation_length, reference_length

    def update_state(self, y_true, y_pred, sample_weight=None):
        # Convert inputs to tensors if needed
        y_true = tf.convert_to_tensor(y_true)
        y_pred = tf.convert_to_tensor(y_pred)

        # Handle batched and unbatched cases
        if y_pred.shape.rank == 0:
            y_pred = tf.expand_dims(y_pred, 0)
            y_true = tf.expand_dims(y_true, 0)

        # Process each sample in the batch
        for i in range(y_pred.shape[0]):
            references = y_true[i]
            translation = y_pred[i]
            
            # Calculate BLEU components for this sample
            (matches_by_order, possible_matches_by_order,
             translation_length, reference_length) = self._calculate_bleu_score(
                references, translation
            )

            # Update state variables
            for j in range(self.max_order):
                self.matches_by_order[j].assign_add(matches_by_order[j])
                self.possible_matches_by_order[j].assign_add(possible_matches_by_order[j])
            self.translation_length.assign_add(translation_length)
            self.reference_length.assign_add(reference_length)

    def result(self):
        return self._corpus_bleu(
            None,  # Not needed as we use state variables
            None,  # Not needed as we use state variables
            self.matches_by_order,
            self.possible_matches_by_order,
            self.translation_length,
            self.reference_length,
            self.max_order,
            self.smooth
        )

    def reset_state(self):
        for i in range(self.max_order):
            self.matches_by_order[i].assign(0.0)
            self.possible_matches_by_order[i].assign(0.0)
        self.translation_length.assign(0.0)
        self.reference_length.assign(0.0)

    def get_config(self):
        config = super().get_config()
        config.update({
            'tokenizer': self.tokenizer,
            'max_order': self.max_order,
            'smooth': self.smooth,
        })
        return config
