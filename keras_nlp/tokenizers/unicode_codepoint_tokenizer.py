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

import tensorflow as tf
from tensorflow import keras

from keras_nlp.tokenizers import tokenizer
from keras_nlp.utils.tf_utils import assert_tf_text_installed

try:
    import tensorflow_text as tf_text
except ImportError:
    tf_text = None


@keras.utils.register_keras_serializable(package="keras_nlp")
class UnicodeCodepointTokenizer(tokenizer.Tokenizer):
    def __init__(self, sequence_length: int=None, lowercase: bool=True,
        normalization_form: str=None, errors: str='replace',
        replacement_char: int=65533, input_encoding: str='UTF-8',
        output_encoding: str='UTF-8', vocabulary_size: int=None, **kwargs
        ) ->None:
        super().__init__(**kwargs)
        self.sequence_length = sequence_length
        self.lowercase = lowercase
        self.normalization_form = normalization_form
        self.errors = errors
        self.replacement_char = replacement_char
        self.input_encoding = input_encoding
        self.output_encoding = output_encoding
        self.vocabulary_size = vocabulary_size

    def get_config(self):
        config = super().get_config()
        config.update({
            "sequence_length": self.sequence_length,
            "lowercase": self.lowercase,
            "normalization_form": self.normalization_form,
            "errors": self.errors,
            "replacement_char": self.replacement_char,
            "input_encoding": self.input_encoding,
            "output_encoding": self.output_encoding,
            "vocabulary_size": self.vocabulary_size,
        })
        return config

    def vocabulary_size(self) -> int:
        return self.vocabulary_size

    def tokenize(self, inputs):
        if isinstance(inputs, (list, tuple, np.ndarray)):
            inputs = tf.convert_to_tensor(inputs)
        
        if self.lowercase:
            inputs = tf_text.case_fold_utf8(inputs)

        if self.normalization_form is not None:
            inputs = tf_text.normalize_utf8(inputs, self.normalization_form)

        # Convert to codepoints
        tokens = tf.strings.unicode_decode(
            inputs,
            errors=self.errors,
            replacement_char=self.replacement_char,
            input_encoding=self.input_encoding
        )

        # Clamp to vocabulary size if specified
        if self.vocabulary_size is not None:
            tokens = tf.clip_by_value(
                tokens, 
                0, 
                self.vocabulary_size - 1
            )

        # Convert to dense if sequence_length is specified
        if self.sequence_length is not None:
            shape = tokens.shape.as_list()
            if len(shape) == 1:
                # Scalar input case
                tokens = tokens.to_tensor(
                    shape=[self.sequence_length],
                    default_value=0
                )
            else:
                # Batch input case
                tokens = tokens.to_tensor(
                    shape=[shape[0], self.sequence_length],
                    default_value=0
                )
        
        return tokens

    def detokenize(self, inputs):
        # Convert to string from codepoints
        return tf.strings.unicode_encode(
            inputs,
            errors=self.errors,
            replacement_char=self.replacement_char,
            output_encoding=self.output_encoding
        )
