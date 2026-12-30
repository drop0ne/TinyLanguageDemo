# TinyLanguageDemo 0.1.0

**Copyright © 2026 Jacob Dougherty. All rights reserved.**

This code is public for researchers and testers. For licensing and permissions,
contact [drop0ne@outlook.com](mailto:drop0ne@outlook.com). I’m open to fair,
good-faith proposals. [Read the full notice](LICENSE).

This is a small, local count language model demonstration using seven separate
software projects. It learns how often one token follows another. The model
uses add-one smoothing. There are no neural weights, GPU requirements, model
downloads, commercial APIs or external training data. Results measure a short
synthetic grammar with a deliberately closed vocabulary.

## Run

Run these commands from the root of your TinyLanguageDemo checkout.
The demo looks for seven sibling folders with the exact names below.
These commands clone each default branch. Check that each README matches
the version in its folder name before reproducing the recorded results.

~~~sh
(
cd .. || exit 1
git clone https://github.com/drop0ne/SyntheticRecords.git SyntheticRecords-v0.1.0
git clone https://github.com/drop0ne/RecordStream.git RecordStream-v0.1.0
git clone https://github.com/drop0ne/TextPrep.git TextPrep-v0.1.0
git clone https://github.com/drop0ne/ExactDedup.git ExactDedup-v0.1.0
git clone https://github.com/drop0ne/DatasetRoute.git DatasetRoute-v0.1.0
git clone https://github.com/drop0ne/Tokenizer.git Tokenizer-v0.3.0
git clone https://github.com/drop0ne/BigramLM.git BigramLM-v0.1.0
)
~~~

The orchestration script uses Python 3.9+ standard libraries. All the data,
tokenizer and language-model operations run in the chosen backend. Run the
Python-only workflow without compiling, or use Make, C11 and C++17 on a
POSIX system to compare all three backends.

~~~sh
python3 demo.py --backend python
make test
python3 demo.py --backend all --output trial-01
~~~

Valid backend names are c, cpp, python and all. The default runs all three.
Use --root to specify the parent of the seven project trees.
The output directory must be new. Without --output, the script removes
temporary results at exit. A failed run may leave an incomplete requested
output directory. Check the process status and results before accepting it.

## Experiment

1. Generate 24,000 fixture sentences with seed 42. Validate, normalize,
   retain first occurrences and route the distinct sentences with seed 42,
   2,000 validation basis points and four shards per split.
2. Train BPE1 only on the training rows, with target 440 and floor 2.
   Round-trip both partitions. Remove standalone ASCII spaces and map
   active training pieces to dense IDs starting at 2. Require each sentence
   to have four learned words. ID 0 starts the document and ID 1 ends it.
   Reject an unseen validation word instead of fitting on validation data.
3. Initialize a uniform model. Train the first half of the documents, save
   a BGM1 checkpoint, record the exact model, tokenizer, mapping and training
   data hashes and the document cursor, then resume in a new process on the
   remaining documents. Compare to a separate full training run byte for byte.
   The example demonstrates a document-boundary restart with a fixed input.
   It does not provide transactional recovery from arbitrary interruptions.
4. Evaluate the initial and restored models on the same held-out documents.
   Use mean negative natural-log probability per transition. Count five
   targets per four-word sentence, including the end marker. Perplexity
   is the exponential of the mean loss. Fail if the loss does not decrease.
5. Predict the greedy first word. Generate twelve next-token draws from
   the start ID for each of seeds 42, 43 and 44. Display tokens up to the
   first end marker. No grammatical filter is applied. The model can draw
   special tokens or word sequences outside the training pattern.

## Verification and history

0.1.0 · December 30, 2026 · First version. Make test compares model
bytes, half-checkpoint metadata, held-out scores and generated samples across
languages. It independently checks BGM1 counts, dimensions, checksum, file
identity, no-clobber behavior and the analytical uniform baseline. Wall time
includes all child processes. Each backend writes the exact mapping and BPE
file beside its checkpoint and final model. To recover a checkpoint, retain
these files and reproduce the same ordered corpus. BGM1 does not itself store
the mapping or corpus cursor. SHA-256 is used for content comparison only.

## Recorded synthetic result

The reference directory contains one identical model state from the verified
backend runs, the halfway checkpoint, the tokenizer, ID mapping and metrics.
The first three rows below are observations on this fixed grammar.

| Measurement | Initial | Fitted |
| --- | ---: | ---: |
| Validation mean loss, nats per transition | 3.526361 | 1.727149 |
| Validation perplexity | 34.000000 | 5.624593 |
| Training documents consumed | 0 | 3282 |

There were 814 validation documents and 4070 scored transitions. Training
created 359 BPE entries. The 32 observed training pieces plus start and end
give 34 predictive classes. The demonstration evaluates the categorical
transitions on that alphabet. This is not raw-byte perplexity.

For a quick inference run without retraining, use the Python backend from
this project directory.

~~~sh
python3 ../BigramLM-v0.1.0/python/lm_cli.py generate reference/trained.bgm 0 12 42
~~~

Read the resulting IDs through reference/mapping.json up to ID 1. The
reference draws were “red bear crosses forest.”, “red owl bear deer leaves
valley.” and “red deer visits hill.” The second illustrates the limits of
one-token context and smoothing. These outputs were not selected by a filter.
