PYTHON ?= python3
DEPS = SyntheticRecords-v0.1.0 RecordStream-v0.1.0 TextPrep-v0.1.0 ExactDedup-v0.1.0 DatasetRoute-v0.1.0 Tokenizer-v0.3.0 BigramLM-v0.1.0
.PHONY: all test
all:
	@set -e; for path in $(DEPS); do $(MAKE) -C "../$$path" all; done
test: all
	$(PYTHON) -B tests/check.py
