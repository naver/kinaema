# ----------------------------------------------------------
# Kinaema
# Copyright (c) 2026-present NAVER Corp.
#
# This source code is licensed under the terms found in the
# LICENSE file in the root directory of this source tree.
# ----------------------------------------------------------

export YAMLFIX_INDENT_MAPPING := 4
export YAMLFIX_INDENT_OFFSET := 4
export YAMLFIX_INDENT_SEQUENCE := 4


# Default to all Python files if PY_FILES is not provided:
PY_FILES ?= $(shell find . -type f -name '*.py')

# Example usage:
# make format PY_FILES="path/to/script.py another_script.py"
format:
	@echo "Formatting these files: $(PY_FILES)"

	isort \
		--atomic \
		--star-first \
		--only-sections \
		--order-by-type \
		--use-parentheses \
		--lines-after-imports=2 \
		--known-local-folder=src/kinaema,src/kinaema/datasets,src/kinaema/models,src/kinaema/tools,src/kinaema/utils \
		$(PY_FILES)

	black $(PY_FILES)

clean:
	# Remove __pycache__ folders
	find . -type d -name "__pycache__" -print0 -exec rm -rf {} \;


conda:
	conda env export > environment.yaml