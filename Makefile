PYTHON ?= $(shell command -v pypy3 >/dev/null 2>&1 && echo pypy3 || echo python3)
CPYTHON ?= python3
PAPER ?= 2026-12-single-exp-theta

ifneq ($(wildcard $(CURDIR)/.local/toolchains/lean-4.36.0-linux/bin),)
  LEAN_PATH := $(CURDIR)/.local/toolchains/lean-4.36.0-linux/bin:$(PATH)
else
  LEAN_PATH := $(PATH)
endif

ifndef FLINT_PREFIX
  ifneq ($(wildcard $(CURDIR)/.local/flint/include/flint/flint.h),)
    FLINT_PREFIX := $(CURDIR)/.local/flint
  endif
endif

FLINT_ARG := $(if $(FLINT_PREFIX),FLINT_PREFIX="$(FLINT_PREFIX)",)

.PHONY: help test paper-lint paper-pdf paper-witness paper-reproduce lean-paper c-build c-test clean

help:
	@echo "make test | paper-lint | paper-pdf | paper-witness | paper-reproduce | lean-paper | c-build | c-test | clean"

test:
	$(CPYTHON) -B -m unittest discover -s $(PAPER)/scripts -p "test_*.py" -v

paper-lint:
	$(CPYTHON) -B $(PAPER)/scripts/build_theta_tex.py --lint

paper-pdf:
	$(CPYTHON) -B $(PAPER)/scripts/build_theta_tex.py

paper-witness:
	$(PYTHON) -B $(PAPER)/reproduce.py --witness

paper-reproduce:
	$(PYTHON) -B $(PAPER)/reproduce.py

lean-paper:
	cd $(PAPER)/lean && PATH="$(LEAN_PATH)" lake build ThetaSolver

c-build:
	$(MAKE) -C $(PAPER)/c_solver $(FLINT_ARG) all

c-test:
	$(MAKE) -C $(PAPER)/c_solver $(FLINT_ARG) test
	$(CPYTHON) -B $(PAPER)/c_solver/python/thetasolver.py

clean:
	$(MAKE) -C $(PAPER)/c_solver clean
	find . -path './.local' -prune -o -path './.git' -prune -o -type d -name '__pycache__' -exec rm -rf {} +
