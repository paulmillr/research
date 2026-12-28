# Certified C11 / FLINT 3.x Single-Exponential Complex Riemann Theta Solver (thetasolver)
# Build against an external FLINT 3.3+ installation (auto-detects pkg-config or /usr/local)

VERSION_MAJOR := 1
VERSION_MINOR := 0
VERSION_PATCH := 0
VERSION       := $(VERSION_MAJOR).$(VERSION_MINOR).$(VERSION_PATCH)

ifndef FLINT_PREFIX
  ifneq ($(shell pkg-config --exists flint 2>/dev/null && echo yes),)
    FLINT_PREFIX := $(shell pkg-config --variable=prefix flint)
  else ifneq ($(wildcard /usr/local/include/flint/flint.h),)
    FLINT_PREFIX := /usr/local
  else
    FLINT_PREFIX := /usr
  endif
endif

PREFIX   ?= /usr/local
CC       ?= gcc
CFLAGS   ?= -O3 -march=native -std=c11 -Wall -Wextra -Wno-unused-parameter -fopenmp -fPIC -fstack-protector-strong -D_FORTIFY_SOURCE=2 -Wformat -Wformat-security
USE_RPATH ?= 1
THETA_CPPFLAGS := -Iinclude -I"$(FLINT_PREFIX)/include" $(CPPFLAGS)
ifeq ($(USE_RPATH),1)
  ifneq ($(filter-out /usr /usr/local,$(FLINT_PREFIX)),)
    THETA_RPATH := -Wl,-rpath,$(FLINT_PREFIX)/lib
  endif
endif
THETA_LDFLAGS  := -L"$(FLINT_PREFIX)/lib" $(THETA_RPATH) -Wl,-z,relro,-z,now -Wl,-z,noexecstack -fopenmp $(LDFLAGS)
LDLIBS   := -lflint -lmpfr -lgmp -lm -lpthread

BUILD_DIR := build
DIST_DIR  := dist
DIST_NAME := thetasolver-$(VERSION)

CORE_SRCS := \
	src/flint_adapter.c \
	src/stage0_lattice.c \
	src/mv13_voronoi.c \
	src/perturb.c \
	src/doubling.c \
	src/params.c \
	src/stage1_circle.c \
	src/stage1_fast_ball.c \
	src/stage1_stream_pc.c \
	src/stage2_interp.c \
	src/aux_shift.c \
	src/all_chars.c \
	src/solver.c \
	src/cert.c \
	src/c_api.c

CORE_OBJS   := $(patsubst src/%.c,$(BUILD_DIR)/%.o,$(CORE_SRCS))
LIB_A       := $(BUILD_DIR)/libthetasolver.a
LIB_SO_FULL := $(BUILD_DIR)/libthetasolver.so.$(VERSION)
LIB_SO_MAJ  := $(BUILD_DIR)/libthetasolver.so.$(VERSION_MAJOR)
LIB_SO      := $(BUILD_DIR)/libthetasolver.so
CLI_BIN           := $(BUILD_DIR)/theta_cli
EXAMPLE_BIN       := $(BUILD_DIR)/example_basic
BENCH_BIN         := $(BUILD_DIR)/bench_vs_flint
BENCH_MATCHED_BIN := $(BUILD_DIR)/bench_matched_b0

TEST_BINS := \
	$(BUILD_DIR)/test_flint_adapter \
	$(BUILD_DIR)/test_stage0 \
	$(BUILD_DIR)/test_mv13 \
	$(BUILD_DIR)/test_doubling \
	$(BUILD_DIR)/test_sub2s_doubling \
	$(BUILD_DIR)/test_stream_pc \
	$(BUILD_DIR)/test_all_chars \
	$(BUILD_DIR)/test_table2 \
	$(BUILD_DIR)/test_differential \
	$(BUILD_DIR)/test_cert_adversarial \
	$(BUILD_DIR)/test_checkpoint \
	$(BUILD_DIR)/test_aux_shift

DIST_FILES := \
	LICENSE \
	README.md \
	Makefile \
	CMakeLists.txt \
	thetasolver.pc.in \
	include/theta_solver.h \
	src/stage1_fast_ball.h src/stage1_parseval.h \
	$(CORE_SRCS) \
	src/main.c \
	examples/example_basic.c \
	python/thetasolver.py \
	verify_cert.py \
	cert_to_lean.py \
	bench/bench_vs_flint.c \
	bench/bench_matched_b0.c \
	bench/dyadic_64.csv \
	bench/reproduce_ladder.py \
	$(patsubst $(BUILD_DIR)/%,tests/%.c,$(TEST_BINS)) \
	tests/parseval_outer.json

.PHONY: all lib shared cli example test test-python test-cert ladder tie-ladder bench bench-matched install uninstall dist clean

all: lib shared cli example $(TEST_BINS) $(BENCH_BIN) $(BENCH_MATCHED_BIN)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR) && chmod 0755 $(BUILD_DIR)

$(BUILD_DIR)/%.o: src/%.c include/theta_solver.h src/stage1_fast_ball.h src/stage1_parseval.h | $(BUILD_DIR)
	$(CC) $(THETA_CPPFLAGS) $(CFLAGS) -c $< -o $@ && chmod 0644 $@

lib: $(LIB_A)

$(LIB_A): $(CORE_OBJS)
	$(AR) rcs $@ $^ && chmod 0644 $@

shared: $(LIB_SO)

$(LIB_SO_FULL): $(CORE_OBJS) | $(BUILD_DIR)
	$(CC) -shared -Wl,-soname,libthetasolver.so.$(VERSION_MAJOR) $(CORE_OBJS) $(THETA_LDFLAGS) $(LDLIBS) -o $@ && chmod 0755 $@

$(LIB_SO_MAJ): $(LIB_SO_FULL)
	ln -sf $(notdir $(LIB_SO_FULL)) $@

$(LIB_SO): $(LIB_SO_MAJ)
	ln -sf $(notdir $(LIB_SO_MAJ)) $@

cli: $(CLI_BIN)

$(CLI_BIN): src/main.c $(LIB_A) include/theta_solver.h | $(BUILD_DIR)
	$(CC) $(THETA_CPPFLAGS) $(CFLAGS) -fPIE $< $(LIB_A) -pie $(THETA_LDFLAGS) $(LDLIBS) -o $@ && chmod 0755 $@

example: $(EXAMPLE_BIN)

$(EXAMPLE_BIN): examples/example_basic.c $(LIB_SO) include/theta_solver.h | $(BUILD_DIR)
	$(CC) $(THETA_CPPFLAGS) $(CFLAGS) -fPIE $< -L$(BUILD_DIR) -Wl,-rpath,'$$ORIGIN' -lthetasolver -pie $(THETA_LDFLAGS) $(LDLIBS) -o $@ && chmod 0755 $@

$(BUILD_DIR)/test_%: tests/test_%.c $(LIB_A) include/theta_solver.h | $(BUILD_DIR)
	$(CC) $(THETA_CPPFLAGS) $(CFLAGS) $< $(LIB_A) $(THETA_LDFLAGS) $(LDLIBS) -o $@ && chmod 0755 $@

$(BENCH_BIN): bench/bench_vs_flint.c $(LIB_A) include/theta_solver.h | $(BUILD_DIR)
	$(CC) $(THETA_CPPFLAGS) $(CFLAGS) -fPIE $< $(LIB_A) -pie $(THETA_LDFLAGS) $(LDLIBS) -o $@ && chmod 0755 $@

$(BENCH_MATCHED_BIN): bench/bench_matched_b0.c $(LIB_A) include/theta_solver.h | $(BUILD_DIR)
	$(CC) $(THETA_CPPFLAGS) $(CFLAGS) -fPIE $< $(LIB_A) -pie $(THETA_LDFLAGS) $(LDLIBS) -o $@ && chmod 0755 $@

bench-matched: $(BENCH_MATCHED_BIN)
	./$(BENCH_MATCHED_BIN) --threads "$(if $(THREADS),$(THREADS),1)" --s-min 3 --s-max 6 --B 64

test-python: shared
	python3 -B python/thetasolver.py

test-cert: cli
	python3 -B verify_cert.py --self-test

ladder: cli
	python3 -B bench/reproduce_ladder.py --max-rung "$(if $(LADDER_MAX),$(LADDER_MAX),1Mdec)" --threads "$(if $(THREADS),$(THREADS),8)" $(if $(FLINT_MAX_BITS),--flint-max-bits "$(FLINT_MAX_BITS)",)

tie-ladder: $(BUILD_DIR)/test_aux_shift
	OMP_NUM_THREADS="$(if $(THREADS),$(THREADS),8)" ./$(BUILD_DIR)/test_aux_shift --tie-ladder

test: $(TEST_BINS) test-python test-cert
	@for bin in $(TEST_BINS); do \
		echo "=== Running $$bin ==="; \
		$$bin || exit 1; \
	done
	@echo "=== All C/FLINT + Python FFI tests PASSED ==="

bench: $(BENCH_BIN)
	$(BENCH_BIN)

install: lib shared cli
	install -d -m 0755 "$(DESTDIR)$(PREFIX)/include" "$(DESTDIR)$(PREFIX)/lib/pkgconfig" "$(DESTDIR)$(PREFIX)/bin"
	install -m 0644 include/theta_solver.h "$(DESTDIR)$(PREFIX)/include/theta_solver.h"
	install -m 0644 $(LIB_A) "$(DESTDIR)$(PREFIX)/lib/libthetasolver.a"
	install -m 0755 $(LIB_SO_FULL) "$(DESTDIR)$(PREFIX)/lib/$(notdir $(LIB_SO_FULL))"
	ln -sf "$(notdir $(LIB_SO_FULL))" "$(DESTDIR)$(PREFIX)/lib/$(notdir $(LIB_SO_MAJ))"
	ln -sf "$(notdir $(LIB_SO_MAJ))" "$(DESTDIR)$(PREFIX)/lib/$(notdir $(LIB_SO))"
	install -m 0755 $(CLI_BIN) "$(DESTDIR)$(PREFIX)/bin/theta_cli"
	python3 -c 'import sys; s = open(sys.argv[1]).read(); s = s.replace("@PREFIX@", sys.argv[2]).replace("@VERSION@", sys.argv[3]).replace("@FLINT_PREFIX@", sys.argv[4]); open(sys.argv[5], "w").write(s)' \
		thetasolver.pc.in "$(PREFIX)" "$(VERSION)" "$(FLINT_PREFIX)" "$(DESTDIR)$(PREFIX)/lib/pkgconfig/thetasolver.pc"
	chmod 0644 "$(DESTDIR)$(PREFIX)/lib/pkgconfig/thetasolver.pc"
	@echo "Installed libthetasolver $(VERSION) to $(DESTDIR)$(PREFIX)"

uninstall:
	rm -f "$(DESTDIR)$(PREFIX)/include/theta_solver.h" \
	      "$(DESTDIR)$(PREFIX)/lib/libthetasolver.a" \
	      "$(DESTDIR)$(PREFIX)/lib/$(notdir $(LIB_SO_FULL))" \
	      "$(DESTDIR)$(PREFIX)/lib/$(notdir $(LIB_SO_MAJ))" \
	      "$(DESTDIR)$(PREFIX)/lib/$(notdir $(LIB_SO))" \
	      "$(DESTDIR)$(PREFIX)/lib/pkgconfig/thetasolver.pc" \
	      "$(DESTDIR)$(PREFIX)/bin/theta_cli"

dist:
	mkdir -p $(DIST_DIR) && chmod 0755 $(DIST_DIR)
	rm -rf $(DIST_DIR)/$(DIST_NAME)
	mkdir -p $(DIST_DIR)/$(DIST_NAME)
	tar cf - $(DIST_FILES) | (cd $(DIST_DIR)/$(DIST_NAME) && tar xf -)
	find $(DIST_DIR)/$(DIST_NAME) -type d -exec chmod 0755 {} +
	find $(DIST_DIR)/$(DIST_NAME) -type f -exec chmod 0644 {} +
	tar --sort=name --owner=0 --group=0 --numeric-owner -czf $(DIST_DIR)/$(DIST_NAME).tar.gz -C $(DIST_DIR) $(DIST_NAME)
	chmod 0644 $(DIST_DIR)/$(DIST_NAME).tar.gz
	rm -rf $(DIST_DIR)/$(DIST_NAME)
	(cd $(DIST_DIR) && sha256sum $(DIST_NAME).tar.gz > $(DIST_NAME).tar.gz.sha256 && chmod 0644 $(DIST_NAME).tar.gz.sha256)
	@echo "Built release archive: $(DIST_DIR)/$(DIST_NAME).tar.gz"

clean:
	rm -rf $(BUILD_DIR) $(DIST_DIR)
