CC = mpicc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra
LDLIBS = -lmatio -lhdf5 -lopenblas -lm

QUERY_TILE ?=
CANDIDATE_TILE ?=
TILE_CPPFLAGS = $(if $(QUERY_TILE),-DQUERY_TILE=$(QUERY_TILE)) \
                $(if $(CANDIDATE_TILE),-DCANDIDATE_TILE=$(CANDIDATE_TILE))
BUILD_FLAGS := $(CC) $(CPPFLAGS) $(TILE_CPPFLAGS) $(CFLAGS) $(LDFLAGS) $(LDLIBS)

SOURCES = src/main.c src/knn.c src/knn_ring.c src/knn_kernels.c src/knn_part3.c starter/knnio.c
HEADERS = src/knn.h src/knn_kernels.h starter/knnio.h

knn: Makefile $(SOURCES) $(HEADERS)
	$(CC) $(CPPFLAGS) $(TILE_CPPFLAGS) -Istarter $(CFLAGS) $(LDFLAGS) -o $@ $(SOURCES) $(LDLIBS)
	@printf '%s\n' '$(subst ','"'"',$(BUILD_FLAGS))' > .knn-build-flags

# Rebuild when the flags differ from the last successful build.
ifneq ($(file <.knn-build-flags),$(BUILD_FLAGS))
knn: FORCE
endif

FORCE:

clean:
	rm -f knn .knn-build-flags

.PHONY: clean FORCE
