CC = mpicc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra
LDLIBS = -lmatio -lhdf5 -lopenblas -lm

SOURCES = src/main.c src/knn.c src/knn_ring.c src/knn_kernels.c src/knn_part3.c starter/knnio.c
HEADERS = src/knn.h src/knn_kernels.h starter/knnio.h

knn: $(SOURCES) $(HEADERS)
	$(CC) $(CPPFLAGS) -Istarter $(CFLAGS) $(LDFLAGS) -o $@ $(SOURCES) $(LDLIBS)

clean:
	rm -f knn

.PHONY: clean
