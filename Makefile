CC = mpicc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra
LDLIBS = -lmatio -lhdf5 -lopenblas -lm

SOURCES = src/main.c src/part1.c starter/knnio.c
HEADERS = src/part1.h starter/knnio.h

knn: $(SOURCES) $(HEADERS)
	$(CC) $(CPPFLAGS) -Istarter $(CFLAGS) $(LDFLAGS) -o $@ $(SOURCES) $(LDLIBS)

clean:
	rm -f knn

.PHONY: clean
