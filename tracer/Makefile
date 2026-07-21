# Build the fragtrace malloc-interposition tracer.
#
#   make            # build the shared library for the host platform
#   make test       # build + run an end-to-end smoke test (emits + validates JSONL)
#   make clean
#
# Platform is auto-detected: .dylib + DYLD_INSERT_LIBRARIES on macOS, .so +
# LD_PRELOAD on Linux. No dependencies beyond a C compiler (and libdl on Linux).

CC      ?= cc
CFLAGS  ?= -O2 -Wall -Wextra -fPIC
UNAME   := $(shell uname -s)

ifeq ($(UNAME),Darwin)
  LIB     := libfragtrace.dylib
  LDFLAGS := -dynamiclib
  PRELOAD := DYLD_INSERT_LIBRARIES
else
  LIB     := libfragtrace.so
  LDFLAGS := -shared
  LIBS    := -ldl
  PRELOAD := LD_PRELOAD
endif

.PHONY: all test clean

all: $(LIB)

$(LIB): fragtrace.c
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $< $(LIBS)

# End-to-end: trace a tiny program, then confirm the output is valid JSONL in
# the schema fraggle consumes.
test: $(LIB)
	@printf '#include <stdlib.h>\nint main(){void*p[8];for(int i=0;i<8;i++)p[i]=malloc(64*(i+1));for(int i=0;i<8;i+=2)free(p[i]);for(int i=1;i<8;i+=2)free(p[i]);return 0;}\n' > /tmp/_fragtest.c
	$(CC) -O0 -o /tmp/_fragtest /tmp/_fragtest.c
	FRAGTRACE_OUT=/tmp/_fragtest.jsonl $(PRELOAD)=./$(LIB) /tmp/_fragtest
	@echo "--- captured trace ---"
	@cat /tmp/_fragtest.jsonl
	@python3 -c "import json; rows=[json.loads(l) for l in open('/tmp/_fragtest.jsonl') if l.strip()]; assert all('op' in r for r in rows); print('OK:', len(rows), 'valid JSONL events')"

clean:
	rm -f $(LIB) /tmp/_fragtest /tmp/_fragtest.c /tmp/_fragtest.jsonl
