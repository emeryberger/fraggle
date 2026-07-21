/*
 * fragtrace -- a malloc-interposition shim that records an allocation trace
 * fraggle can consume.
 *
 * Loaded via LD_PRELOAD (Linux) or DYLD_INSERT_LIBRARIES (macOS), it wraps the
 * allocation entry points and emits one JSONL event per call to a trace file,
 * in the schema fraggle reads:
 *
 *     {"ts":<n>,"op":"alloc","id":<ptr>,"size":<bytes>,"addr":<ptr>}
 *     {"ts":<n>,"op":"free","id":<ptr>}
 *
 * The object id IS the returned pointer (unique among live objects); addr is
 * that same pointer, so the trace is address-resolved. fraggle rebases the raw
 * pointers (subtracting the lowest observed address) when it computes the
 * ACHIEVED footprint, so the absolute pointer values do not matter -- only the
 * relative layout does.
 *
 * IMPORTANT -- what this measures: interposition sees the *request stream* the
 * program makes of its allocator, not the allocator's internal free lists.
 * Swapping the underlying allocator (mimalloc/jemalloc/...) changes nothing in
 * the trace: the program asks for the same bytes at the same times. The value
 * is a realistic workload to feed fraggle -- "how small could this program's
 * peak footprint have been under an optimal static, non-moving placement?"
 *
 * Async-safety: the hot path uses a thread-local recursion guard and a single
 * raw write(2) of a preformatted line -- no stdio, no heap, no locks beyond an
 * atomic counter. Lines may interleave under heavy threading, but each line is
 * atomic and carries a monotonic ts, so order is recoverable.
 *
 * Configuration (environment):
 *   FRAGTRACE_OUT   path to the trace file (default: fragtrace.jsonl)
 *
 * Build: see tracer/Makefile ("make"). No dependencies beyond a C compiler
 * (and libdl on Linux).
 */

#define _GNU_SOURCE
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>

/* ---- platform: how we obtain the real allocator and interpose ---------- */

#if defined(__APPLE__)
/*
 * macOS: no LD_PRELOAD symbol override. We define our own functions and register
 * them with DYLD_INTERPOSE, calling the real libc symbols directly (they remain
 * visible). No dlsym bootstrap needed.
 */
#include <malloc/malloc.h>

#define REAL_MALLOC  malloc
#define REAL_FREE    free
#define REAL_CALLOC  calloc
#define REAL_REALLOC realloc
#define REAL_POSIX_MEMALIGN posix_memalign

extern void *malloc(size_t);
extern void  free(void *);
extern void *calloc(size_t, size_t);
extern void *realloc(void *, size_t);
extern int   posix_memalign(void **, size_t, size_t);

#else
/*
 * Linux/glibc: define the standard names so they override via LD_PRELOAD, and
 * resolve the real symbols lazily with dlsym(RTLD_NEXT, ...). dlsym itself may
 * call calloc once during init, so calloc has a tiny static-buffer bootstrap.
 */
#include <dlfcn.h>

static void *(*real_malloc)(size_t) = NULL;
static void  (*real_free)(void *) = NULL;
static void *(*real_calloc)(size_t, size_t) = NULL;
static void *(*real_realloc)(void *, size_t) = NULL;
static int   (*real_posix_memalign)(void **, size_t, size_t) = NULL;

#define REAL_MALLOC  real_malloc
#define REAL_FREE    real_free
#define REAL_CALLOC  real_calloc
#define REAL_REALLOC real_realloc
#define REAL_POSIX_MEMALIGN real_posix_memalign

/* Static bootstrap buffer for calloc calls that arrive before dlsym resolves
 * the real symbols (dlsym itself may call calloc). Never freed; tiny. */
static char g_bootstrap[65536];
static _Atomic size_t g_bootstrap_used = 0;

static void resolve_real(void) {
    if (!real_malloc) {
        real_malloc  = dlsym(RTLD_NEXT, "malloc");
        real_free    = dlsym(RTLD_NEXT, "free");
        real_calloc  = dlsym(RTLD_NEXT, "calloc");
        real_realloc = dlsym(RTLD_NEXT, "realloc");
        real_posix_memalign = dlsym(RTLD_NEXT, "posix_memalign");
    }
}

/* Was `ptr` handed out from the bootstrap buffer? Such pointers must not be
 * passed to the real free(). */
static int is_bootstrap(void *ptr) {
    return (char *)ptr >= g_bootstrap &&
           (char *)ptr < g_bootstrap + sizeof(g_bootstrap);
}
#endif

/* ---- trace output ------------------------------------------------------- */

static atomic_uint_least64_t g_ts = 0;
static _Atomic int g_fd = -1;
static __thread int g_in_hook = 0;  /* recursion guard, per thread */

/* Open the trace file once, race-tolerant (last opener wins; fd leak bounded). */
static int trace_fd(void) {
    int fd = atomic_load_explicit(&g_fd, memory_order_acquire);
    if (fd >= 0) return fd;
    const char *path = getenv("FRAGTRACE_OUT");
    if (!path) path = "fragtrace.jsonl";
    fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    int expected = -1;
    if (!atomic_compare_exchange_strong(&g_fd, &expected, fd)) {
        if (fd >= 0) close(fd);          /* someone else won the race */
        fd = atomic_load_explicit(&g_fd, memory_order_acquire);
    }
    return fd;
}

static void put_str(char *buf, size_t *pos, const char *s) {
    size_t n = strlen(s);
    memcpy(buf + *pos, s, n);
    *pos += n;
}

static void put_u64(char *buf, size_t *pos, uint64_t v) {
    char tmp[20];
    int n = 0;
    if (v == 0) { buf[(*pos)++] = '0'; return; }
    while (v) { tmp[n++] = (char)('0' + (v % 10)); v /= 10; }
    while (n) buf[(*pos)++] = tmp[--n];
}

static void emit_alloc(void *ptr, size_t size) {
    if (!ptr) return;
    int fd = trace_fd();
    if (fd < 0) return;
    uint64_t ts = atomic_fetch_add_explicit(&g_ts, 1, memory_order_relaxed);
    uintptr_t id = (uintptr_t)ptr;
    char buf[160];
    size_t p = 0;
    put_str(buf, &p, "{\"ts\":");
    put_u64(buf, &p, ts);
    put_str(buf, &p, ",\"op\":\"alloc\",\"id\":");
    put_u64(buf, &p, (uint64_t)id);
    put_str(buf, &p, ",\"size\":");
    put_u64(buf, &p, (uint64_t)size);
    put_str(buf, &p, ",\"addr\":");
    put_u64(buf, &p, (uint64_t)id);
    buf[p++] = '}'; buf[p++] = '\n';
    (void)!write(fd, buf, p);
}

static void emit_free(void *ptr) {
    if (!ptr) return;
    int fd = trace_fd();
    if (fd < 0) return;
    uint64_t ts = atomic_fetch_add_explicit(&g_ts, 1, memory_order_relaxed);
    uintptr_t id = (uintptr_t)ptr;
    char buf[96];
    size_t p = 0;
    put_str(buf, &p, "{\"ts\":");
    put_u64(buf, &p, ts);
    put_str(buf, &p, ",\"op\":\"free\",\"id\":");
    put_u64(buf, &p, (uint64_t)id);
    buf[p++] = '}'; buf[p++] = '\n';
    (void)!write(fd, buf, p);
}

/* ---- interposed entry points ------------------------------------------- */

void *frag_malloc(size_t size) {
#if !defined(__APPLE__)
    resolve_real();
#endif
    void *ptr = REAL_MALLOC(size);
    if (!g_in_hook) { g_in_hook = 1; emit_alloc(ptr, size); g_in_hook = 0; }
    return ptr;
}

void frag_free(void *ptr) {
#if !defined(__APPLE__)
    resolve_real();
    if (is_bootstrap(ptr)) return;   /* never free the bootstrap buffer */
#endif
    if (!g_in_hook) { g_in_hook = 1; emit_free(ptr); g_in_hook = 0; }
    REAL_FREE(ptr);
}

void *frag_calloc(size_t n, size_t size) {
#if !defined(__APPLE__)
    resolve_real();
    if (!real_calloc) {
        /* Pre-resolution (dlsym's own calloc): serve from the bootstrap buffer,
         * zeroed. These are never traced and never freed. */
        size_t total = n * size;
        size_t off = atomic_fetch_add_explicit(&g_bootstrap_used, total,
                                                memory_order_relaxed);
        if (off + total > sizeof(g_bootstrap)) return NULL;
        return g_bootstrap + off;   /* already zero (static storage) */
    }
#endif
    void *ptr = REAL_CALLOC(n, size);
    if (!g_in_hook) { g_in_hook = 1; emit_alloc(ptr, n * size); g_in_hook = 0; }
    return ptr;
}

void *frag_realloc(void *old, size_t size) {
#if !defined(__APPLE__)
    resolve_real();
#endif
    void *ptr = REAL_REALLOC(old, size);
    if (!g_in_hook) {
        g_in_hook = 1;
        /* model realloc as free(old) + alloc(new), matching the heap replayer */
        if (old) emit_free(old);
        emit_alloc(ptr, size);
        g_in_hook = 0;
    }
    return ptr;
}

int frag_posix_memalign(void **out, size_t align, size_t size) {
#if !defined(__APPLE__)
    resolve_real();
#endif
    int rc = REAL_POSIX_MEMALIGN(out, align, size);
    if (rc == 0 && !g_in_hook) { g_in_hook = 1; emit_alloc(*out, size); g_in_hook = 0; }
    return rc;
}

/* ---- registration ------------------------------------------------------ */

#if defined(__APPLE__)
/* DYLD_INTERPOSE: pair each replacement with the symbol it replaces. */
#define DYLD_INTERPOSE(_replace, _replacee) \
    __attribute__((used)) static struct { const void *r; const void *o; } \
    _interpose_##_replacee __attribute__((section("__DATA,__interpose"))) = \
    { (const void *)(unsigned long)&_replace, (const void *)(unsigned long)&_replacee };

DYLD_INTERPOSE(frag_malloc, malloc)
DYLD_INTERPOSE(frag_free, free)
DYLD_INTERPOSE(frag_calloc, calloc)
DYLD_INTERPOSE(frag_realloc, realloc)
DYLD_INTERPOSE(frag_posix_memalign, posix_memalign)
#else
/* Linux: export the standard names so the dynamic loader binds to us first. */
void *malloc(size_t size) { return frag_malloc(size); }
void  free(void *ptr) { frag_free(ptr); }
void *calloc(size_t n, size_t size) { return frag_calloc(n, size); }
void *realloc(void *old, size_t size) { return frag_realloc(old, size); }
int   posix_memalign(void **out, size_t align, size_t size) {
    return frag_posix_memalign(out, align, size);
}
#endif
