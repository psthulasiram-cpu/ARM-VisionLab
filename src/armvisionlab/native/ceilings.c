/* What one CPU can do at most: arithmetic per instruction type, and memory bandwidth.
 *
 * Each arithmetic loop keeps 24 independent accumulators in registers and touches no memory,
 * so nothing but the execution units limits it. That is the ceiling a real kernel is judged
 * against. The loops are assembly so that a compiler cannot change what is measured.
 *
 * Usage: ceilings THREADS SECONDS TEST...
 * Prints one line per test: NAME OPERATIONS_OR_BYTES_PER_SECOND
 */
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CHUNK 20000        /* loop iterations between clock reads */
#define MAX_THREADS 256
#define TOTAL_BYTES (768u << 20) /* far larger than any cache on the machines used here */

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

#if defined(__aarch64__)
#define ONE(op, d, s, n) op " v" #n "." d ", v30." s ", v31." s "\n"
#define ZERO(op, d, s, n) "movi v" #n ".16b, #0\n"
#define EACH(ONE, op, d, s)                                                                   \
  ONE(op, d, s, 0) ONE(op, d, s, 1) ONE(op, d, s, 2) ONE(op, d, s, 3) ONE(op, d, s, 4)        \
  ONE(op, d, s, 5) ONE(op, d, s, 6) ONE(op, d, s, 7) ONE(op, d, s, 8) ONE(op, d, s, 9)        \
  ONE(op, d, s, 10) ONE(op, d, s, 11) ONE(op, d, s, 12) ONE(op, d, s, 13) ONE(op, d, s, 14)   \
  ONE(op, d, s, 15) ONE(op, d, s, 16) ONE(op, d, s, 17) ONE(op, d, s, 18) ONE(op, d, s, 19)   \
  ONE(op, d, s, 20) ONE(op, d, s, 21) ONE(op, d, s, 22) ONE(op, d, s, 23)
#define CLOBBER                                                                               \
  "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",     \
      "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v30", "v31", "cc"
/* `unit` is the bit pattern of 1 in the operand type, repeated to fill 32 bits */
#define KERNEL(name, op, d, s, unit)                                                          \
  static void name(void) {                                                                    \
    uint64_t n = CHUNK;                                                                       \
    __asm__ volatile("dup v30.4s, %w1\ndup v31.4s, %w1\n" EACH(ZERO, op, d, s)                \
                     "1:\n" EACH(ONE, op, d, s) "subs %0, %0, #1\nb.ne 1b\n"                  \
                     : "+r"(n) : "r"(unit) : CLOBBER);                                        \
  }
KERNEL(fmla_fp32, "fmla", "4s", "4s", 0x3f800000u)
KERNEL(fmla_fp16, "fmla", "8h", "8h", 0x3c003c00u)
KERNEL(bfmmla, "bfmmla", "4s", "8h", 0x3f803f80u)
KERNEL(sdot, "sdot", "4s", "16b", 0x01010101u)
KERNEL(smmla, "smmla", "4s", "16b", 0x01010101u)
#endif

/* operations per instruction: one multiply-add counts as two */
static const struct {
  const char *name;
  void (*run)(void);
  double ops;
} ARITHMETIC[] = {
#if defined(__aarch64__)
    {"fmla_fp32", fmla_fp32, 8}, {"fmla_fp16", fmla_fp16, 16}, {"bfmmla_bf16", bfmmla, 32},
    {"sdot_int8", sdot, 32},     {"smmla_int8", smmla, 64},
#endif
    {NULL, NULL, 0}};

typedef struct {
  const char *test;
  double seconds, rate;
  int threads;
} Job;
static atomic_int ready;

typedef uint64_t Pair __attribute__((vector_size(16)));

/* Eight running sums, so that the latency of one addition does not limit the loop. */
static uint64_t sum_all(const double *data, size_t n) {
  const Pair *p = (const Pair *)data;
  Pair s[8] = {{0}};
  for (size_t i = 0; i + 8 <= n / 2; i += 8)
    for (int k = 0; k < 8; k++) s[k] += p[i + (size_t)k];
  for (int k = 1; k < 8; k++) s[0] += s[k];
  return s[0][0] + s[0][1];
}

static double memory_test(const Job *job, int triad) {
  size_t n = TOTAL_BYTES / 3 / sizeof(double) / (size_t)job->threads;
  double *a = malloc(n * sizeof *a), *b = malloc(n * sizeof *b), *c = malloc(n * sizeof *c);
  if (!a || !b || !c) exit(1);
  for (size_t i = 0; i < n; i++) a[i] = 0, b[i] = 1, c[i] = 2; /* each thread touches its own */
  atomic_fetch_add(&ready, 1);
  while (atomic_load(&ready) < job->threads) {}
  double start = now(), end, bytes = 0;
  volatile uint64_t sink = 0;
  do {
    if (triad) {
      for (size_t i = 0; i < n; i++) a[i] = b[i] + 3.0 * c[i];
      __asm__ volatile("" ::"r"(a) : "memory");
      bytes += 3.0 * (double)(n * sizeof *a);
    } else {
      sink += sum_all(a, n) + sum_all(b, n) + sum_all(c, n);
      bytes += 3.0 * (double)(n * sizeof *a);
    }
    end = now();
  } while (end - start < job->seconds);
  free(a), free(b), free(c);
  return bytes / (end - start);
}

static void *work(void *arg) {
  Job *job = arg;
  if (!strcmp(job->test, "read") || !strcmp(job->test, "triad")) {
    job->rate = memory_test(job, job->test[0] == 't');
    return NULL;
  }
  for (int i = 0; ARITHMETIC[i].name; i++) {
    if (strcmp(ARITHMETIC[i].name, job->test)) continue;
    atomic_fetch_add(&ready, 1);
    while (atomic_load(&ready) < job->threads) {}
    double start = now(), end, count = 0;
    do {
      ARITHMETIC[i].run();
      count += 24.0 * CHUNK * ARITHMETIC[i].ops;
      end = now();
    } while (end - start < job->seconds);
    job->rate = count / (end - start);
    return NULL;
  }
  fprintf(stderr, "unknown test: %s\n", job->test);
  exit(2);
}

int main(int argc, char **argv) {
  if (argc < 4) return 2;
  int threads = atoi(argv[1]);
  if (threads < 1 || threads > MAX_THREADS) return 2;
  for (int t = 3; t < argc; t++) {
    pthread_t id[MAX_THREADS];
    Job job[MAX_THREADS];
    double total = 0;
    atomic_store(&ready, 0);
    for (int i = 0; i < threads; i++) {
      job[i] = (Job){argv[t], atof(argv[2]), 0, threads};
      if (pthread_create(&id[i], NULL, work, &job[i])) return 1;
    }
    for (int i = 0; i < threads; i++) pthread_join(id[i], NULL), total += job[i].rate;
    printf("%s %.6g\n", argv[t], total);
    fflush(stdout);
  }
  return 0;
}
