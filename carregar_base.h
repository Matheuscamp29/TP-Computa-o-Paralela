#ifndef CARREGAR_BASE_H
#define CARREGAR_BASE_H

/* habilita clock_gettime/CLOCK_MONOTONIC (POSIX) mesmo com -std=c11 etc.
 * Precisa vir ANTES de qualquer #include de sistema. */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <float.h>
#include <time.h>

#define MAX_COLS 4096
#define LINE_BUF (1 << 17)

#ifdef _WIN32
#include <windows.h>
static inline double wtime(void)
{
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}
#else
static inline double wtime(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif

/* Le os numeros de uma linha (separadores: virgula, espaco, tab) */
static int parse_line(char *s, float *out, int max)
{
    int n = 0;
    char *p = s;
    while (*p) {
        while (*p == ',' || *p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (!*p) break;
        char *end;
        float v = strtof(p, &end);
        if (end == p) break; /* nao e numero */
        if (n < max) out[n] = v;
        n++;
        p = end;
    }
    return n;
}

/* Carrega o dataset: matriz N x D (row-major, float) */
static float *load_dataset(const char *path, long *N_out, int *D_out)
{
    FILE *f = fopen(path, "r");
    if (!f) { perror("fopen"); exit(1); }

    char *line = (char *)malloc(LINE_BUF);
    float *tmp = (float *)malloc(MAX_COLS * sizeof(float));
    float *data = NULL;
    long cap = 0, N = 0;
    int D = 0;

    while (fgets(line, LINE_BUF, f)) {
        int n = parse_line(line, tmp, MAX_COLS);
        if (n == 0) continue;
        if (D == 0) D = n;
        if (n != D) continue; /* linha malformada */
        if (N == cap) {
            cap = cap ? cap * 2 : (1L << 16);
            data = (float *)realloc(data, (size_t)cap * D * sizeof(float));
            if (!data) { fprintf(stderr, "sem memoria\n"); exit(1); }
        }
        memcpy(data + (size_t)N * D, tmp, (size_t)D * sizeof(float));
        N++;
    }
    fclose(f);
    free(line);
    free(tmp);
    if (N == 0 || D == 0) { fprintf(stderr, "dataset vazio/invalido\n"); exit(1); }
    data = (float *)realloc(data, (size_t)N * D * sizeof(float));
    *N_out = N;
    *D_out = D;
    return data;
}

/* Inicializacao deterministica: centroide k = ponto de indice k*N/K
 * (igual nas 3 versoes => resultados comparaveis) */
static void init_centroids(const float *data, long N, int D, int K, float *cent)
{
    for (int k = 0; k < K; k++) {
        long idx = (long)((double)k * (double)N / (double)K);
        memcpy(cent + (size_t)k * D, data + (size_t)idx * D, (size_t)D * sizeof(float));
    }
}

/* Resumo padronizado (SSE e tamanhos dos clusters servem para validar
 * que as 3 versoes chegam ao mesmo resultado) */
static void print_result(const char *version, long N, int D, int K, int iters,
                         double sse, const float *cent, const long *counts,
                         double t_kmeans)
{
    printf("Versao            : %s\n", version);
    printf("Pontos (N)        : %ld\n", N);
    printf("Dimensoes (D)     : %d\n", D);
    printf("Clusters (K)      : %d\n", K);
    printf("Iteracoes         : %d\n", iters);
    printf("SSE final         : %.6e\n", sse);
    printf("Tamanho clusters  :");
    for (int k = 0; k < K; k++) printf(" %ld", counts[k]);
    printf("\n");
    printf("Centroide 0 (ate 5 dims):");
    for (int d = 0; d < D && d < 5; d++) printf(" %.4f", cent[d]);
    printf("\n");
    printf("TEMPO_KMEANS_S: %.4f\n", t_kmeans);
}

#endif /* CARREGAR_BASE_H */
