// K-means sequencial 

/*
 * ---------------------------------------------------------------------
 * TEMPOS DE EXECUCAO
 * Dataset: HIGGS (UCI) - primeiras 2.000.000 linhas, sem a coluna de classe
 * N=2000000  D=28  K=32  max_iter=20 (20 iteracoes executadas)
 * SSE final de referencia: 2.391578e+07
 *
 *   Versao                  Tempo (s)   Speedup vs sequencial
 *   Sequencial              16.6410     1.00
 *   OpenMP  1 thread        
 *   OpenMP  2 threads       
 *   OpenMP  4 threads       
 *   OpenMP  8 threads       
 *   OpenMP 16 threads       
 *   OpenMP 32 threads       
 *   CUDA                    
 *
 * 
 * Compilacao: gcc -O3 -o K_means_seq K_means_seq.c -lm
 * Execucao  : .\K_means_seq.exe higgs.csv 32 20
 * 
 * ---------------------------------------------------------------------
 */

#include "carregar_base.h"

int main(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr, "Uso: %s <arquivo.csv> <K> <max_iter>\n", argv[0]);
        return 1;
    }
    const char *path = argv[1];
    int K = atoi(argv[2]);
    int max_iter = atoi(argv[3]);

    long N;
    int D;
    float *data = load_dataset(path, &N, &D);
    fprintf(stderr, "Dataset carregado: N=%ld D=%d\n", N, D);

    float *cent = (float *)malloc((size_t)K * D * sizeof(float));
    double *sums = (double *)malloc((size_t)K * D * sizeof(double));
    long *counts = (long *)malloc((size_t)K * sizeof(long));
    int *labels = (int *)malloc((size_t)N * sizeof(int));
    for (long i = 0; i < N; i++) labels[i] = -1;
    init_centroids(data, N, D, K, cent);

    int iters = 0;
    double sse = 0.0;

    double t0 = wtime();
    for (int it = 0; it < max_iter; it++) {
        memset(sums, 0, (size_t)K * D * sizeof(double));
        memset(counts, 0, (size_t)K * sizeof(long));
        long changed = 0;
        sse = 0.0;

        /* ---- 1) ASSIGN + acumulo das somas (laço principal: O(N*K*D)) ---- */
        for (long i = 0; i < N; i++) {
            const float *x = data + (size_t)i * D;
            float best = FLT_MAX;
            int bk = 0;
            for (int k = 0; k < K; k++) {
                const float *c = cent + (size_t)k * D;
                float dist = 0.0f;
                for (int d = 0; d < D; d++) {
                    float diff = x[d] - c[d];
                    dist += diff * diff;
                }
                if (dist < best) { best = dist; bk = k; }
            }
            if (labels[i] != bk) { labels[i] = bk; changed++; }
            sse += best;
            counts[bk]++;
            for (int d = 0; d < D; d++) sums[(size_t)bk * D + d] += x[d];
        }

        /* ---- 2) UPDATE dos centroides (media); cluster vazio mantem o centroide ---- */
        for (int k = 0; k < K; k++) {
            if (counts[k] > 0)
                for (int d = 0; d < D; d++)
                    cent[(size_t)k * D + d] = (float)(sums[(size_t)k * D + d] / (double)counts[k]);
        }

        iters = it + 1;
        if (changed == 0) break; /* convergiu */
    }
    double t1 = wtime();

    print_result("Sequencial", N, D, K, iters, sse, cent, counts, t1 - t0);

    free(data); free(cent); free(sums); free(counts); free(labels);
    return 0;
}
