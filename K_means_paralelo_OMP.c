/*
 * K-means paralelo com OpenMP (CPU multicore)
 * ---------------------------------------------------------------------
 * TEMPOS DE EXECUCAO (media de 3 execucoes)
 * Maquina de teste: PC do Matheus - <preencher: processador, memoria, SO, versao do gcc>
 *                   (CPU com 20 threads logicas)
 * Dataset: HIGGS (UCI) - primeiras 2.000.000 linhas, sem a coluna de classe
 * N=2000000  D=28  K=32  max_iter=20 (20 iteracoes executadas)
 * SSE final de referencia: 2.391578e+07 (igual ao da versao sequencial)
 *
 *   Versao                  Tempo (s)   Speedup   Eficiencia
 *   Sequencial              10.1738     1.00      -
 *   OpenMP  1 thread        10.4204     0.98      97.6%
 *   OpenMP  2 threads        5.1557     1.97      98.7%
 *   OpenMP  4 threads        2.8231     3.60      90.1%
 *   OpenMP  8 threads        2.0572     4.95      61.8%
 *   OpenMP 16 threads        1.4781     6.88      43.0%
 *   OpenMP 32 threads (*)    1.4038     7.25      36.2%
 *
 *   (*) executado com 20 threads, o maximo de threads logicas da CPU
 *   (speedup = tempo sequencial / tempo paralelo, medidos na mesma maquina;
 *    eficiencia = speedup / numero de threads)
 *
 *   Para comparacao, a versao CUDA (K_means_paralelo_cuda.cu) foi medida em
 *   outra maquina (Google Colab, GPU Tesla T4): sequencial no CPU do Colab
 *   29.767 s, CUDA 0.669 s, speedup 44.5x.
 *
 * Compilacao: gcc -O3 -fopenmp -o K_means_omp K_means_paralelo_OMP.c -lm
 * Execucao  : ./K_means_omp higgs.csv 32 20 8        (8 threads)
 *         ou  OMP_NUM_THREADS=8 ./K_means_omp higgs.csv 32 20
 * ---------------------------------------------------------------------
 *
 * MUDANCAS REALIZADAS EM RELACAO A VERSAO SEQUENCIAL:
 *
 *  - O laco principal sobre os N pontos (ASSIGN + acumulo das somas), que e
 *    O(N*K*D) e concentra praticamente todo o tempo, foi dividido entre as
 *    threads com "#pragma omp for schedule(static)": cada thread recebe um
 *    bloco contiguo de pontos e calcula, para eles, o centroide mais proximo.
 *    Os pontos sao independentes entre si (so leem os centroides), por isso
 *    o laco pode ser repartido sem alterar o resultado.
 *
 *  - As variaveis que todas as iteracoes atualizam (sse, changed, sums[] e
 *    counts[]) virariam uma condicao de corrida: duas threads somando na
 *    mesma posicao ao mesmo tempo perderiam atualizacoes. Solucao:
 *      sse e changed -> clausula reduction(+:...): cada thread soma em uma
 *                       copia privada e o OpenMP junta tudo no final;
 *      sums e counts -> cada thread acumula em vetores privados (local_sums,
 *                       local_counts) e, ao terminar seus pontos, soma-os nos
 *                       vetores globais dentro de "#pragma omp critical".
 *                       A secao critica roda 1 vez por thread por iteracao
 *                       (custo O(K*D)), desprezivel frente ao laco O(N*K*D).
 *    Usar "omp atomic" ou "omp critical" dentro do laco dos pontos daria o
 *    resultado certo, mas serializaria o acumulo e acabaria com o speedup.
 *
 *  - labels[i] continua sendo escrito sem protecao: cada ponto i e tratado
 *    por uma unica thread, logo nao ha disputa.
 *
 *  - O passo UPDATE dos centroides (media, O(K*D)) e a leitura da base
 *    continuam sequenciais, pois seu custo e desprezivel. O tempo e medido
 *    com a mesma funcao wtime() (tempo de parede) das outras versoes.
 *
 *  - O numero de threads vem do 4o argumento (opcional) ou da variavel de
 *    ambiente OMP_NUM_THREADS. SSE e tamanhos dos clusters devem ser iguais
 *    aos da versao sequencial, o que valida a paralelizacao.
 * ---------------------------------------------------------------------
 */

#include "carregar_base.h"
#include <omp.h>

int main(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr, "Uso: %s <arquivo.csv> <K> <max_iter> [num_threads]\n", argv[0]);
        return 1;
    }
    const char *path = argv[1];
    int K = atoi(argv[2]);
    int max_iter = atoi(argv[3]);
    if (argc >= 5 && atoi(argv[4]) > 0) omp_set_num_threads(atoi(argv[4])); /* OpenMP: numero de threads */
    int nthreads = omp_get_max_threads();

    long N;
    int D;
    float *data = load_dataset(path, &N, &D);
    fprintf(stderr, "Dataset carregado: N=%ld D=%d | threads OpenMP: %d\n", N, D, nthreads);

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

        /* ---- 1) ASSIGN + acumulo das somas (laço principal: O(N*K*D)) ----
         * OpenMP: regiao paralela. sse e changed sao combinados pela clausula
         * reduction; sums e counts recebem copias privadas por thread. */
        #pragma omp parallel reduction(+ : sse, changed)
        {
            /* acumuladores privados desta thread (comecam zerados) */
            double *local_sums = (double *)calloc((size_t)K * D, sizeof(double));
            long *local_counts = (long *)calloc((size_t)K, sizeof(long));

            /* OpenMP: os N pontos sao divididos em blocos contiguos, um por thread */
            #pragma omp for schedule(static)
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
                if (labels[i] != bk) { labels[i] = bk; changed++; } /* labels[i]: so esta thread */
                sse += best;                                       /* copia privada (reduction) */
                local_counts[bk]++;                                /* vetores privados: sem corrida */
                for (int d = 0; d < D; d++) local_sums[(size_t)bk * D + d] += x[d];
            }

            /* OpenMP: junta as parciais desta thread nos vetores globais,
             * uma thread de cada vez (roda 1 vez por thread por iteracao) */
            #pragma omp critical
            {
                for (int j = 0; j < K * D; j++) sums[j] += local_sums[j];
                for (int k = 0; k < K; k++) counts[k] += local_counts[k];
            }
            free(local_sums);
            free(local_counts);
        } /* fim da regiao paralela: barreira implicita, sums/counts/sse/changed completos */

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

    char versao[64];
    snprintf(versao, sizeof versao, "OpenMP (%d threads)", nthreads);
    print_result(versao, N, D, K, iters, sse, cent, counts, t1 - t0);

    free(data); free(cent); free(sums); free(counts); free(labels);
    return 0;
}
