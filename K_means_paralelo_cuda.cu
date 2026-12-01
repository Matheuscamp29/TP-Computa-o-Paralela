/*
 * K-means paralelo com CUDA
 * ---------------------------------------------------------------------
 * TEMPOS DE EXECUCAO (Google Colab, GPU Tesla T4)
 * N=2000000  D=28  K=32  max_iter=20 (20 iteracoes executadas)
 *
 *   Versao                      Tempo       Speedup
 *   Sequencial (CPU do Colab)   29.767 s    1.00
 *   CUDA                        0.669 s     44.5x
 *
 * Compilacao: nvcc -O3 -arch=sm_75 -o K_means_cuda K_means_paralelo_cuda.cu
 *             (ou -arch=native para usar a GPU da propria maquina)
 * Execucao  : ./K_means_cuda higgs.csv 32 20
 * ---------------------------------------------------------------------
 *
 * MUDANCAS REALIZADAS EM RELACAO A VERSAO SEQUENCIAL:
 *
 *  -  O processamento dos pontos, que antes era feito um por vez pela CPU, foi passado para a GPU 
 *    por meio do kernel assign_kernel, permitindo processar varios pontos ao mesmo tempo.
 *
 *  -  O calculo das distancias e a escolha do cluster mais proximo, que antes eram feitos dentro 
 *    dos lacos da versao sequencial, passaram a ser realizados pelas threads da GPU.
 *
 *  -  Foi adicionada a memoria compartilhada para armazenar os centroides utilizados pelos blocos,
 *    evitando buscar esses valores na memoria global a todo momento.
 *
 *  -  As somas e quantidades de pontos de cada cluster, que antes eram atualizadas diretamente na 
 *    execucao sequencial, passaram a utilizar operacoes atomicas, pois varias threads podem
 *    atualizar os mesmos valores ao mesmo tempo.
 *
 *  -  A atualizacao dos centroides continuou sendo feita pela CPU, pois envolve poucas operacoes.
 *
 * ---------------------------------------------------------------------
 */

#include "carregar_base.h"
#include <cuda_runtime.h>

#define BLOCK_SIZE 256

/* Checagem de erros CUDA */
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess) {                                           \
            fprintf(stderr, "Erro CUDA em %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err__));                               \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

/* ---- Kernel: ASSIGN + acumulo das somas (1 thread por ponto) ---- */
__global__ void assign_kernel(const float *__restrict__ data, const float *__restrict__ cent, int *labels, double *g_sums, unsigned long long *g_counts, double *g_sse, unsigned long long *g_changed, long N, int D, int K)
{
    extern __shared__ unsigned char smem[];
    float *s_cent = (float *)smem;                                                 /* centroides */
    double *s_sums = (double *)(s_cent + (size_t)K * D + ((size_t)K * D) % 2);     /* somas parciais do bloco (o % 2 alinha em 8 bytes) */
    unsigned long long *s_counts = (unsigned long long *)(s_sums + (size_t)K * D); /* contagens parciais do bloco */
    double *s_sse = (double *)(s_counts + K);                                      /* SSE parcial do bloco */
    unsigned long long *s_changed = (unsigned long long *)(s_sse + 1);             /* mudancas parciais do bloco */

    int tid = threadIdx.x;

    /* carrega centroides e zera acumuladores locais (cooperativo) */
    for (int j = tid; j < K * D; j += blockDim.x) {
        s_cent[j] = cent[j];
        s_sums[j] = 0.0;
    }
    for (int j = tid; j < K; j += blockDim.x) s_counts[j] = 0ULL;
    if (tid == 0) { *s_sse = 0.0; *s_changed = 0ULL; }
    __syncthreads();

    long i = (long)blockIdx.x * blockDim.x + tid;
    if (i < N) {
        const float *x = data + (size_t)i * D;

        /* mesma logica do sequencial: menor distancia, empate fica com o menor k */
        float best = FLT_MAX;
        int bk = 0;
        for (int k = 0; k < K; k++) {
            const float *c = s_cent + (size_t)k * D;
            float dist = 0.0f;
            for (int d = 0; d < D; d++) {
                float diff = x[d] - c[d];
                dist += diff * diff;
            }
            if (dist < best) { best = dist; bk = k; }
        }

        /* acumula na shared memory do bloco (atomicas evitam condicao de corrida) */
        if (labels[i] != bk) { labels[i] = bk; atomicAdd(s_changed, 1ULL); }
        atomicAdd(s_sse, (double)best);
        atomicAdd(&s_counts[bk], 1ULL);
        for (int d = 0; d < D; d++)
            atomicAdd(&s_sums[(size_t)bk * D + d], (double)x[d]);
    }
    __syncthreads();

    /* reducao final: do bloco para a memoria global */
    for (int j = tid; j < K * D; j += blockDim.x)
        if (s_sums[j] != 0.0) atomicAdd(&g_sums[j], s_sums[j]);
    for (int j = tid; j < K; j += blockDim.x)
        if (s_counts[j] != 0ULL) atomicAdd(&g_counts[j], s_counts[j]);
    if (tid == 0) {
        atomicAdd(g_sse, *s_sse);
        if (*s_changed) atomicAdd(g_changed, *s_changed);
    }
}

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

    /* memoria compartilhada necessaria por bloco */
    size_t smem_bytes = (size_t)K * D * sizeof(float) + 8 /* alinhamento */
                      + (size_t)K * D * sizeof(double)
                      + (size_t)K * sizeof(unsigned long long)
                      + sizeof(double) + sizeof(unsigned long long);
    int dev = 0;
    CUDA_CHECK(cudaSetDevice(dev));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    fprintf(stderr, "GPU: %s | shared mem por bloco: %zu / %zu bytes\n",
            prop.name, smem_bytes, (size_t)prop.sharedMemPerBlock);
    if (smem_bytes > (size_t)prop.sharedMemPerBlock) {
        fprintf(stderr, "K*D grande demais para a shared memory (%zu bytes)\n", smem_bytes);
        return 1;
    }

    /* buffers do host (iguais ao sequencial) */
    float *cent = (float *)malloc((size_t)K * D * sizeof(float));
    double *sums = (double *)malloc((size_t)K * D * sizeof(double));
    unsigned long long *counts_u = (unsigned long long *)malloc((size_t)K * sizeof(unsigned long long));
    long *counts = (long *)malloc((size_t)K * sizeof(long));
    init_centroids(data, N, D, K, cent);

    /* buffers do device */
    float *d_data, *d_cent;
    int *d_labels;
    double *d_sums, *d_sse;
    unsigned long long *d_counts, *d_changed;
    CUDA_CHECK(cudaMalloc(&d_data, (size_t)N * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cent, (size_t)K * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_labels, (size_t)N * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_sums, (size_t)K * D * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_counts, (size_t)K * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_sse, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_changed, sizeof(unsigned long long)));

    /* cria o contexto CUDA antes de medir o tempo */
    CUDA_CHECK(cudaFree(0));

    int iters = 0;
    double sse = 0.0;
    int blocks = (int)((N + BLOCK_SIZE - 1) / BLOCK_SIZE);

    double t0 = wtime();

    CUDA_CHECK(cudaMemcpy(d_data, data, (size_t)N * D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_labels, 0xFF, (size_t)N * sizeof(int))); /* 0xFFFFFFFF = -1 */

    for (int it = 0; it < max_iter; it++) {
        CUDA_CHECK(cudaMemcpy(d_cent, cent, (size_t)K * D * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_sums, 0, (size_t)K * D * sizeof(double)));
        CUDA_CHECK(cudaMemset(d_counts, 0, (size_t)K * sizeof(unsigned long long)));
        CUDA_CHECK(cudaMemset(d_sse, 0, sizeof(double)));
        CUDA_CHECK(cudaMemset(d_changed, 0, sizeof(unsigned long long)));

        assign_kernel<<<blocks, BLOCK_SIZE, smem_bytes>>>(d_data, d_cent, d_labels, d_sums, d_counts, d_sse, d_changed, N, D, K);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        /* traz os resultados parciais para a CPU */
        unsigned long long changed = 0;
        CUDA_CHECK(cudaMemcpy(sums, d_sums, (size_t)K * D * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(counts_u, d_counts, (size_t)K * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&sse, d_sse, sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&changed, d_changed, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        for (int k = 0; k < K; k++) counts[k] = (long)counts_u[k];

        for (int k = 0; k < K; k++) {
            if (counts[k] > 0)
                for (int d = 0; d < D; d++)
                    cent[(size_t)k * D + d] = (float)(sums[(size_t)k * D + d] / (double)counts[k]);
        }

        iters = it + 1;
        if (changed == 0) break; /* convergiu */
    }
    double t1 = wtime();

    print_result("CUDA", N, D, K, iters, sse, cent, counts, t1 - t0);

    cudaFree(d_data); cudaFree(d_cent); cudaFree(d_labels);
    cudaFree(d_sums); cudaFree(d_counts); cudaFree(d_sse); cudaFree(d_changed);
    free(data); free(cent); free(sums); free(counts); free(counts_u);
    return 0;
}
