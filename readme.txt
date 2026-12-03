=====================================================================
 Projeto 01 - Implementacao Paralela do algoritmo K-means
 Computacao Paralela (9403101) - PUC Minas - 2026/2
=====================================================================

INTEGRANTES
  - Andre Vieira      - versao OpenMP e readme
  - Kenia Teixeira    - versao CUDA e medicoes em GPU
  - Matheus Campello  - base de dados, codigo comum, versao sequencial e
                        medicoes em CPU

1. A APLICACAO
  K-means (algoritmo de Lloyd): agrupa N pontos de D dimensoes em K clusters,
  minimizando a soma dos erros quadraticos (SSE) de cada ponto ao centroide do
  seu cluster. A cada iteracao:
    1) ASSIGN  - cada ponto recebe o centroide mais proximo (dist. euclidiana^2);
                 acumulam-se as somas e contagens por cluster, o SSE e o numero
                 de pontos que trocaram de cluster
    2) UPDATE  - cada centroide vira a media dos pontos do seu cluster
  Repete ate max_iter iteracoes ou ate nenhum ponto trocar de cluster.
  O passo ASSIGN e O(N*K*D) e concentra mais de 99,9% do tempo: e ele que foi
  paralelizado nas versoes OpenMP e CUDA. A inicializacao dos centroides e
  deterministica (centroide k = ponto de indice k*N/K), por isso as tres
  versoes partem do mesmo estado e devem produzir o mesmo resultado.

  Arquivos:
    carregar_base.h           codigo comum: leitura do CSV, cronometro (tempo de
                              parede), inicializacao dos centroides, impressao
    K_means_seq.c             versao sequencial
    K_means_paralelo_OMP.c    versao paralela OpenMP (CPU multicore)
    K_means_paralelo_cuda.cu  versao paralela CUDA (GPU NVIDIA)
    preparar.py               gera higgs.csv a partir de HIGGS.csv.gz
    medir_omp.sh              script que mede sequencial + OpenMP (1..32 threads)

2. BASE DE DADOS
  HIGGS (UCI Machine Learning Repository): 11.000.000 de eventos de colisoes de
  particulas, 28 atributos reais + 1 coluna de classe (descartada).
  Usamos as 2.000.000 primeiras linhas: N = 2.000.000, D = 28.
  O arquivo nao esta no zip (tamanho). Para gerar:
    1) baixar HIGGS.csv.gz (~2,7 GB):
       https://archive.ics.uci.edu/ml/machine-learning-databases/00280/HIGGS.csv.gz
    2) na mesma pasta:  python3 preparar.py     -> cria higgs.csv (~1 GB)

3. COMPILACAO
  Sequencial : gcc  -O3 -o K_means_seq  K_means_seq.c -lm
  OpenMP     : gcc  -O3 -fopenmp -o K_means_omp K_means_paralelo_OMP.c -lm
  CUDA       : nvcc -O3 -arch=sm_75 -o K_means_cuda K_means_paralelo_cuda.cu
               (sm_75 = Tesla T4; use -arch=native ou o sm_ da sua GPU)
  macOS      : brew install libomp
               clang -O3 -Xpreprocessor -fopenmp -I$(brew --prefix libomp)/include \
                     -L$(brew --prefix libomp)/lib -lomp -o K_means_omp K_means_paralelo_OMP.c

4. EXECUCAO
  ./K_means_seq  higgs.csv 32 20
  ./K_means_omp  higgs.csv 32 20 8        (8 threads; ou OMP_NUM_THREADS=8 ...)
  ./K_means_cuda higgs.csv 32 20
  Parametros: <arquivo.csv> <K> <max_iter> [num_threads]
  Saida: N, D, K, iteracoes, SSE final, tamanho de cada cluster, centroide 0 e
  TEMPO_KMEANS_S (tempo so do laco do k-means, sem a leitura do arquivo).
  SSE e tamanhos de cluster iguais nas 3 versoes comprovam o mesmo resultado.
  Medicao automatica (Linux/macOS/Git Bash): bash medir_omp.sh higgs.csv 32 20

5. TEMPOS DE EXECUCAO (N=2.000.000, D=28, K=32, 20 iteracoes)
  Maquina de teste CPU: PC do Matheus, CPU com 20 threads logicas, media de 3 execucoes
                        <PREENCHER: modelo do processador, RAM, SO, versao do gcc>
    Versao              Tempo (s)   Speedup   Eficiencia
    Sequencial          10,1738     1,00      -
    OpenMP  1 thread    10,4204     0,98      97,6%
    OpenMP  2 threads    5,1557     1,97      98,7%
    OpenMP  4 threads    2,8231     3,60      90,1%
    OpenMP  8 threads    2,0572     4,95      61,8%
    OpenMP 16 threads    1,4781     6,88      43,0%
    OpenMP 32 threads*   1,4038     7,25      36,2%
    * executado com 20 threads (maximo de threads logicas da CPU)
  Maquina de teste GPU: Google Colab, NVIDIA Tesla T4 (sm_75)
    Sequencial (CPU do Colab)   29,767 s    1,00
    CUDA                         0,669 s   44,5x
  speedup = T_seq / T_par com a sequencial medida na MESMA maquina;
  eficiencia = speedup / numero de threads.

6. O QUE FOI PARALELIZADO
  OpenMP: o laco dos N pontos foi dividido entre as threads (#pragma omp for,
    schedule(static)); sse e changed usam reduction(+); as somas e contagens por
    cluster sao acumuladas em vetores privados de cada thread e combinadas em
    uma secao critica executada 1 vez por thread por iteracao. O update dos
    centroides (O(K*D)) permanece sequencial.
  CUDA: 1 thread por ponto (blocos de 256 threads); os centroides e os
    acumuladores parciais do bloco ficam em shared memory; atomicAdd na shared e
    depois na memoria global (reducao em 2 niveis); update dos centroides na CPU.
  Os detalhes estao comentados no inicio de cada arquivo.
