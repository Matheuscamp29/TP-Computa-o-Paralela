#!/bin/bash
# Mede a versao sequencial e a OpenMP com 1, 2, 4, 8, 16 e 32 threads
# (3 repeticoes de cada, usa a mediana) e ja calcula speedup e eficiencia.
# Uso: bash medir_omp.sh higgs.csv 32 20
# Requer os binarios K_means_seq e K_means_omp na pasta atual
# (no Windows, rodar pelo Git Bash ou WSL).
CSV=${1:-higgs.csv}; K=${2:-32}; IT=${3:-20}
med()  { sort -n | awk '{a[NR]=$1} END{print a[int((NR+1)/2)]}'; }
run3() { for r in 1 2 3; do "$@" 2>/dev/null | awk -F': ' '/TEMPO_KMEANS_S/{print $2}'; done | med; }
echo "Maquina: $(uname -srm) | nucleos: $(getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu)"
TS=$(run3 ./K_means_seq "$CSV" "$K" "$IT")
printf "Sequencial              %-10s  1.00\n" "$TS"
printf "%-8s %-10s %-8s %-10s\n" threads tempo_s speedup eficiencia
for t in 1 2 4 8 16 32; do
  TP=$(run3 ./K_means_omp "$CSV" "$K" "$IT" "$t")
  awk -v t=$t -v ts=$TS -v tp=$TP 'BEGIN{printf "%-8d %-10.4f %-8.2f %-10.2f\n", t, tp, ts/tp, ts/tp/t}'
done
