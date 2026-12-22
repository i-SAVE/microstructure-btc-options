set -eu
g++ -std=c++17 -O3 -march=native -fopenmp-simd -fPIC -shared code/regular.cpp -o code/regular.so
g++ -std=c++17 -O3 -march=native -fopenmp-simd -fPIC -shared code/hac.cpp -o hac.so
