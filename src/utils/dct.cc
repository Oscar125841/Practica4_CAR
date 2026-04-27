#include "dct.h"
#include "image.h"
#include <math.h>
#include <omp.h>   // OpenMP para paralelismo de datos en DCT directa e inversa

// -----------------------------------------------------------------------
// DCT DIRECTA PARALELIZADA CON OPENMP
//
// Los coeficientes DCT[i][j] son matemáticamente independientes entre sí:
// cada uno se calcula con la suma completa sobre todos los píxeles (k,l).
// Por tanto, se puede paralelizar el doble bucle exterior collapse(2),
// distribuyendo el cálculo de los size*size coeficientes entre los hilos.
// Las variables ci, cj y sum son locales a cada iteración (private por
// defecto al estar declaradas dentro del bucle).
// -----------------------------------------------------------------------
void dct::direct(float **dct, const Block<float> &matrix, int channel)
{
    int m = matrix.size;
    int n = m;

    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            float ci, cj;

            if (i == 0)
                ci = 1.f / sqrtf((float)m);
            else
                ci = sqrtf(2.f) / sqrtf((float)m);
            if (j == 0)
                cj = 1.f / sqrtf((float)n);
            else
                cj = sqrtf(2.f) / sqrtf((float)n);

            float sum = 0.f;
            for (int k = 0; k < m; k++) {
                for (int l = 0; l < n; l++) {
                    sum += matrix.get_pixel(k, l, channel) *
                           cosf((2.f * k + 1.f) * i * (float)M_PI / (2.f * m)) *
                           cosf((2.f * l + 1.f) * j * (float)M_PI / (2.f * n));
                }
            }
            dct[i][j] = ci * cj * sum;
        }
    }
}

// -----------------------------------------------------------------------
// DCT INVERSA PARALELIZADA CON OPENMP
//
// Igual que en la directa, cada píxel reconstruido (i,j) se calcula de
// forma independiente sumando sobre todos los coeficientes (u,v).
// Se usa collapse(2) sobre los bucles de píxeles de salida.
// Cu y Cv son variables locales dentro del bucle (private automático).
// -----------------------------------------------------------------------
void dct::inverse(Block<float> &idctMatrix, float **dctMatrix,
                  int channel, float min, float max)
{
    int size = idctMatrix.size;

    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < size; ++i) {
        for (int j = 0; j < size; ++j) {
            float sum = 0.0f;
            for (int u = 0; u < size; u++) {
                for (int v = 0; v < size; v++) {
                    float Cu = (u == 0) ? 1.f / sqrtf(2.f) : 1.f;
                    float Cv = (v == 0) ? 1.f / sqrtf(2.f) : 1.f;
                    sum += dctMatrix[u][v] *
                           cosf((2.f * i + 1.f) * u * (float)M_PI / (size * 2.f)) *
                           cosf((2.f * j + 1.f) * v * (float)M_PI / (size * 2.f)) *
                           Cu * Cv;
                }
            }
            idctMatrix.set_pixel(i, j, channel, 0.25f * sum);
        }
    }
}
 
void dct::normalize(float **DCTMatrix, int size){
    float max_v=-99999999.0, min_v=999999999.0;
    for (int i=0;i<size;i++){
        for (int j=0;j<size;j++){
            if (DCTMatrix[i][j] < min_v) min_v=DCTMatrix[i][j];
            if (DCTMatrix[i][j] > max_v) max_v=DCTMatrix[i][j];
        }
    }
    for (int i=0;i<size;i++){
        for (int j=0;j<size;j++){
            DCTMatrix[i][j] = 255.0 * (DCTMatrix[i][j] -min_v)/ (max_v - min_v);
        }
    }
}

void dct::assign(float **DCTMatrix, Block<float> &block, int channel){
    for (int i=0;i<block.size;i++){
        for (int j=0;j<block.size;j++){
            block.set_pixel(i, j, channel, (float)DCTMatrix[i][j]);
        }
    }
}

float **dct::create_matrix(int x_size, int y_size){
    float **m = new float*[x_size];
    float *p = new float[x_size*y_size];
    for(int i=0; i<x_size;i++){
        m[i] = &p[i*y_size];
    }
    return m;
}

void dct::delete_matrix(float **m){
    delete [] m[0];
    delete [] m;
}
