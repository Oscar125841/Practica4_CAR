#ifndef __DCT__H__
#define __DCT__H__

#include "image.h"

namespace dct {

    // DCT directa: calcula los coeficientes DCT del bloque 'matrix' (canal 'channel')
    // y los almacena en la matriz 2D 'dct' (previamente reservada con create_matrix).
    void direct(float **dct, const Block<float> &matrix, int channel);

    // DCT inversa: reconstruye los píxeles en 'idctMatrix' (canal 'channel')
    // a partir de los coeficientes 'dctMatrix'. min/max son el rango esperado de salida.
    void inverse(Block<float> &idctMatrix, float **dctMatrix,
                 int channel, float min, float max);

    // Normaliza los valores de DCTMatrix al rango [0, 255].
    void normalize(float **DCTMatrix, int size);

    // Copia los valores de DCTMatrix al bloque 'block' en el canal indicado.
    void assign(float **DCTMatrix, Block<float> &block, int channel);

    // Reserva una matriz 2D de floats de dimensiones x_size x y_size.
    // Usar delete_matrix para liberar la memoria.
    float **create_matrix(int x_size, int y_size);

    // Libera la memoria reservada por create_matrix.
    void delete_matrix(float **m);

} // namespace dct

#endif // __DCT__H__
