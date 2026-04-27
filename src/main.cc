#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include "png.h"
#include <vector>
#include <assert.h>
#include <iostream>
#include <memory>
#include "utils/image.h"
#include "utils/dct.h"
#include <string>
#include <chrono>
#include <future>    // std::async, std::future
#include <omp.h>     // omp_get_max_threads, #pragma omp

// ==========================================================================
// KERNELS SRM
// ==========================================================================

Image<float> get_srm_3x3() {
    Image<float> kernel(3, 3, 1);
    kernel.set(0, 0, 0, -1); kernel.set(0, 1, 0, 2); kernel.set(0, 2, 0, -1);
    kernel.set(1, 0, 0, 2);  kernel.set(1, 1, 0,-4); kernel.set(1, 2, 0, 2);
    kernel.set(2, 0, 0, -1); kernel.set(2, 1, 0, 2); kernel.set(2, 2, 0, -1);
    return kernel;
}

Image<float> get_srm_5x5() {
    Image<float> kernel(5, 5, 1);
    kernel.set(0,0,0,-1); kernel.set(0,1,0,2);  kernel.set(0,2,0,-2); kernel.set(0,3,0,2);  kernel.set(0,4,0,-1);
    kernel.set(1,0,0,2);  kernel.set(1,1,0,-6); kernel.set(1,2,0,8);  kernel.set(1,3,0,-6); kernel.set(1,4,0,2);
    kernel.set(2,0,0,-2); kernel.set(2,1,0,8);  kernel.set(2,2,0,-12);kernel.set(2,3,0,8);  kernel.set(2,4,0,-2);
    kernel.set(3,0,0,2);  kernel.set(3,1,0,-6); kernel.set(3,2,0,8);  kernel.set(3,3,0,-6); kernel.set(3,4,0,2);
    kernel.set(4,0,0,-1); kernel.set(4,1,0,2);  kernel.set(4,2,0,-2); kernel.set(4,3,0,2);  kernel.set(4,4,0,-1);
    return kernel;
}

Image<float> get_srm_kernel(int size) {
    assert(size == 3 || size == 5);
    return (size == 3) ? get_srm_3x3() : get_srm_5x5();
}

// ==========================================================================
// PROCESO 1: SRM (Steganalysis Rich Model)
// Paralelismo de datos: la convolución interna se paralela con OpenMP
// (ver image.h).  Este proceso puede además ejecutarse concurrentemente
// con los demás mediante std::async (paralelismo funcional).
// ==========================================================================
Image<unsigned char> compute_srm(const Image<unsigned char> &image, int kernel_size) {
    auto begin = std::chrono::steady_clock::now();
    std::cout << "[SRM " << kernel_size << "x" << kernel_size << "] inicio\n";

    Image<float> srm = image.to_grayscale().convert<float>();
    // La convolución itera sobre todos los píxeles (height x width).
    // Al tratarse de una imagen, la talla del problema es height*width*kernel²
    // y está paralelizada con #pragma omp parallel for collapse(2) en image.h.
    srm = srm.convolution(get_srm_kernel(kernel_size));
    srm = srm.abs().normalized();
    srm = srm * 255;
    Image<unsigned char> result = srm.convert<unsigned char>();

    auto end = std::chrono::steady_clock::now();
    std::cout << "[SRM " << kernel_size << "x" << kernel_size << "] "
              << std::chrono::duration_cast<std::chrono::milliseconds>(end - begin).count()
              << " ms\n";
    return result;
}

// ==========================================================================
// PROCESO 2: DCT (Transformada Discreta del Coseno)
//
// Paralelismo de datos a DOS niveles:
//   Nivel 1 (bucle de bloques, aquí):  cada bloque 8x8 se procesa de forma
//             independiente → #pragma omp parallel for schedule(dynamic)
//   Nivel 2 (dct::direct / dct::inverse): dentro de cada bloque, los
//             coeficientes i,j también son independientes → ver dct.cc
//
// NOTA: cuando se llama desde std::async ya hay paralelismo funcional; en
// ese caso se limita OpenMP a 1 hilo para evitar sobre-suscripción.
// ==========================================================================
Image<unsigned char> compute_dct(const Image<unsigned char> &image,
                                  int block_size, bool invert,
                                  bool use_openmp = true) {
    auto begin = std::chrono::steady_clock::now();
    std::cout << "[DCT " << (invert?"inv":"dir") << " " << block_size
              << "x" << block_size << "] inicio\n";

    Image<float> grayscale = image.convert<float>().to_grayscale();
    std::vector<Block<float>> blocks = grayscale.get_blocks(block_size);

    // -------------------------------------------------------------------
    // Bucle de bloques paralelizado con OpenMP.
    // Cada bloque ocupa una región distinta de 'grayscale' (no comparten
    // píxeles), por lo que las escrituras mediante set_pixel son seguras
    // sin secciones críticas.
    // dct::create_matrix / delete_matrix usan new/delete (thread-safe).
    // schedule(dynamic) porque el coste puede variar (inverse hace más).
    // -------------------------------------------------------------------
    #pragma omp parallel for schedule(dynamic) if(use_openmp)
    for(int i = 0; i < (int)blocks.size(); i++){
        float **dctBlock = dct::create_matrix(block_size, block_size);
        dct::direct(dctBlock, blocks[i], 0);
        if (invert) {
            // Eliminar coeficientes de alta frecuencia (mitad sup-izq → 0)
            // para reconstruir sólo las bajas frecuencias con la inversa
            for(int k = 0; k < blocks[i].size/2; k++)
                for(int l = 0; l < blocks[i].size/2; l++)
                    dctBlock[k][l] = 0.0f;
            dct::inverse(blocks[i], dctBlock, 0, 0.f, 255.f);
        } else {
            dct::assign(dctBlock, blocks[i], 0);
        }
        dct::delete_matrix(dctBlock);
    }

    Image<unsigned char> result = grayscale.convert<unsigned char>();
    auto end = std::chrono::steady_clock::now();
    std::cout << "[DCT " << (invert?"inv":"dir") << "] "
              << std::chrono::duration_cast<std::chrono::milliseconds>(end - begin).count()
              << " ms\n";
    return result;
}

// ==========================================================================
// PROCESO 3: ELA (Error Level Analysis)
// No se paralela internamente con OpenMP porque el cuello de botella es
// el I/O a disco (guardar/cargar _temp.jpg).  Sí puede ejecutarse
// concurrentemente con los demás mediante std::async.
// ==========================================================================
Image<unsigned char> compute_ela(const Image<unsigned char> &image, int quality){
    auto begin = std::chrono::steady_clock::now();
    std::cout << "[ELA] inicio\n";

    Image<unsigned char> grayscale = image.to_grayscale();
    save_to_file("_temp.jpg", grayscale, quality);
    Image<float> compressed = load_from_file("_temp.jpg").convert<float>();
    compressed = compressed + (grayscale.convert<float>() * (-1.f));
    compressed = compressed.abs().normalized() * 255;
    Image<unsigned char> result = compressed.convert<unsigned char>();

    auto end = std::chrono::steady_clock::now();
    std::cout << "[ELA] "
              << std::chrono::duration_cast<std::chrono::milliseconds>(end - begin).count()
              << " ms\n";
    return result;
}

// ==========================================================================
// MAIN
//
// ESTRATEGIA DE PARALELIZACIÓN:
//   - Paralelismo FUNCIONAL con std::async: los cinco análisis son
//     totalmente independientes (todos leen la misma imagen de entrada
//     sin modificarla y generan imágenes de salida distintas).
//     Se lanzan de forma asíncrona y se recogen los resultados al final.
//
//   - Paralelismo de DATOS con OpenMP:
//       · Convolución (image.h): #pragma omp parallel for collapse(2)
//       · Bucle de bloques DCT (aquí): #pragma omp parallel for schedule(dynamic)
//       · DCT directa/inversa por bloque (dct.cc): #pragma omp parallel for collapse(2)
//
//   - CONTROL DE SOBRE-SUSCRIPCIÓN:
//     Cuando se usan ambos niveles simultáneamente (async + OpenMP) el
//     número de hilos activos puede superar los núcleos físicos.
//     En este main se opta por usar async sin OpenMP interno en la DCT
//     (use_openmp=false) para evitar la sobre-suscripción; se puede
//     experimentar con use_openmp=true según el hardware disponible.
// ==========================================================================
int main(int argc, char **argv) {
    if(argc == 1) {
        std::cerr << "Uso: ./detect <imagen.png|imagen.jpg>\n";
        exit(1);
    }

    int block_size = 8;
    std::cout << "Hilos OMP disponibles: " << omp_get_max_threads() << "\n";

    // -----------------------------------------------------------------------
    // Carga de la imagen (secuencial, necesaria antes de lanzar los análisis)
    // -----------------------------------------------------------------------
    Image<unsigned char> image = load_from_file(argv[1]);
    std::cout << "Imagen cargada: " << image.width << "x" << image.height
              << "x" << image.channels << "\n";

    auto global_start = std::chrono::steady_clock::now();

    // -----------------------------------------------------------------------
    // PARALELISMO FUNCIONAL: lanzamos los 5 análisis de forma asíncrona.
    // std::launch::async garantiza que cada tarea se ejecuta en un hilo
    // independiente sin esperar a que las anteriores terminen.
    // -----------------------------------------------------------------------
    auto f_srm3    = std::async(std::launch::async, compute_srm,
                                std::cref(image), 3);
    auto f_srm5    = std::async(std::launch::async, compute_srm,
                                std::cref(image), 5);
    auto f_ela     = std::async(std::launch::async, compute_ela,
                                std::cref(image), 90);
    auto f_dct_inv = std::async(std::launch::async, compute_dct,
                                std::cref(image), block_size, true, false);
    auto f_dct_dir = std::async(std::launch::async, compute_dct,
                                std::cref(image), block_size, false, false);

    // -----------------------------------------------------------------------
    // Recogemos los resultados (get() bloquea hasta que la tarea termina)
    // y guardamos las imágenes resultantes de forma secuencial.
    // -----------------------------------------------------------------------
    save_to_file("srm_kernel_3x3.png", f_srm3.get());
    save_to_file("srm_kernel_5x5.png", f_srm5.get());
    save_to_file("ela.png",            f_ela.get());
    save_to_file("dct_invert.png",     f_dct_inv.get());
    save_to_file("dct_direct.png",     f_dct_dir.get());

    auto global_end = std::chrono::steady_clock::now();
    std::cout << "\nTiempo total paralelo: "
              << std::chrono::duration_cast<std::chrono::milliseconds>(
                     global_end - global_start).count()
              << " ms\n";

    return 0;
}
