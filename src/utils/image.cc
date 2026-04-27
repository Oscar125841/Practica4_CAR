#include "image.h"
#include <png.h>
#include <jpeglib.h>
#include <cstring>
#include <stdexcept>

Image<unsigned char> load_from_file(const std::string &filename) {
    // Detectar formato por extensión
    std::string ext = filename.substr(filename.find_last_of('.') + 1);
    for (auto &c : ext) c = tolower(c);

    if (ext == "png") {
        FILE *fp = fopen(filename.c_str(), "rb");
        if (!fp) throw std::runtime_error("No se puede abrir: " + filename);

        png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
        png_infop info = png_create_info_struct(png);
        setjmp(png_jmpbuf(png));
        png_init_io(png, fp);
        png_read_info(png, info);

        int width  = png_get_image_width(png, info);
        int height = png_get_image_height(png, info);
        png_byte color_type = png_get_color_type(png, info);
        png_byte bit_depth  = png_get_bit_depth(png, info);

        if (bit_depth == 16) png_set_strip_16(png);
        if (color_type == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
        if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8) png_set_expand_gray_1_2_4_to_8(png);
        if (png_get_valid(png, info, PNG_INFO_tRNS)) png_set_tRNS_to_alpha(png);
        if (color_type == PNG_COLOR_TYPE_RGBA) png_set_strip_alpha(png);
        if (color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA)
            png_set_gray_to_rgb(png);

        png_read_update_info(png, info);
        int channels = png_get_channels(png, info);

        Image<unsigned char> image(width, height, channels);
        std::vector<png_bytep> row_pointers(height);
        for (int y = 0; y < height; y++)
            row_pointers[y] = new png_byte[png_get_rowbytes(png, info)];

        png_read_image(png, row_pointers.data());
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++)
                for (int c = 0; c < channels; c++)
                    image.set(y, x, c, row_pointers[y][x * channels + c]);
            delete[] row_pointers[y];
        }
        png_destroy_read_struct(&png, &info, NULL);
        fclose(fp);
        return image;

    } else if (ext == "jpg" || ext == "jpeg") {
        FILE *fp = fopen(filename.c_str(), "rb");
        if (!fp) throw std::runtime_error("No se puede abrir: " + filename);

        struct jpeg_decompress_struct cinfo;
        struct jpeg_error_mgr jerr;
        cinfo.err = jpeg_std_error(&jerr);
        jpeg_create_decompress(&cinfo);
        jpeg_stdio_src(&cinfo, fp);
        jpeg_read_header(&cinfo, TRUE);
        jpeg_start_decompress(&cinfo);

        int width    = cinfo.output_width;
        int height   = cinfo.output_height;
        int channels = cinfo.output_components;
        Image<unsigned char> image(width, height, channels);

        std::vector<unsigned char> row(width * channels);
        for (int y = 0; y < height; y++) {
            unsigned char *ptr = row.data();
            jpeg_read_scanlines(&cinfo, &ptr, 1);
            for (int x = 0; x < width; x++)
                for (int c = 0; c < channels; c++)
                    image.set(y, x, c, row[x * channels + c]);
        }
        jpeg_finish_decompress(&cinfo);
        jpeg_destroy_decompress(&cinfo);
        fclose(fp);
        return image;
    }
    throw std::runtime_error("Formato no soportado: " + ext);
}

void save_to_file(const std::string &filename, const Image<unsigned char> &image, int quality) {
    std::string ext = filename.substr(filename.find_last_of('.') + 1);
    for (auto &c : ext) c = tolower(c);

    if (ext == "png") {
        FILE *fp = fopen(filename.c_str(), "wb");
        if (!fp) throw std::runtime_error("No se puede escribir: " + filename);

        png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
        png_infop info  = png_create_info_struct(png);
        setjmp(png_jmpbuf(png));
        png_init_io(png, fp);

        int color_type = (image.channels == 1) ? PNG_COLOR_TYPE_GRAY : PNG_COLOR_TYPE_RGB;
        png_set_IHDR(png, info, image.width, image.height, 8,
                     color_type, PNG_INTERLACE_NONE,
                     PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
        png_write_info(png, info);

        std::vector<png_bytep> row_pointers(image.height);
        for (int y = 0; y < image.height; y++) {
            row_pointers[y] = new png_byte[image.width * image.channels];
            for (int x = 0; x < image.width; x++)
                for (int c = 0; c < image.channels; c++)
                    row_pointers[y][x * image.channels + c] = image.get(y, x, c);
        }
        png_write_image(png, row_pointers.data());
        png_write_end(png, NULL);
        for (int y = 0; y < image.height; y++) delete[] row_pointers[y];
        png_destroy_write_struct(&png, &info);
        fclose(fp);

    } else if (ext == "jpg" || ext == "jpeg") {
        FILE *fp = fopen(filename.c_str(), "wb");
        if (!fp) throw std::runtime_error("No se puede escribir: " + filename);

        struct jpeg_compress_struct cinfo;
        struct jpeg_error_mgr jerr;
        cinfo.err = jpeg_std_error(&jerr);
        jpeg_create_compress(&cinfo);
        jpeg_stdio_dest(&cinfo, fp);

        cinfo.image_width      = image.width;
        cinfo.image_height     = image.height;
        cinfo.input_components = image.channels;
        cinfo.in_color_space   = (image.channels == 1) ? JCS_GRAYSCALE : JCS_RGB;
        jpeg_set_defaults(&cinfo);
        jpeg_set_quality(&cinfo, quality, TRUE);
        jpeg_start_compress(&cinfo, TRUE);

        std::vector<unsigned char> row(image.width * image.channels);
        for (int y = 0; y < image.height; y++) {
            for (int x = 0; x < image.width; x++)
                for (int c = 0; c < image.channels; c++)
                    row[x * image.channels + c] = image.get(y, x, c);
            unsigned char *ptr = row.data();
            jpeg_write_scanlines(&cinfo, &ptr, 1);
        }
        jpeg_finish_compress(&cinfo);
        jpeg_destroy_compress(&cinfo);
        fclose(fp);
    }
}
