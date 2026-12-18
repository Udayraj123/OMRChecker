/* Copyright (c) 2024-present Udayraj Deshmukh and other contributors */
/* SPDX-License-Identifier: MIT */

/*
 * Decodes a JPEG in memory the way cv2.imread does. decode_gray matches IMREAD_GRAYSCALE: libjpeg writes its
 * Y channel directly (JCS_GRAYSCALE). decode_rgb matches IMREAD_COLOR before cvtColor: libjpeg converts YCbCr to
 * RGB itself, so the caller converts to gray with OpenCV's cvtColor exactly as Python does.
 * Built against libjpeg-turbo 3.2.1 (see build_jpeg_gray.sh); errors return NULL instead of exiting.
 */

#include <setjmp.h>
#include <stdlib.h>

#include <emscripten.h>
#include <jpeglib.h>

struct decode_error {
  struct jpeg_error_mgr manager;
  jmp_buf return_point;
};

static void on_error(j_common_ptr info) {
  struct decode_error *failure = (struct decode_error *)info->err;
  longjmp(failure->return_point, 1);
}

/* Returns a malloc'd width*height*channels buffer (free with _free), or NULL when the bytes are not a JPEG. */
static unsigned char *decode_with(const unsigned char *source, unsigned long length, J_COLOR_SPACE space,
                                  int *width, int *height, int *channels) {
  struct jpeg_decompress_struct info;
  struct decode_error failure;
  /* volatile: written after setjmp and read again after longjmp. */
  unsigned char *volatile pixels = NULL;

  info.err = jpeg_std_error(&failure.manager);
  failure.manager.error_exit = on_error;
  if (setjmp(failure.return_point)) {
    jpeg_destroy_decompress(&info);
    free(pixels);
    return NULL;
  }

  jpeg_create_decompress(&info);
  jpeg_mem_src(&info, source, length);
  jpeg_read_header(&info, TRUE);
  info.out_color_space = space;
  jpeg_start_decompress(&info);

  *width = (int)info.output_width;
  *height = (int)info.output_height;
  *channels = info.output_components;
  pixels = malloc((size_t)info.output_width * info.output_height * info.output_components);
  while (info.output_scanline < info.output_height) {
    JSAMPROW row = pixels + (size_t)info.output_scanline * info.output_width * info.output_components;
    jpeg_read_scanlines(&info, &row, 1);
  }
  jpeg_finish_decompress(&info);
  jpeg_destroy_decompress(&info);
  return pixels;
}

/* Returns a malloc'd width*height buffer (free with _free), or NULL when the bytes are not a JPEG. */
EMSCRIPTEN_KEEPALIVE
unsigned char *decode_gray(const unsigned char *source, unsigned long length, int *width, int *height) {
  int channels = 0;
  return decode_with(source, length, JCS_GRAYSCALE, width, height, &channels);
}

/* Returns a malloc'd width*height*3 RGB buffer (free with _free), or NULL when the bytes are not a JPEG. */
EMSCRIPTEN_KEEPALIVE
unsigned char *decode_rgb(const unsigned char *source, unsigned long length, int *width, int *height) {
  int channels = 0;
  return decode_with(source, length, JCS_RGB, width, height, &channels);
}
