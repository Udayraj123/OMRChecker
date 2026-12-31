/* Copyright (c) 2024-present Udayraj Deshmukh and other contributors */
/* SPDX-License-Identifier: MIT */

/*
 * Decodes a WebP in memory to 8-bit grayscale the way cv2.imread(path, cv2.IMREAD_GRAYSCALE) does:
 * libwebp writes RGB (fancy upsampling, as OpenCV's decoder), then the gray value uses OpenCV's
 * fixed-point BGR2GRAY coefficients (R 4899, G 9617, B 1868, shift 14, rounded).
 * Built against libwebp 1.5.0 (see build_webp_gray.sh); errors return NULL instead of exiting.
 */

#include <stdlib.h>

#include <emscripten.h>
#include <webp/decode.h>

/* Returns a malloc'd width*height buffer (free with _free), or NULL when the bytes are not a WebP. */
EMSCRIPTEN_KEEPALIVE
unsigned char *decode_gray(const unsigned char *source, unsigned long length, int *width,
                           int *height) {
  int pixel_width = 0;
  int pixel_height = 0;
  uint8_t *rgb = WebPDecodeRGB(source, length, &pixel_width, &pixel_height);
  if (rgb == NULL) {
    return NULL;
  }
  size_t count = (size_t)pixel_width * (size_t)pixel_height;
  unsigned char *gray = (unsigned char *)malloc(count);
  if (gray == NULL) {
    WebPFree(rgb);
    return NULL;
  }
  for (size_t index = 0; index < count; index++) {
    unsigned int red = rgb[3 * index];
    unsigned int green = rgb[3 * index + 1];
    unsigned int blue = rgb[3 * index + 2];
    gray[index] = (unsigned char)((red * 4899u + green * 9617u + blue * 1868u + (1u << 13)) >> 14);
  }
  WebPFree(rgb);
  *width = pixel_width;
  *height = pixel_height;
  return gray;
}
