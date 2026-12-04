#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  if defined(QTENSOR_OCR_BUILD_DLL)
#    define QOCR_API __declspec(dllexport)
#  else
#    define QOCR_API
#  endif
#else
#  define QOCR_API __attribute__((visibility("default")))
#endif

typedef struct qtensor_ocr_ctx qtensor_ocr_ctx_t;

typedef struct qtensor_ocr_line {
    const char* text;       // UTF-8 null-terminated
    float confidence;
    int32_t row;
    float box[4][2];        // TL, TR, BR, BL in input image coordinates
} qtensor_ocr_line_t;

typedef struct qtensor_ocr_result {
    int32_t status;         // 0 = OK, < 0 = error
    const char* error_msg;
    const char* full_text;  // UTF-8 null-terminated (plain text or markdown)
    int32_t num_lines;
    const qtensor_ocr_line_t* lines;
    double pre_ms;
    double det_ms;
    double rec_ms;
    double total_ms;
    int32_t rotation_deg;   // 0, 90, 180, 270
} qtensor_ocr_result_t;

// Create an OCR engine context using up to `threads` CPU cores (0 = auto big cores).
QOCR_API qtensor_ocr_ctx_t* qtensor_ocr_create(int32_t threads);

// Load OpenThai 2.2 OCR-Text (.qocr) binary model. Returns 0 on success.
QOCR_API int32_t qtensor_ocr_load_text(qtensor_ocr_ctx_t* ctx, const char* qocr_model_path);

// Load OpenThai 2.2 OCR-Markdown (.qocrmd) binary model + tokenizer (.qtok). Returns 0 on success.
QOCR_API int32_t qtensor_ocr_load_markdown(qtensor_ocr_ctx_t* ctx, const char* qocrmd_model_path, const char* qtok_path);

// Run OCR-Text on an image file path (PNG/JPG/BMP/PPM) or encoded image bytes in memory.
QOCR_API qtensor_ocr_result_t* qtensor_ocr_run_text_file(qtensor_ocr_ctx_t* ctx, const char* image_path);
QOCR_API qtensor_ocr_result_t* qtensor_ocr_run_text_mem(qtensor_ocr_ctx_t* ctx, const uint8_t* bytes, size_t len);

// Run OCR-Markdown on an image file path or encoded image bytes in memory.
QOCR_API qtensor_ocr_result_t* qtensor_ocr_run_markdown_file(qtensor_ocr_ctx_t* ctx, const char* image_path);
QOCR_API qtensor_ocr_result_t* qtensor_ocr_run_markdown_mem(qtensor_ocr_ctx_t* ctx, const uint8_t* bytes, size_t len);

// Release a result returned by qtensor_ocr_run_*.
QOCR_API void qtensor_ocr_free_result(qtensor_ocr_result_t* res);

// Destroy the OCR engine context.
QOCR_API void qtensor_ocr_free(qtensor_ocr_ctx_t* ctx);

#ifdef __cplusplus
}
#endif
